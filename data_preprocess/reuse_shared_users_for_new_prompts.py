"""Build Step-1 prompts for new methods using the existing shared users.

This script directly constructs prompts for ``cluster_random`` and
``cluster_recency``. It does not require a pre-existing ``train_prompt.json``.
Training users come from ``shared_train_users_20000.json`` and negative items
come from ``shared_negative_samples.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from construct_seq_data_copy import (
    SAMPLERS,
    build_or_load_embeddings,
    load_item_titles,
)


# Modify these defaults directly when needed.
PREPARED_DIR = Path("/data/lwang9/CSBiT_CDSR_R2/datasets/general")
PROMPT_ROOT = PREPARED_DIR / "step1_prompts"
CATALOG_INTERACTIONS = Path(
    "/data/lwang9/CDR_data_process/data_process_LLM_CDR/"
    "datasets/general/inter_data.csv"
)
TITLES_PATH = Path(
    "/data/lwang9/CDR_data_process/data_process_LLM_CDR/"
    "datasets/general/ID_title.txt"
)
EMBEDDINGS_PATH = Path(
    "/data/lwang9/CDR_data_process/data_process_LLM_CDR/"
    "datasets/general/item_embedding_ds_8B.pt"
)
SHARED_NEGATIVES_PATH = PREPARED_DIR / "shared_negative_samples.jsonl"
USER_MANIFEST_PATH = PREPARED_DIR / "shared_train_users_20000.json"

METHODS = ("cluster_random", "cluster_recency")

BUDGET = 10
EPS = 0.4
MIN_SAMPLES = 2
MIN_HISTORY = 2
TRAIN_NEGATIVES = 1
VALIDATION_NEGATIVES = 1
SEED = 2026

TRAIN_OUTPUT_NAME = "train_prompt_sampled_20000_users.json"
VALIDATION_OUTPUT_NAME = "validation_prompt.json"
SUMMARY_NAME = "instruction_summary_new_methods.json"


def stable_seed(global_seed: int, *parts: object) -> int:
    key = "|".join([str(global_seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def load_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> Iterable[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}, line {line_number}"
                )
            yield record


def write_json_atomic(data: object, path: Path, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent)
    temporary.replace(path)


def evaluation_target_key(record: Mapping[str, object]) -> str:
    for field in ("target_time", "target_sequence_position", "target_position"):
        if field in record and record[field] is not None:
            return f"{field}:{record[field]}"
    raise ValueError("Evaluation record has no stable target position/time field")


class SharedNegatives:
    def __init__(self, path: Path) -> None:
        self.samples: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
        for record in load_jsonl(path):
            key = (
                str(record["split"]),
                str(record["user_id"]),
                str(record["target_itemID"]),
                str(record["target_key"]),
            )
            if key in self.samples:
                raise ValueError(f"Duplicate shared-negative key: {key}")
            negative_ids = tuple(
                str(item_id) for item_id in record["negative_itemIDs"]
            )
            if len(negative_ids) != len(set(negative_ids)):
                raise ValueError(f"Duplicate negative item in key: {key}")
            self.samples[key] = negative_ids

    def get(
        self,
        split: str,
        user_id: object,
        target_item_id: object,
        target_key: str,
        expected_count: int,
    ) -> tuple[str, ...]:
        key = (split, str(user_id), str(target_item_id), target_key)
        if key not in self.samples:
            raise KeyError(f"Shared negatives do not contain key: {key}")
        negative_ids = self.samples[key]
        if len(negative_ids) != expected_count:
            raise ValueError(
                f"{key} has {len(negative_ids)} negatives; "
                f"expected {expected_count}"
            )
        return negative_ids


def load_selected_users(path: Path) -> tuple[set[str], dict]:
    manifest = load_json(path)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    ordinary = manifest.get("ordinary_users")
    long = manifest.get("long_users")
    if not isinstance(ordinary, list) or not isinstance(long, list):
        raise ValueError(
            f"{path} must contain ordinary_users and long_users lists"
        )

    ordinary_users = [str(user_id) for user_id in ordinary]
    long_users = [str(user_id) for user_id in long]
    selected = set(ordinary_users) | set(long_users)
    if len(selected) != len(ordinary_users) + len(long_users):
        raise ValueError("ordinary_users and long_users overlap or contain duplicates")
    declared_total = manifest.get("num_total_users")
    if declared_total is not None and len(selected) != int(declared_total):
        raise ValueError(
            f"Manifest declares {declared_total} users, but loaded "
            f"{len(selected)} unique user IDs"
        )
    return selected, manifest


def load_prepared_train(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    frame = pd.read_csv(
        path,
        dtype={
            "user_id": str,
            "item_id": str,
            "itemID": str,
            "domain_id": str,
        },
    )
    required = {
        "user_id", "item_id", "itemID", "time",
        "domain_id", "rating", "title",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prepared CSV is missing columns: {sorted(missing)}")
    order = (
        ["user_id", "sequence_position"]
        if "sequence_position" in frame.columns
        else ["user_id", "time"]
    )
    return frame.sort_values(order, kind="mergesort").reset_index(drop=True)


def load_popularity(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    frame = pd.read_csv(path, dtype={"itemID": str})
    required = {"itemID", "training_interaction_count"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Popularity CSV is missing columns: {sorted(missing)}")
    return dict(
        zip(frame["itemID"], frame["training_interaction_count"].astype(int))
    )


def dataframe_history(history: pd.DataFrame) -> list[dict]:
    columns = ["item_id", "itemID", "title", "time", "domain_id", "rating"]
    return history[columns].to_dict(orient="records")


def format_history(history: Sequence[Mapping[str, object]]) -> str:
    return "; ".join(
        f"item ID: {item['itemID']}, Title: {item['title']}, "
        f"Domain ID: {item['domain_id']}"
        for item in history
    )


def make_instruction(
    user_id: object,
    history: Sequence[Mapping[str, object]],
    item_id: object,
    title: object,
    domain_id: object,
    label: str,
) -> dict:
    prompt = (
        "The user has interacted with the following items: "
        f"{format_history(history)}. Candidate item: item ID: {item_id}, "
        f"Title: {title}, Domain ID: {domain_id}. "
    )
    return {"user": str(user_id), "Input": prompt, "Output": label}


def candidate_instructions(
    user_id: object,
    history: Sequence[Mapping[str, object]],
    positive: Mapping[str, object],
    negative_ids: Sequence[str],
    titles: Mapping[str, str],
    domains: Mapping[str, str],
) -> list[dict]:
    prompts = [
        make_instruction(
            user_id, history, positive["itemID"], positive["title"],
            positive["domain_id"], "1",
        )
    ]
    for item_id in negative_ids:
        if item_id not in titles or item_id not in domains:
            raise KeyError(
                f"Missing title/domain metadata for negative item {item_id}"
            )
        prompts.append(
            make_instruction(
                user_id, history, item_id, titles[item_id], domains[item_id], "0"
            )
        )
    return prompts


def validate_binary_prompts(
    prompts: Sequence[Mapping[str, object]],
    expected_users: set[str],
    method: str,
    split: str,
) -> None:
    user_labels: dict[str, list[str]] = defaultdict(list)
    for prompt in prompts:
        user_labels[str(prompt["user"])].append(str(prompt["Output"]))
    actual_users = set(user_labels)
    if actual_users != expected_users:
        raise ValueError(
            f"{method}/{split}: user mismatch; "
            f"missing={sorted(expected_users - actual_users)[:10]}, "
            f"extra={sorted(actual_users - expected_users)[:10]}"
        )
    invalid = {
        user_id: labels
        for user_id, labels in user_labels.items()
        if Counter(labels) != Counter({"0": 1, "1": 1})
    }
    if invalid:
        raise ValueError(
            f"{method}/{split}: every user must have exactly one positive and "
            f"one negative prompt. Examples: {list(invalid.items())[:10]}"
        )


def build_training_prompts(
    train: pd.DataFrame,
    selected_users: set[str],
    method: str,
    sampler_kwargs: dict,
    shared_negatives: SharedNegatives,
    titles: Mapping[str, str],
    domains: Mapping[str, str],
) -> list[dict]:
    sampler = SAMPLERS[method]
    prompts: list[dict] = []
    found_users: set[str] = set()
    selected_train = train.loc[train["user_id"].isin(selected_users)]

    for user_id, sequence in selected_train.groupby("user_id", sort=False):
        sequence = sequence.reset_index(drop=True)
        if len(sequence) <= MIN_HISTORY:
            continue
        target_position = len(sequence) - 1
        history = sequence.iloc[:target_position].copy()
        target = sequence.iloc[target_position]
        rng = np.random.default_rng(
            stable_seed(SEED, user_id, "train_history", method, target_position)
        )
        sampled_history = sampler(
            history=history, rng=rng, **sampler_kwargs
        )
        negative_ids = shared_negatives.get(
            "train", user_id, target["itemID"],
            f"target_position:{target_position}", TRAIN_NEGATIVES,
        )
        positive = {
            "itemID": target["itemID"],
            "title": target["title"],
            "domain_id": target["domain_id"],
        }
        prompts.extend(
            candidate_instructions(
                user_id, dataframe_history(sampled_history), positive,
                negative_ids, titles, domains,
            )
        )
        found_users.add(str(user_id))

    missing_users = selected_users - found_users
    if missing_users:
        raise ValueError(
            f"{method}: {len(missing_users)} selected users were not generated. "
            f"Examples: {sorted(missing_users)[:10]}"
        )
    validate_binary_prompts(prompts, selected_users, method, "train")
    return prompts


def build_validation_prompts(
    evaluation_path: Path,
    method: str,
    shared_negatives: SharedNegatives,
    titles: Mapping[str, str],
    domains: Mapping[str, str],
) -> list[dict]:
    prompts: list[dict] = []
    validation_users: set[str] = set()
    for record in load_jsonl(evaluation_path):
        if record.get("split") != "validation":
            continue
        user_id = str(record["user_id"])
        if user_id in validation_users:
            raise ValueError(
                f"{method}: duplicate validation record for user {user_id}"
            )
        validation_users.add(user_id)
        negative_ids = shared_negatives.get(
            "validation", user_id, record["target_itemID"],
            evaluation_target_key(record), VALIDATION_NEGATIVES,
        )
        positive = {
            "itemID": record["target_itemID"],
            "title": record["target_title"],
            "domain_id": record["target_domain_id"],
        }
        prompts.extend(
            candidate_instructions(
                user_id, record["history"], positive,
                negative_ids, titles, domains,
            )
        )
    if not validation_users:
        raise ValueError(f"{method}: no validation records found in {evaluation_path}")
    validate_binary_prompts(prompts, validation_users, method, "validation")
    return prompts


def main() -> None:
    unknown_methods = set(METHODS) - set(SAMPLERS)
    if unknown_methods:
        raise ValueError(
            "construct_seq_data.SAMPLERS does not contain methods: "
            f"{sorted(unknown_methods)}. Use the updated construct_seq_data.py."
        )

    selected_users, manifest = load_selected_users(USER_MANIFEST_PATH)
    print(
        f"Loaded {len(selected_users)} existing shared training users from "
        f"{USER_MANIFEST_PATH}"
    )
    train = load_prepared_train(PREPARED_DIR / "train.csv")
    popularity = load_popularity(
        PREPARED_DIR / "item_popularity_train_only.csv"
    )
    shared_negatives = SharedNegatives(SHARED_NEGATIVES_PATH)

    catalog = pd.read_csv(
        CATALOG_INTERACTIONS,
        dtype={"user_id": str, "itemID": str, "domain_id": str},
    )
    missing_columns = {"itemID", "domain_id"} - set(catalog.columns)
    if missing_columns:
        raise ValueError(f"Catalog is missing columns: {sorted(missing_columns)}")

    titles = {
        str(item_id): title
        for item_id, title in load_item_titles(TITLES_PATH).items()
    }
    domains = dict(
        zip(catalog["itemID"].astype(str), catalog["domain_id"].astype(str))
    )
    catalog_items = set(catalog["itemID"].astype(str))
    missing_titles = sorted(catalog_items - set(titles))
    if missing_titles:
        raise ValueError(
            f"{len(missing_titles)} catalog items have no title; "
            f"examples: {missing_titles[:20]}"
        )

    embeddings = build_or_load_embeddings(
        title_map=titles,
        required_item_ids=catalog_items,
        embedding_path=EMBEDDINGS_PATH,
    )
    sampler_kwargs = {
        "budget": BUDGET,
        "embeddings": embeddings,
        "popularity": popularity,
        "eps": EPS,
        "min_samples": MIN_SAMPLES,
    }

    summaries = []
    for method in METHODS:
        method_dir = PROMPT_ROOT / method
        method_dir.mkdir(parents=True, exist_ok=True)
        train_prompts = build_training_prompts(
            train, selected_users, method, sampler_kwargs,
            shared_negatives, titles, domains,
        )
        validation_prompts = build_validation_prompts(
            PREPARED_DIR / f"{method}_evaluation.jsonl",
            method, shared_negatives, titles, domains,
        )

        train_output = method_dir / TRAIN_OUTPUT_NAME
        validation_output = method_dir / VALIDATION_OUTPUT_NAME
        write_json_atomic(train_prompts, train_output)
        write_json_atomic(validation_prompts, validation_output)

        summary = {
            "method": method,
            "shared_user_manifest": str(USER_MANIFEST_PATH),
            "manifest_seed": manifest.get("seed"),
            "sampling_seed": SEED,
            "train_users": len(selected_users),
            "train_prompt_records": len(train_prompts),
            "validation_users": len(validation_prompts) // 2,
            "validation_prompt_records": len(validation_prompts),
            "train_negatives_per_positive": TRAIN_NEGATIVES,
            "validation_negatives_per_positive": VALIDATION_NEGATIVES,
            "train_output": str(train_output),
            "validation_output": str(validation_output),
        }
        write_json_atomic(summary, method_dir / SUMMARY_NAME, indent=2)
        summaries.append(summary)
        print(
            f"{method}: train_users={summary['train_users']}, "
            f"train_prompts={summary['train_prompt_records']}, "
            f"validation_users={summary['validation_users']}, "
            f"validation_prompts={summary['validation_prompt_records']}"
        )

    write_json_atomic(
        {"methods": summaries},
        PREPARED_DIR / "new_methods_prompt_summary.json",
        indent=2,
    )


if __name__ == "__main__":
    main()
