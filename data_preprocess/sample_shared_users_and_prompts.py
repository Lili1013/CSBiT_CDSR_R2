"""Create aligned Step-1 prompt subsets for every sampling method.

The script selects 20,000 shared users:
  * 5,000 ordinary users whose last-only training history length is <= B;
  * 15,000 long-sequence users whose training history length is > B.

For train_mode="last_only", the final row in each user's train.csv sequence is
the positive target, so the effective history length is group_size - 1.
Every selected user must have exactly one positive and one negative prompt.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


# Modify these defaults directly when needed.
PREPARED_DIR = Path("/data/lwang9/CSBiT_CDSR_R2/datasets/general")
PROMPT_ROOT = PREPARED_DIR / "step1_prompts"

METHODS = [
    "original",
    "cluster",
    "cluster_top",
    "recency",
    "random",
    "popularity",
    "popularity_top",
]

BUDGET = 10
NUM_ORDINARY_USERS = 5_000
NUM_LONG_USERS = 15_000
SEED = 2026

SOURCE_PROMPT_NAME = "train_prompt.json"
OUTPUT_PROMPT_NAME = "train_prompt_sampled_20000_users.json"
USER_MANIFEST_NAME = "shared_train_users_20000.json"
SUMMARY_NAME = "sampled_prompt_summary.json"


def load_json_array(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def write_json_atomic(data: object, path: Path, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent)
    temporary.replace(path)


def validate_prompt_records(
    records: list[dict],
    expected_users: set[str],
    method: str,
) -> dict:
    required = {"user", "Input", "Output"}
    user_labels: dict[str, list[str]] = defaultdict(list)

    for index, record in enumerate(records):
        missing = required - set(record)
        if missing:
            raise ValueError(
                f"{method}: record {index} is missing fields {sorted(missing)}"
            )
        user_id = str(record["user"])
        label = str(record["Output"])
        if label not in {"0", "1"}:
            raise ValueError(
                f"{method}: user {user_id} has invalid label {label!r}"
            )
        user_labels[user_id].append(label)

    actual_users = set(user_labels)
    missing_users = expected_users - actual_users
    extra_users = actual_users - expected_users
    if missing_users or extra_users:
        raise ValueError(
            f"{method}: selected-user alignment failed. "
            f"missing={sorted(missing_users)[:10]}, "
            f"extra={sorted(extra_users)[:10]}"
        )

    invalid_users = {
        user_id: labels
        for user_id, labels in user_labels.items()
        if Counter(labels) != Counter({"0": 1, "1": 1})
    }
    if invalid_users:
        examples = list(invalid_users.items())[:10]
        raise ValueError(
            f"{method}: every selected user must have exactly one positive and "
            f"one negative prompt. Invalid examples: {examples}"
        )

    label_counts = Counter(str(record["Output"]) for record in records)
    return {
        "method": method,
        "num_users": len(actual_users),
        "num_prompt_records": len(records),
        "positive_records": label_counts["1"],
        "negative_records": label_counts["0"],
    }


def main() -> None:
    train_path = PREPARED_DIR / "train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Training CSV does not exist: {train_path}")

    train = pd.read_csv(train_path, dtype={"user_id": str, "itemID": str})
    if "user_id" not in train.columns:
        raise ValueError(f"{train_path} has no user_id column")

    # last_only: the last training interaction is the target.
    sequence_lengths = train.groupby("user_id", sort=False).size()
    history_lengths = sequence_lengths - 1

    # Only users that actually have prompts can be selected. This also removes
    # users excluded by min_history during instruction construction.
    reference_method = "original"
    reference_path = PROMPT_ROOT / reference_method / SOURCE_PROMPT_NAME
    reference_records = load_json_array(reference_path)
    prompt_users = {str(record["user"]) for record in reference_records}

    ordinary_candidates = sorted(
        user_id
        for user_id, length in history_lengths.items()
        if int(length) <= BUDGET and str(user_id) in prompt_users
    )
    long_candidates = sorted(
        user_id
        for user_id, length in history_lengths.items()
        if int(length) > BUDGET and str(user_id) in prompt_users
    )

    if len(ordinary_candidates) < NUM_ORDINARY_USERS:
        raise ValueError(
            f"Only {len(ordinary_candidates)} ordinary users are available; "
            f"{NUM_ORDINARY_USERS} requested"
        )
    if len(long_candidates) < NUM_LONG_USERS:
        raise ValueError(
            f"Only {len(long_candidates)} long-sequence users are available; "
            f"{NUM_LONG_USERS} requested. Reduce NUM_LONG_USERS or BUDGET."
        )

    rng = random.Random(SEED)
    selected_ordinary = sorted(
        rng.sample(ordinary_candidates, NUM_ORDINARY_USERS)
    )
    selected_long = sorted(rng.sample(long_candidates, NUM_LONG_USERS))
    selected_users = set(selected_ordinary) | set(selected_long)
    if len(selected_users) != NUM_ORDINARY_USERS + NUM_LONG_USERS:
        raise RuntimeError("Ordinary and long-sequence user groups overlap")

    manifest = {
        "seed": SEED,
        "budget": BUDGET,
        "train_mode": "last_only",
        "history_length_definition": "number of train.csv rows for user minus 1",
        "ordinary_condition": "history_length <= budget",
        "long_condition": "history_length > budget",
        "num_ordinary_users": len(selected_ordinary),
        "num_long_users": len(selected_long),
        "num_total_users": len(selected_users),
        "ordinary_users": selected_ordinary,
        "long_users": selected_long,
        "history_lengths": {
            user_id: int(history_lengths.loc[user_id])
            for user_id in sorted(selected_users)
        },
    }
    manifest_path = PREPARED_DIR / USER_MANIFEST_NAME
    write_json_atomic(manifest, manifest_path, indent=2)

    method_summaries = []
    for method in METHODS:
        input_path = PROMPT_ROOT / method / SOURCE_PROMPT_NAME
        output_path = PROMPT_ROOT / method / OUTPUT_PROMPT_NAME
        records = load_json_array(input_path)
        sampled_records = [
            record for record in records if str(record["user"]) in selected_users
        ]
        summary = validate_prompt_records(
            sampled_records, selected_users, method
        )
        summary["input_file"] = str(input_path)
        summary["output_file"] = str(output_path)
        write_json_atomic(sampled_records, output_path)
        method_summaries.append(summary)
        print(
            f"{method}: users={summary['num_users']}, "
            f"prompts={summary['num_prompt_records']}, "
            f"positive={summary['positive_records']}, "
            f"negative={summary['negative_records']}"
        )

    result = {
        "manifest_file": str(manifest_path),
        "seed": SEED,
        "budget": BUDGET,
        "candidate_counts": {
            "ordinary": len(ordinary_candidates),
            "long": len(long_candidates),
        },
        "selected_counts": {
            "ordinary": len(selected_ordinary),
            "long": len(selected_long),
            "total": len(selected_users),
        },
        "expected_prompts_per_method": 2 * len(selected_users),
        "methods": method_summaries,
    }
    summary_path = PREPARED_DIR / SUMMARY_NAME
    write_json_atomic(result, summary_path, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
