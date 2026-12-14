"""Build Step-1 instructions using one shared negative-sample manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from loguru import logger

from construct_seq_data import SAMPLERS, build_or_load_embeddings, load_item_titles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # parser.add_argument("--prepared_dir", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/general")
    parser.add_argument("--prepared_dir", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/grocery")
    # parser.add_argument("--catalog_interactions", type=str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/inter_data.csv")
    parser.add_argument("--catalog_interactions", type=str,
                        default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/specific/grocery/inter_data.csv")
    # parser.add_argument("--titles", type=str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/ID_title.txt")
    parser.add_argument("--titles", type=str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/specific/grocery/ID_title.txt")
    # parser.add_argument("--embeddings", type=str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/item_embedding_ds_8B.pt")
    parser.add_argument("--embeddings", type=str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/specific/grocery/item_embedding_ds_8B.pt")
    # parser.add_argument("--shared_negatives", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/general/shared_negative_samples.jsonl")
    parser.add_argument("--shared_negatives", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/grocery/shared_negative_samples.jsonl")
    # parser.add_argument("--output_dir", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/general/step1_prompts")
    parser.add_argument("--output_dir", type=str, default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/grocery/step2_prompts")
    parser.add_argument("--method", choices=sorted(SAMPLERS), default="original")
    parser.add_argument("--train_mode", choices=["all_prefixes", "last_only"], default="last_only")
    parser.add_argument("--min_history", type=int, default=2)
    parser.add_argument("--train_negatives", type=int, default=1)
    parser.add_argument("--validation_negatives", type=int, default=99)
    parser.add_argument("--test_negatives", type=int, default=99)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--eps", type=float, default=0.4)
    parser.add_argument("--min_samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def stable_seed(global_seed: int, *parts: object) -> int:
    key = "|".join([str(global_seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def load_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}, line {line_number}") from exc


def evaluation_target_key(record: dict) -> str:
    for field in ("target_time", "target_sequence_position", "target_position"):
        if field in record and record[field] is not None:
            return f"{field}:{record[field]}"
    raise ValueError("Evaluation record has no stable target position/time field")


class SharedNegatives:
    def __init__(self, path: str | Path) -> None:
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
            negatives = tuple(str(item) for item in record["negative_itemIDs"])
            if len(negatives) != len(set(negatives)):
                raise ValueError(f"Duplicate negative item in key: {key}")
            self.samples[key] = negatives

    def get(self, split: str, user_id: object, target_item_id: object, target_key: str, expected_count: int) -> tuple[str, ...]:
        key = (split, str(user_id), str(target_item_id), target_key)
        if key not in self.samples:
            raise KeyError(f"Shared negatives do not contain key: {key}")
        negatives = self.samples[key]
        if len(negatives) != expected_count:
            raise ValueError(f"{key} has {len(negatives)} negatives; expected {expected_count}")
        return negatives


def load_prepared_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"user_id": str, "item_id": str, "itemID": str, "domain_id": str})
    required = {"user_id", "item_id", "itemID", "time", "domain_id", "rating", "title"}
    if missing := required - set(df.columns):
        raise ValueError(f"Prepared CSV is missing columns: {sorted(missing)}")
    order = ["user_id", "sequence_position"] if "sequence_position" in df.columns else ["user_id", "time"]
    return df.sort_values(order, kind="mergesort").reset_index(drop=True)


def load_popularity(path: Path) -> dict[str, int]:
    df = pd.read_csv(path, dtype={"itemID": str})
    return dict(zip(df["itemID"], df["training_interaction_count"].astype(int)))


def format_history(history: Sequence[Mapping[str, object]]) -> str:
    return "; ".join(
        f"item ID: {item['itemID']}, Title: {item['title']}, Domain ID: {item['domain_id']}"
        for item in history
    )


def make_instruction(user_id: str, history: Sequence[Mapping[str, object]], item_id: str, title: str, domain_id: str, label: str) -> dict:
    prompt = (
        "The user has interacted with the following items: "
        f"{format_history(history)}. Candidate item: item ID: {item_id}, "
        f"Title: {title}, Domain ID: {domain_id}. "
    )
    return {"user": str(user_id), "Input": prompt, "Output": label}


def candidate_instructions(user_id: str, history: Sequence[Mapping[str, object]], positive: Mapping[str, object], negatives: Sequence[str], titles: Mapping[str, str], domains: Mapping[str, str]) -> Iterator[dict]:
    yield make_instruction(user_id, history, str(positive["itemID"]), str(positive["title"]), str(positive["domain_id"]), "1")
    for item_id in negatives:
        if item_id not in titles or item_id not in domains:
            raise KeyError(f"Missing title/domain metadata for negative item {item_id}")
        yield make_instruction(user_id, history, item_id, titles[item_id], domains[item_id], "0")


def dataframe_history(history: pd.DataFrame) -> list[dict]:
    return history[["item_id", "itemID", "title", "time", "domain_id", "rating"]].to_dict("records")


def generate_train(train: pd.DataFrame, method: str, sampler_kwargs: dict, negatives: SharedNegatives, titles: Mapping[str, str], domains: Mapping[str, str], args: argparse.Namespace) -> Iterator[dict]:
    sampler = SAMPLERS[method]
    num = 0
    for user_id, sequence in train.groupby("user_id", sort=False):
        if num % 10000 == 0:
            logger.info(num)
        sequence = sequence.reset_index(drop=True)
        if len(sequence) <= args.min_history:
            continue
        positions = [len(sequence) - 1] if args.train_mode == "last_only" else range(args.min_history, len(sequence))
        for position in positions:
            history, target = sequence.iloc[:position].copy(), sequence.iloc[position]
            rng = np.random.default_rng(stable_seed(args.seed, user_id, "train_history", method, position))
            sampled = sampler(history=history, rng=rng, **sampler_kwargs)
            negative_ids = negatives.get("train", user_id, target["itemID"], f"target_position:{position}", args.train_negatives)
            positive = {"itemID": target["itemID"], "title": target["title"], "domain_id": target["domain_id"]}
            yield from candidate_instructions(str(user_id), dataframe_history(sampled), positive, negative_ids, titles, domains)
        num += 1

def generate_evaluation(path: Path, split: str, expected_count: int, negatives: SharedNegatives, titles: Mapping[str, str], domains: Mapping[str, str]) -> Iterator[dict]:
    num = 0
    for record in load_jsonl(path):
        if num % 10000 == 0:
            logger.info(num)
        if record["split"] != split:
            continue
        negative_ids = negatives.get(split, record["user_id"], record["target_itemID"], evaluation_target_key(record), expected_count)
        positive = {"itemID": record["target_itemID"], "title": record["target_title"], "domain_id": record["target_domain_id"]}
        num += 1
        yield from candidate_instructions(str(record["user_id"]), record["history"], positive, negative_ids, titles, domains)


def write_json_array(records: Iterable[dict], path: Path) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        handle.write("[\n")
        for record in records:
            if count:
                handle.write(",\n")
            handle.write(json.dumps(record, ensure_ascii=False, indent=2))
            count += 1
        handle.write("\n]\n")
    return count


def main() -> None:
    args = parse_args()
    logger.info(args.method)
    prepared_dir = Path(args.prepared_dir)
    output_dir = Path(args.output_dir) / args.method
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_csv(args.catalog_interactions, dtype={"user_id": str, "itemID": str, "domain_id": str})
    titles = {str(k): v for k, v in load_item_titles(args.titles).items()}
    domains = dict(zip(catalog["itemID"].astype(str), catalog["domain_id"].astype(str)))
    catalog_items = set(catalog["itemID"].astype(str))
    if missing := sorted(catalog_items - set(titles)):
        raise ValueError(f"{len(missing)} catalog items have no title; examples: {missing[:20]}")

    shared_negatives = SharedNegatives(args.shared_negatives)
    train = load_prepared_csv(prepared_dir / "train.csv")
    popularity = load_popularity(prepared_dir / "item_popularity_train_only.csv")
    embeddings: Mapping[str, np.ndarray] = {}
    if args.method in {"cluster", "cluster_top","cluster_random","cluster_recency"}:
        embeddings = build_or_load_embeddings(title_map=titles, required_item_ids=catalog_items, embedding_path=args.embeddings)
    sampler_kwargs = {"budget": args.budget, "embeddings": embeddings, "popularity": popularity, "eps": args.eps, "min_samples": args.min_samples}
    logger.info("process train")
    train_count = write_json_array(generate_train(train, args.method, sampler_kwargs, shared_negatives, titles, domains, args), output_dir / "train_prompt.json")
    logger.info("process validation")
    evaluation_path = prepared_dir / f"{args.method}_evaluation.jsonl"
    validation_count = write_json_array(generate_evaluation(evaluation_path, "validation", args.validation_negatives, shared_negatives, titles, domains), output_dir / "validation_prompt.json")
    test_count = write_json_array(generate_evaluation(evaluation_path, "test", args.test_negatives, shared_negatives, titles, domains), output_dir / "test_prompt.json")

    # summary = {
    #     "method": args.method,
    #     "train_mode": args.train_mode,
    #     "shared_negatives": str(args.shared_negatives),
    #     "train_prompt_records": train_count,
    #     "validation_prompt_records": validation_count,
    #     "test_prompt_records": test_count,
    #     "train_negatives_per_positive": args.train_negatives,
    #     "validation_negatives_per_positive": args.validation_negatives,
    #     "test_negatives_per_positive": args.test_negatives,
    #     "seed": args.seed,
    # }
    # (output_dir / "instruction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
