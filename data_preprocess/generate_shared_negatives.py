"""Generate one shared negative-sample manifest for every sampling method.

The manifest is generated once and then consumed by build_step1_instructions.py.
Negatives exclude every item the user interacted with in the complete catalog.
Output: shared_negative_samples.jsonl
each record formate:
{
  "split": "train",
  "user_id": "A123USER",
  "target_itemID": "1024",
  "target_key": "target_position:7",
  "negative_itemIDs": ["5832"]
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from loguru import logger


BUILD_TEST = True #this parameter controls whether produce the test prompts

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # parser.add_argument(
    #     "--prepared_dir",
    #     type=str,
    #     default="/data/lwang9/CSBiT_CDSR_R2/datasets/general",
    # )
    parser.add_argument(
        "--prepared_dir",
        type=str,
        default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/toys",
    )
    # parser.add_argument(
    #     "--catalog_interactions",
    #     type=str,
    #     default=(
    #         "/data/lwang9/CDR_data_process/data_process_LLM_CDR/"
    #         "datasets/general/inter_data.csv"
    #     ),
    # )
    parser.add_argument(
        "--catalog_interactions",
        type=str,
        default=(
            "/data/lwang9/CDR_data_process/data_process_LLM_CDR/"
            "datasets/specific/toys/inter_data.csv"
        ),
    )
    parser.add_argument(
        "--evaluation_file",
        type=str,
        default="original_evaluation.jsonl",
        help="Canonical evaluation file. It must contain both validation and test.",
    )
    # parser.add_argument(
    #     "--output_file",
    #     type=str,
    #     default=(
    #         "/data/lwang9/CSBiT_CDSR_R2/datasets/general/"
    #         "shared_negative_samples.jsonl"
    #     ),
    # )
    parser.add_argument(
        "--output_file",
        type=str,
        default=(
            "/data/lwang9/CSBiT_CDSR_R2/datasets/specific/toys/"
            "shared_negative_samples.jsonl"
        ),
    )
    parser.add_argument(
        "--train_mode",
        choices=["all_prefixes", "last_only"],
        default="last_only",
    )
    parser.add_argument("--min_history", type=int, default=2)
    parser.add_argument("--train_negatives", type=int, default=1)
    parser.add_argument("--validation_negatives", type=int, default=99)
    parser.add_argument("--test_negatives", type=int, default=99)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow_fewer_negatives", action="store_true")
    return parser.parse_args()


def stable_seed(global_seed: int, *parts: object) -> int:
    key = "|".join([str(global_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def load_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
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
    raise ValueError(
        "Every evaluation record must contain target_time, "
        "target_sequence_position, or target_position so that methods align."
    )


class NegativePool:
    def __init__(self, catalog: pd.DataFrame, seed: int, allow_fewer: bool) -> None:
        self.seed = seed
        self.allow_fewer = allow_fewer
        self.all_items = tuple(sorted(catalog["itemID"].astype(str).unique()))
        self.user_items = {
            str(user_id): frozenset(group["itemID"].astype(str))
            for user_id, group in catalog.groupby("user_id", sort=False)
        }

    def sample(
        self,
        split: str,
        user_id: str,
        target_item_id: str,
        target_key: str,
        count: int,
    ) -> list[str]:
        interacted = self.user_items.get(user_id, frozenset())
        pool = tuple(item for item in self.all_items if item not in interacted)
        if len(pool) < count and not self.allow_fewer:
            raise ValueError(
                f"{split}/{user_id} has {len(pool)} valid negatives; {count} required"
            )
        sample_size = min(count, len(pool))
        rng = np.random.default_rng(
            stable_seed(self.seed, split, user_id, target_item_id, target_key)
        )
        positions = rng.choice(len(pool), size=sample_size, replace=False)
        return [pool[int(position)] for position in positions]


def make_record(
    pool: NegativePool,
    split: str,
    user_id: object,
    target_item_id: object,
    target_key: str,
    count: int,
) -> dict:
    user_id = str(user_id)
    target_item_id = str(target_item_id)
    return {
        "split": split,
        "user_id": user_id,
        "target_itemID": target_item_id,
        "target_key": target_key,
        "negative_itemIDs": pool.sample(
            split, user_id, target_item_id, target_key, count
        ),
    }


def main() -> None:
    args = parse_args()
    if args.min_history < 1:
        raise ValueError("--min_history must be at least 1")
    if min(args.train_negatives, args.validation_negatives, args.test_negatives) < 0:
        raise ValueError("Negative counts cannot be negative")

    prepared_dir = Path(args.prepared_dir)
    evaluation_path = Path(args.evaluation_file)
    if not evaluation_path.is_absolute():
        evaluation_path = prepared_dir / evaluation_path

    catalog = pd.read_csv(
        args.catalog_interactions, dtype={"user_id": str, "itemID": str}
    )
    required = {"user_id", "itemID"}
    if missing := required - set(catalog.columns):
        raise ValueError(f"Catalog is missing columns: {sorted(missing)}")

    train = pd.read_csv(
        prepared_dir / "train.csv",
        dtype={"user_id": str, "itemID": str},
    )
    if "sequence_position" in train.columns:
        train = train.sort_values(["user_id", "sequence_position"], kind="mergesort")
    else:
        train = train.sort_values(["user_id", "time"], kind="mergesort")

    pool = NegativePool(catalog, args.seed, args.allow_fewer_negatives)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0, "test": 0}
    seen: set[tuple[str, str, str, str]] = set()

    with output_path.open("w", encoding="utf-8") as handle:
        logger.info("process train")
        num = 0
        for user_id, sequence in train.groupby("user_id", sort=False):
            if num % 1000 == 0:
                logger.info(num)
            sequence = sequence.reset_index(drop=True)
            if len(sequence) <= args.min_history:
                continue
            positions = (
                [len(sequence) - 1]
                if args.train_mode == "last_only"
                else range(args.min_history, len(sequence))
            )
            for position in positions:
                target = sequence.iloc[position]
                target_key = f"target_position:{position}"
                record = make_record(
                    pool,
                    "train",
                    user_id,
                    target["itemID"],
                    target_key,
                    args.train_negatives,
                )
                key = ("train", str(user_id), str(target["itemID"]), target_key)
                if key in seen:
                    raise ValueError(f"Duplicate negative-sample key: {key}")
                seen.add(key)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["train"] += 1
            num += 1
        logger.info("process evaluation")
        num = 0
        for record in load_jsonl(evaluation_path):
            if num % 1000 == 0:
                logger.info(num)
            split = str(record["split"])
            if split not in {"validation", "test"}:
                continue
            if split == "validation":
                count = args.validation_negatives
            elif split == "test":
                if not BUILD_TEST:
                    continue
                count = args.test_negatives
            else:
                continue
            target_key = evaluation_target_key(record)
            user_id = str(record["user_id"])
            target_item_id = str(record["target_itemID"])
            key = (split, user_id, target_item_id, target_key)
            if key in seen:
                raise ValueError(f"Duplicate negative-sample key: {key}")
            seen.add(key)
            count = (
                args.validation_negatives if split == "validation" else args.test_negatives
            )
            output_record = make_record(
                pool, split, user_id, target_item_id, target_key, count
            )
            handle.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            counts[split] += 1
            num += 1

    # summary = {
    #     "output_file": str(output_path),
    #     "canonical_evaluation_file": str(evaluation_path),
    #     "train_mode": args.train_mode,
    #     "min_history": args.min_history,
    #     "seed": args.seed,
    #     "negative_counts": {
    #         "train": args.train_negatives,
    #         "validation": args.validation_negatives,
    #         "test": args.test_negatives,
    #     },
    #     "sample_counts": counts,
    # }
    # summary_path = output_path.with_suffix(".summary.json")
    # summary_path.write_text(
    #     json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    # )
    # print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
