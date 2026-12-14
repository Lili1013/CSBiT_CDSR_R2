"""Analyze pairwise overlap among prepared sampling-method sequences.

Reads files such as cluster_evaluation.jsonl and compares records with the
same (user_id, split). Results are reported for all users and separately for
users whose original history length exceeds the sampling budget.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Hashable, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd


DEFAULT_METHODS = [
    "original",
    "cluster",
    "cluster_top",
    "recency",
    "random",
    "popularity",
    "popularity_top",
]


def load_method_records(path: Path, expected_method: str) -> Dict[tuple[str, str], dict]:
    records: Dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path}, line {line_number}") from exc

            required = {
                "user_id",
                "split",
                "method",
                "history_length_before",
                "history_length_after",
                "history",
                "target_itemID",
            }
            missing = required - set(record)
            if missing:
                raise ValueError(
                    f"{path}, line {line_number} is missing fields: {sorted(missing)}"
                )
            if record["method"] != expected_method:
                raise ValueError(
                    f"Expected method={expected_method!r}, found {record['method']!r} "
                    f"in {path}, line {line_number}"
                )
            key = (str(record["user_id"]), str(record["split"]))
            if key in records:
                raise ValueError(f"Duplicate user/split key {key} in {path}")
            records[key] = record
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def multiset_overlap(a: Sequence[Hashable], b: Sequence[Hashable]) -> dict:
    counter_a, counter_b = Counter(a), Counter(b)
    intersection = sum((counter_a & counter_b).values())
    union = sum((counter_a | counter_b).values())
    len_a, len_b = len(a), len(b)
    return {
        "intersection": intersection,
        "jaccard": intersection / union if union else 1.0,
        "overlap_shorter": intersection / min(len_a, len_b)
        if min(len_a, len_b)
        else 1.0,
        "overlap_longer": intersection / max(len_a, len_b)
        if max(len_a, len_b)
        else 1.0,
    }


def extract_item_ids(record: dict) -> list[str]:
    return [str(item["itemID"]) for item in record["history"]]


def extract_interaction_ids(record: dict) -> list[tuple[str, str]]:
    """Distinguish repeated interactions with the same item using time."""
    return [
        (str(item["itemID"]), str(item.get("time", "")))
        for item in record["history"]
    ]


def validate_alignment(method_records: Dict[str, Dict[tuple[str, str], dict]]) -> list:
    reference_method = next(iter(method_records))
    reference_keys = set(method_records[reference_method])
    for method, records in method_records.items():
        keys = set(records)
        if keys != reference_keys:
            missing = sorted(reference_keys - keys)[:10]
            extra = sorted(keys - reference_keys)[:10]
            raise ValueError(
                f"Record keys for {method} do not match {reference_method}. "
                f"Missing examples={missing}; extra examples={extra}"
            )

    for key in reference_keys:
        targets = {
            str(records[key]["target_itemID"])
            for records in method_records.values()
        }
        before_lengths = {
            int(records[key]["history_length_before"])
            for records in method_records.values()
        }
        if len(targets) != 1:
            raise ValueError(f"Methods use different targets for {key}: {targets}")
        if len(before_lengths) != 1:
            raise ValueError(
                f"Methods use different pre-sampling history lengths for {key}: "
                f"{before_lengths}"
            )
    return sorted(reference_keys)


def create_pairwise_rows(
    method_records: Dict[str, Dict[tuple[str, str], dict]],
    keys: Iterable[tuple[str, str]],
    budget: int,
) -> Iterator[dict]:
    for method_a, method_b in itertools.combinations(method_records, 2):
        records_a, records_b = method_records[method_a], method_records[method_b]
        for user_id, split in keys:
            record_a = records_a[(user_id, split)]
            record_b = records_b[(user_id, split)]
            item_a, item_b = extract_item_ids(record_a), extract_item_ids(record_b)
            interaction_a = extract_interaction_ids(record_a)
            interaction_b = extract_interaction_ids(record_b)
            item_metrics = multiset_overlap(item_a, item_b)
            interaction_metrics = multiset_overlap(interaction_a, interaction_b)
            before_length = int(record_a["history_length_before"])
            yield {
                "user_id": user_id,
                "split": split,
                "method_a": method_a,
                "method_b": method_b,
                "history_length_before": before_length,
                "length_a": len(item_a),
                "length_b": len(item_b),
                "sampling_triggered": before_length > budget,
                "common_item_count": item_metrics["intersection"],
                "item_jaccard": item_metrics["jaccard"],
                "item_overlap_shorter": item_metrics["overlap_shorter"],
                "item_overlap_longer": item_metrics["overlap_longer"],
                "common_interaction_count": interaction_metrics["intersection"],
                "interaction_jaccard": interaction_metrics["jaccard"],
                "interaction_overlap_shorter": interaction_metrics["overlap_shorter"],
                "interaction_overlap_longer": interaction_metrics["overlap_longer"],
                "exact_item_sequence_match": int(item_a == item_b),
                "exact_interaction_sequence_match": int(interaction_a == interaction_b),
            }


def describe_group(group: pd.DataFrame) -> dict:
    output = {
        "num_comparisons": len(group),
        "num_unique_users": group["user_id"].nunique(),
        "mean_length_a": group["length_a"].mean(),
        "mean_length_b": group["length_b"].mean(),
    }
    metric_columns = [
        "common_item_count",
        "item_jaccard",
        "item_overlap_shorter",
        "item_overlap_longer",
        "common_interaction_count",
        "interaction_jaccard",
        "interaction_overlap_shorter",
        "interaction_overlap_longer",
        "exact_item_sequence_match",
        "exact_interaction_sequence_match",
    ]
    for column in metric_columns:
        values = group[column].astype(float)
        output[f"mean_{column}"] = values.mean()
        output[f"median_{column}"] = values.median()
        output[f"std_{column}"] = values.std(ddof=0)
        output[f"q25_{column}"] = values.quantile(0.25)
        output[f"q75_{column}"] = values.quantile(0.75)
    return output


def summarize_pairwise(per_record: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, scoped in (
        ("all_users", per_record),
        ("sampling_triggered_only", per_record[per_record["sampling_triggered"]]),
    ):
        if scoped.empty:
            continue
        split_groups = [(split, frame) for split, frame in scoped.groupby("split")]
        split_groups.append(("all_splits", scoped))
        for split, split_frame in split_groups:
            for (method_a, method_b), group in split_frame.groupby(
                ["method_a", "method_b"], sort=False
            ):
                row = {
                    "scope": scope,
                    "split": split,
                    "method_a": method_a,
                    "method_b": method_b,
                }
                row.update(describe_group(group))
                rows.append(row)
    return pd.DataFrame(rows)


def save_jaccard_matrix(summary: pd.DataFrame, methods: Sequence[str], path: Path) -> None:
    selected = summary[
        (summary["scope"] == "sampling_triggered_only")
        & (summary["split"] == "all_splits")
    ]
    matrix = pd.DataFrame(np.eye(len(methods)), index=methods, columns=methods)
    for row in selected.itertuples(index=False):
        value = row.mean_item_jaccard
        matrix.loc[row.method_a, row.method_b] = value
        matrix.loc[row.method_b, row.method_a] = value
    matrix.index.name = "method"
    matrix.to_csv(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepared_dir",
        type=str,
        # default="/data/lwang9/CSBiT_CDSR_R2/datasets/general",
        default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/beauty",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        # default="/data/lwang9/CSBiT_CDSR_R2/datasets/general/overlap_analysis",
        default="/data/lwang9/CSBiT_CDSR_R2/datasets/specific/beauty/overlap_analysis",
    )
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--save_per_record", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepared_dir, output_dir = Path(args.prepared_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_records = {}
    for method in args.methods:
        path = prepared_dir / f"{method}_evaluation.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing method file: {path}")
        method_records[method] = load_method_records(path, method)

    keys = validate_alignment(method_records)
    per_record = pd.DataFrame(
        create_pairwise_rows(method_records, keys, budget=args.budget)
    )
    summary = summarize_pairwise(per_record)
    summary.to_csv(output_dir / "pairwise_overlap_summary.csv", index=False)
    save_jaccard_matrix(
        summary,
        args.methods,
        output_dir / "sampling_triggered_item_jaccard_matrix.csv",
    )
    if args.save_per_record:
        per_record.to_csv(output_dir / "pairwise_overlap_per_record.csv", index=False)

    triggered = per_record[per_record["sampling_triggered"]]
    print(f"Methods: {args.methods}")
    print(f"Aligned user/split records: {len(keys)}")
    print(
        "Records with history_length_before > budget: "
        f"{triggered[['user_id', 'split']].drop_duplicates().shape[0]}"
    )
    print(f"Saved: {output_dir / 'pairwise_overlap_summary.csv'}")


if __name__ == "__main__":
    main()
