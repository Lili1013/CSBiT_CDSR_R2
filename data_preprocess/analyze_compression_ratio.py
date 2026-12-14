#!/usr/bin/env python3
"""Measure actual sequence compression from original and clustered test files.

Expected layout (relative to --datasets-root):

    general/original_evaluation.jsonl
    general/cluster_evaluation.jsonl
    specific/beauty/original_evaluation.jsonl
    specific/beauty/cluster_evaluation.jsonl
    specific/grocery/original_evaluation.jsonl
    specific/grocery/cluster_evaluation.jsonl
    specific/toys/original_evaluation.jsonl
    specific/toys/cluster_evaluation.jsonl

The script joins records by user ID for one split (test by default), then
computes per-user, per-length-group, and per-dataset compression statistics.
Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_DATASET_DIRS = (
    "general",
    "specific/beauty",
    "specific/grocery",
    "specific/toys",
)
GROUP_ORDER = {"lt_5": 0, "5_10": 1, "11_20": 2, "gt_20": 3}
GROUP_LABEL = {
    "lt_5": "<5",
    "5_10": "5-10",
    "11_20": "11-20",
    "gt_20": ">20",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare original_evaluation.jsonl with cluster_evaluation.jsonl "
            "and report the actual compression produced by the sampler."
        )
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=Path("../datasets"),
        help="Directory containing general/ and specific/.",
    )
    parser.add_argument(
        "--dataset-dirs",
        nargs="+",
        default=list(DEFAULT_DATASET_DIRS),
        help=(
            "Dataset directories relative to --datasets-root. Default: "
            "general specific/beauty specific/grocery specific/toys."
        ),
    )
    parser.add_argument(
        "--original-name",
        default="original_evaluation.jsonl",
        help="Filename containing uncompressed histories.",
    )
    parser.add_argument(
        "--sampled-name",
        default="cluster_evaluation.jsonl",
        help="Filename containing histories sampled by the proposed method.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Only records with this split are analyzed.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=10,
        help="Sampling budget B.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("compression_analysis"),
        help="Directory for CSV and JSON outputs.",
    )
    parser.add_argument(
        "--strict-short-identity",
        action="store_true",
        help=(
            "Fail if a history with original length <= B is not exactly equal "
            "to its sampled history, including order."
        ),
    )
    parser.add_argument(
        "--allow-user-subset",
        action="store_true",
        help=(
            "Allow original and sampled files to contain different test-user "
            "sets; only their intersection will be analyzed."
        ),
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL in {path} at line {line_number}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} at line {line_number}"
                )
            yield record


def user_id_from_record(record: dict[str, Any], path: Path) -> str:
    raw_user = record.get("user_id", record.get("user"))
    if raw_user is None:
        raise ValueError(f"Record in {path} has no user_id or user field")
    return str(raw_user)


def load_split_histories(path: Path, split: str) -> dict[str, list[Any]]:
    histories: dict[str, list[Any]] = {}
    for record in load_jsonl(path):
        record_split = str(record.get("split", "")).lower()
        if record_split != split.lower():
            continue
        user_id = user_id_from_record(record, path)
        history = record.get("history")
        if not isinstance(history, list):
            raise ValueError(
                f"History for user {user_id} in {path} is not a list"
            )
        if user_id in histories:
            raise ValueError(
                f"Duplicate {split} record for user {user_id} in {path}"
            )
        histories[user_id] = history
    if not histories:
        raise ValueError(f"No split={split!r} records found in {path}")
    return histories


def canonical_item(item: Any) -> str:
    """Create a stable comparison representation for scalar or object items."""
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def is_subsequence(sampled: list[Any], original: list[Any]) -> bool:
    """Return whether sampled preserves the relative order of original items."""
    sampled_keys = [canonical_item(item) for item in sampled]
    original_keys = [canonical_item(item) for item in original]
    position = 0
    for item in original_keys:
        if position < len(sampled_keys) and sampled_keys[position] == item:
            position += 1
    return position == len(sampled_keys)


def length_group(length: int) -> str:
    if length < 5:
        return "lt_5"
    if length <= 10:
        return "5_10"
    if length <= 20:
        return "11_20"
    return "gt_20"


def safe_mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def weighted_reduction(records: list[dict[str, Any]]) -> float | None:
    original_total = sum(int(row["original_length"]) for row in records)
    sampled_total = sum(int(row["sampled_length"]) for row in records)
    if original_total == 0:
        return None
    return 1.0 - sampled_total / original_total


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "num_users": 0,
            "mean_original_length": None,
            "mean_sampled_length": None,
            "mean_compression_ratio": None,
            "weighted_compression_ratio": None,
            "fraction_compressed": None,
            "fraction_exactly_identical": None,
            "fraction_order_preserved": None,
        }
    return {
        "num_users": len(records),
        "mean_original_length": safe_mean(
            [float(row["original_length"]) for row in records]
        ),
        "mean_sampled_length": safe_mean(
            [float(row["sampled_length"]) for row in records]
        ),
        "mean_compression_ratio": safe_mean(
            [float(row["compression_ratio"]) for row in records]
        ),
        "weighted_compression_ratio": weighted_reduction(records),
        "fraction_compressed": safe_mean(
            [float(bool(row["was_compressed"])) for row in records]
        ),
        "fraction_exactly_identical": safe_mean(
            [float(bool(row["history_identical"])) for row in records]
        ),
        "fraction_order_preserved": safe_mean(
            [float(bool(row["order_preserved"])) for row in records]
        ),
    }


def analyze_dataset(
    dataset: str,
    stage: str,
    original_path: Path,
    sampled_path: Path,
    split: str,
    budget: int,
    strict_short_identity: bool,
    allow_user_subset: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    original = load_split_histories(original_path, split)
    sampled = load_split_histories(sampled_path, split)

    original_users = set(original)
    sampled_users = set(sampled)
    missing_sampled = sorted(original_users - sampled_users)
    extra_sampled = sorted(sampled_users - original_users)

    if (missing_sampled or extra_sampled) and not allow_user_subset:
        raise ValueError(
            f"User-set mismatch for {dataset}: "
            f"missing_sampled={len(missing_sampled)}, "
            f"extra_sampled={len(extra_sampled)}; "
            f"examples_missing={missing_sampled[:5]}, "
            f"examples_extra={extra_sampled[:5]}"
        )

    common_users = sorted(original_users & sampled_users)
    if not common_users:
        raise ValueError(f"No common {split} users for {dataset}")

    user_rows: list[dict[str, Any]] = []
    violations: list[str] = []
    for user_id in common_users:
        original_history = original[user_id]
        sampled_history = sampled[user_id]
        original_length = len(original_history)
        sampled_length = len(sampled_history)

        if original_length <= 0:
            raise ValueError(
                f"Original history is empty for {dataset} user {user_id}"
            )
        if sampled_length > original_length:
            violations.append(
                f"sampled_length>{original_length} for user={user_id}: "
                f"sampled_length={sampled_length}"
            )
        if sampled_length > budget:
            violations.append(
                f"sampled_length exceeds B={budget} for user={user_id}: "
                f"sampled_length={sampled_length}"
            )

        identical = sampled_history == original_history
        order_preserved = is_subsequence(sampled_history, original_history)
        short_length_mismatch = (
            original_length <= budget and sampled_length != original_length
        )
        short_identity_mismatch = original_length <= budget and not identical

        if short_length_mismatch:
            violations.append(
                f"short history changed length for user={user_id}: "
                f"original={original_length}, sampled={sampled_length}"
            )
        if strict_short_identity and short_identity_mismatch:
            violations.append(
                f"short history is not identical for user={user_id}: "
                f"length={original_length}"
            )
        if not order_preserved:
            violations.append(
                f"sampled history is not an ordered subsequence for user={user_id}"
            )

        compression_ratio = 1.0 - sampled_length / original_length
        group_key = length_group(original_length)
        user_rows.append(
            {
                "dataset": dataset,
                "stage": stage,
                "user_id": user_id,
                "length_group": GROUP_LABEL[group_key],
                "group_key": group_key,
                "original_length": original_length,
                "sampled_length": sampled_length,
                "retention_ratio": sampled_length / original_length,
                "compression_ratio": compression_ratio,
                "was_compressed": sampled_length < original_length,
                "history_identical": identical,
                "order_preserved": order_preserved,
                "short_length_mismatch": short_length_mismatch,
                "short_identity_mismatch": short_identity_mismatch,
            }
        )

    if violations:
        examples = "\n  - ".join(violations[:20])
        raise ValueError(
            f"Found {len(violations)} sampling invariant violation(s) for "
            f"{dataset}:\n  - {examples}"
        )

    overall = summarize_records(user_rows)
    long_rows = [row for row in user_rows if row["original_length"] > budget]
    long_summary = summarize_records(long_rows)
    total_users = len(user_rows)

    dataset_summary = {
        "dataset": dataset,
        "stage": stage,
        "split": split,
        "budget": budget,
        "original_path": str(original_path),
        "sampled_path": str(sampled_path),
        "num_original_users": len(original),
        "num_sampled_users": len(sampled),
        "num_analyzed_users": total_users,
        "num_users_over_budget": len(long_rows),
        "fraction_users_over_budget": len(long_rows) / total_users,
        "mean_original_length_all": overall["mean_original_length"],
        "mean_sampled_length_all": overall["mean_sampled_length"],
        "macro_compression_ratio_all": overall["mean_compression_ratio"],
        "weighted_compression_ratio_all": overall[
            "weighted_compression_ratio"
        ],
        "fraction_users_actually_compressed": overall["fraction_compressed"],
        "mean_original_length_over_budget": long_summary[
            "mean_original_length"
        ],
        "mean_sampled_length_over_budget": long_summary[
            "mean_sampled_length"
        ],
        "macro_compression_ratio_over_budget": long_summary[
            "mean_compression_ratio"
        ],
        "weighted_compression_ratio_over_budget": long_summary[
            "weighted_compression_ratio"
        ],
        "fraction_short_histories_identical": safe_mean(
            [
                float(bool(row["history_identical"]))
                for row in user_rows
                if row["original_length"] <= budget
            ]
        ),
        "fraction_all_histories_order_preserved": overall[
            "fraction_order_preserved"
        ],
        "missing_sampled_users": len(missing_sampled),
        "extra_sampled_users": len(extra_sampled),
    }

    grouped_rows: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in user_rows:
        grouped[str(row["group_key"])].append(row)
    for group_key in sorted(grouped, key=lambda key: GROUP_ORDER[key]):
        rows = grouped[group_key]
        summary = summarize_records(rows)
        grouped_rows.append(
            {
                "dataset": dataset,
                "stage": stage,
                "group_key": group_key,
                "length_group": GROUP_LABEL[group_key],
                "num_users": len(rows),
                "user_percentage": len(rows) / total_users,
                **{key: value for key, value in summary.items() if key != "num_users"},
            }
        )

    return dataset_summary, grouped_rows, user_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_percent(value: Any) -> str:
    if value is None or not isinstance(value, (int, float)) or math.isnan(value):
        return "NA"
    return f"{100.0 * value:.2f}%"


def main() -> int:
    args = parse_args()
    if args.budget <= 0:
        raise ValueError("--budget must be a positive integer")

    all_summaries: list[dict[str, Any]] = []
    all_grouped_rows: list[dict[str, Any]] = []
    all_user_rows: list[dict[str, Any]] = []

    for relative_dir_text in args.dataset_dirs:
        relative_dir = Path(relative_dir_text)
        dataset_dir = args.datasets_root / relative_dir
        dataset = relative_dir.name
        stage = "Stage 1" if relative_dir.parts[0].lower() == "general" else "Stage 2"
        original_path = dataset_dir / args.original_name
        sampled_path = dataset_dir / args.sampled_name
        summary, grouped_rows, user_rows = analyze_dataset(
            dataset=dataset,
            stage=stage,
            original_path=original_path,
            sampled_path=sampled_path,
            split=args.split,
            budget=args.budget,
            strict_short_identity=args.strict_short_identity,
            allow_user_subset=args.allow_user_subset,
        )
        all_summaries.append(summary)
        all_grouped_rows.extend(grouped_rows)
        all_user_rows.extend(user_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.output_dir / "compression_summary.csv"
    group_csv = args.output_dir / "compression_by_length_group.csv"
    users_csv = args.output_dir / "compression_per_user.csv"
    summary_json = args.output_dir / "compression_summary.json"

    write_csv(summary_csv, all_summaries)
    write_csv(group_csv, all_grouped_rows)
    write_csv(users_csv, all_user_rows)
    summary_json.write_text(
        json.dumps(
            {
                "datasets_root": str(args.datasets_root),
                "dataset_dirs": args.dataset_dirs,
                "split": args.split,
                "budget": args.budget,
                "original_filename": args.original_name,
                "sampled_filename": args.sampled_name,
                "dataset_summaries": all_summaries,
                "length_group_summaries": all_grouped_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Actual compression summary")
    print("=" * 80)
    for row in all_summaries:
        print(
            f"{row['stage']} / {row['dataset']}: "
            f"users={row['num_analyzed_users']}, "
            f"n>B={row['num_users_over_budget']} "
            f"({format_percent(row['fraction_users_over_budget'])}), "
            f"CR_all(macro)={format_percent(row['macro_compression_ratio_all'])}, "
            f"CR_all(weighted)="
            f"{format_percent(row['weighted_compression_ratio_all'])}, "
            f"CR_n>B(macro)="
            f"{format_percent(row['macro_compression_ratio_over_budget'])}, "
            f"actually_compressed="
            f"{format_percent(row['fraction_users_actually_compressed'])}"
        )
    print("=" * 80)
    print(f"Saved: {summary_csv}")
    print(f"Saved: {group_csv}")
    print(f"Saved: {users_csv}")
    print(f"Saved: {summary_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
