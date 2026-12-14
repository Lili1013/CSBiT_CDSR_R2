#!/usr/bin/env python3
"""Evaluate a MostPop baseline with shared test candidates.

The script deliberately does NOT sample negatives.  It ranks exactly the
positive item and the negatives supplied by the existing evaluation pipeline,
so MostPop is directly comparable with the other methods.

Place this script in the ``source_code`` directory and run it directly:

    python evaluate_mostpop.py

It automatically processes Beauty, Grocery, and Toys under ``../datasets``
relative to this script and writes results to ``results/mostpop``.

In addition to the general result, the script reports warm-item, cold-item,
and cold-user results using the same ranked candidate lists.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


USER_KEYS = (
    "user_id", "user_ID", "userid", "userId", "user", "uid", "UserID"
)
ITEM_KEYS = (
    "item_id", "item_ID", "itemID", "itemid", "itemId", "item", "iid", "ItemID"
)
POSITIVE_KEYS = (
    "positive_item", "positive_item_id", "positive", "pos_item", "pos_item_id",
    "target_item", "target_item_id", "target_itemID", "target",
    "ground_truth", "ground_truth_item", "label_item", "answer", "item_id",
    "item_ID", "itemID", "item"
)
NEGATIVE_KEYS = (
    "negative_items", "negative_itemIDs", "negativeItemIDs", "negatives",
    "negative_samples", "negative_item_ids",
    "negative_ids", "neg_items", "neg_item_ids", "neg_item", "test_negatives",
    "test_negative_items", "test_negative_item_ids", "candidate_negatives"
)
CANDIDATE_KEYS = (
    "candidate_items", "candidates", "items", "item_candidates"
)
LABEL_KEYS = ("label", "is_positive", "target", "ground_truth")


# ---------------------------------------------------------------------------
# Default project configuration
# ---------------------------------------------------------------------------
# The script is expected to be in a code directory beside ``datasets``. Run:
#
#     python evaluate_mostpop.py
#
# No command-line arguments are required.  These constants are the only values
# that need changing if the project layout changes later.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = (PROJECT_ROOT / ".." / "datasets/specific").resolve()
DATASETS = ("beauty", "grocery", "toys")
TRAIN_FILE = "train.csv"
SHARED_NEGATIVE_FILE = "shared_negative_samples.jsonl"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "mostpop"
TIE_BREAK_SEEDS = (2026, 2023, 2022)
KS = (1, 3, 5)
EXPECTED_NEGATIVES = 99
POPULARITY_MODE = "interactions"
SPLIT = "test"
ITEM_GROUP_FRACTION = 0.35
COLD_USER_ID_FILE = "cold_user_ids_1000.json"


def locate_data_root() -> Path:
    """Validate the fixed ``../datasets`` layout without user input."""
    if DATA_ROOT.is_dir() and all((DATA_ROOT / dataset).is_dir() for dataset in DATASETS):
        return DATA_ROOT
    raise FileNotFoundError(
        f"Expected datasets under {DATA_ROOT}, with beauty/grocery/toys subdirectories."
    )


def locate_named_file(directory: Path, name: str) -> Path:
    """Find a configured file, also tolerating Windows-hidden CSV extensions."""
    requested = directory / name
    candidates = [requested]
    stem = requested.stem if requested.suffix else requested.name
    for suffix in (".csv", ".tsv", ".jsonl", ".json"):
        candidate = directory / f"{stem}{suffix}"
        if candidate not in candidates:
            candidates.append(candidate)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot find {name!r} under {directory}. Tried: "
        + ", ".join(path.name for path in candidates)
    )


def normalize_id(value: Any) -> str:
    """Normalize IDs without accidentally turning integer 1 into '1.0'."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0"):
        try:
            number = float(text)
            if number.is_integer():
                return str(int(number))
        except ValueError:
            pass
    return text


def first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def parse_item_list(value: Any) -> List[str]:
    """Parse a list stored as JSON, Python literal, CSV text, or whitespace."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [normalize_id(x) for x in value if normalize_id(x)]
    if isinstance(value, Mapping):
        # Some generators store {item_id: score}; only keys are candidates.
        return [normalize_id(x) for x in value.keys() if normalize_id(x)]

    text = str(value).strip()
    if not text:
        return []
    for parser in (json.loads, ast.literal_eval):
        if text[:1] in "[{(" and text[-1:] in "]})":
            try:
                parsed = parser(text)
                if isinstance(parsed, Mapping):
                    parsed = list(parsed.keys())
                if isinstance(parsed, (list, tuple, set)):
                    return [normalize_id(x) for x in parsed if normalize_id(x)]
            except (ValueError, SyntaxError, json.JSONDecodeError):
                pass

    # Accept comma, semicolon, pipe, tab, or ordinary whitespace separators.
    return [normalize_id(x) for x in re.split(r"[,;|\s]+", text) if normalize_id(x)]


def sniff_delimiter(path: Path) -> str:
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:8192]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        return "\t" if path.suffix.lower() == ".tsv" else ","


def read_table(path: Path) -> List[Dict[str, str]]:
    delimiter = sniff_delimiter(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]


def read_json_records(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        return records
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def choose_column(rows: Sequence[Mapping[str, Any]], explicit: Optional[str],
                  candidates: Sequence[str], description: str) -> str:
    if not rows:
        raise ValueError(f"Cannot find {description}: the input table is empty")
    available = set(rows[0].keys())
    if explicit:
        if explicit not in available:
            raise ValueError(
                f"Column {explicit!r} not found for {description}; available={sorted(available)}"
            )
        return explicit
    for name in candidates:
        if name in available:
            return name
    raise ValueError(
        f"Cannot detect {description}; available columns={sorted(available)}. "
        f"Please specify the corresponding --*-column argument."
    )


def load_train_interactions(
    path: Path,
    user_column: Optional[str],
    item_column: Optional[str],
    popularity_mode: str,
) -> Tuple[Counter, int, str, str]:
    """Count target-domain TRAIN interactions only."""
    if path.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError("--train must be a CSV or TSV file")
    rows = read_table(path)
    ucol = choose_column(rows, user_column, USER_KEYS, "training user ID")
    icol = choose_column(rows, item_column, ITEM_KEYS, "training item ID")

    popularity: Counter = Counter()
    if popularity_mode == "interactions":
        for row in rows:
            item = normalize_id(row.get(icol))
            if item:
                popularity[item] += 1
    else:
        item_users: Dict[str, set] = defaultdict(set)
        for row in rows:
            user = normalize_id(row.get(ucol))
            item = normalize_id(row.get(icol))
            if user and item:
                item_users[item].add(user)
        popularity.update({item: len(users) for item, users in item_users.items()})
    return popularity, len(rows), ucol, icol


def records_from_any(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return read_json_records(path)
    if suffix in {".csv", ".tsv"}:
        return read_table(path)
    return None


def load_positive_items(
    path: Path,
    user_column: Optional[str],
    item_column: Optional[str],
    split: Optional[str],
) -> Dict[str, str]:
    data = records_from_any(path)
    positives: Dict[str, str] = {}
    if isinstance(data, list):
        if not data:
            return positives
        ucol = choose_column(data, user_column, USER_KEYS, "positive-file user ID")
        icol = choose_column(data, item_column, POSITIVE_KEYS, "positive item ID")
        # If a label column exists, only label=1 rows define the positive.
        label_col = next((x for x in LABEL_KEYS if x in data[0]), None)
        for row in data:
            if split and "split" in row and str(row["split"]).strip().lower() != split.lower():
                continue
            if label_col and str(row.get(label_col, "")).strip().lower() in {
                "0", "false", "negative", "neg"
            }:
                continue
            user, item = normalize_id(row.get(ucol)), normalize_id(row.get(icol))
            if not user or not item:
                continue
            if user in positives and positives[user] != item:
                raise ValueError(f"Multiple positive items found for user {user!r}")
            positives[user] = item
        return positives
    if isinstance(data, Mapping):
        for user, value in data.items():
            item = first_present(value, POSITIVE_KEYS) if isinstance(value, Mapping) else value
            user, item = normalize_id(user), normalize_id(item)
            if user and item:
                positives[user] = item
        return positives
    raise ValueError(f"Unsupported positive-file format: {path}")


def load_negative_items(
    path: Path,
    user_column: Optional[str],
    negatives_column: Optional[str],
    split: Optional[str],
) -> Dict[str, List[str]]:
    data = records_from_any(path)
    result: Dict[str, List[str]] = {}
    if isinstance(data, Mapping):
        # Permit a wrapper such as {"test": {user: [...]}}.
        if len(data) == 1 and isinstance(next(iter(data.values())), Mapping):
            data = next(iter(data.values()))
        for user, value in data.items():
            if isinstance(value, Mapping):
                value = first_present(value, NEGATIVE_KEYS + CANDIDATE_KEYS)
            result[normalize_id(user)] = parse_item_list(value)
        return result
    if isinstance(data, list):
        if not data:
            return result
        ucol = choose_column(data, user_column, USER_KEYS, "negative-file user ID")
        ncol = choose_column(data, negatives_column, NEGATIVE_KEYS + CANDIDATE_KEYS,
                             "negative-item list")
        for row in data:
            if split and "split" in row and str(row["split"]).strip().lower() != split.lower():
                continue
            result[normalize_id(row.get(ucol))] = parse_item_list(row.get(ncol))
        return result

    # Plain text: one user followed by its negatives.  Also accepts
    # "user: neg1 neg2 ..." and optional parentheses around the user ID.
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(":", " ", 1)
            tokens = [x for x in re.split(r"[,\s]+", line) if x]
            if len(tokens) < 2:
                raise ValueError(f"Expected 'user neg1 ...' at {path}:{line_no}")
            user = normalize_id(tokens[0].strip("()"))
            result[user] = [normalize_id(x.strip("()")) for x in tokens[1:]]
    return result


def load_combined_candidates(
    path: Path,
    user_column: Optional[str],
    positive_column: Optional[str],
    negatives_column: Optional[str],
    split: Optional[str],
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    data = records_from_any(path)
    positives: Dict[str, str] = {}
    negatives: Dict[str, List[str]] = {}

    if isinstance(data, Mapping):
        iterable = []
        for user, value in data.items():
            if not isinstance(value, Mapping):
                raise ValueError("Combined candidate JSON values must be objects")
            row = dict(value)
            row.setdefault("user_id", user)
            iterable.append(row)
        data = iterable
    if not isinstance(data, list) or not data:
        raise ValueError(f"Combined candidate file must contain records: {path}")

    ucol = choose_column(data, user_column, USER_KEYS, "candidate user ID")
    pcol = choose_column(data, positive_column, POSITIVE_KEYS, "candidate positive item")
    ncol = choose_column(data, negatives_column, NEGATIVE_KEYS + CANDIDATE_KEYS,
                         "candidate negative-item list")
    for row in data:
        if split and "split" in row and str(row["split"]).strip().lower() != split.lower():
            continue
        user = normalize_id(row.get(ucol))
        positive = normalize_id(row.get(pcol))
        items = parse_item_list(row.get(ncol))
        # If the field was named candidates and contains the positive, remove it.
        items = [x for x in items if x != positive]
        if user and positive:
            positives[user] = positive
            negatives[user] = items
    return positives, negatives


@dataclass(frozen=True)
class Example:
    user: str
    positive: str
    negatives: Tuple[str, ...]


def build_examples(
    positives: Mapping[str, str],
    negatives: Mapping[str, Sequence[str]],
    expected_negatives: int,
    strict: bool,
) -> Tuple[List[Example], Dict[str, int]]:
    examples: List[Example] = []
    stats = Counter()
    all_users = sorted(set(positives) | set(negatives))
    for user in all_users:
        if user not in positives:
            stats["missing_positive"] += 1
            if strict:
                raise ValueError(f"User {user!r} has negatives but no positive")
            continue
        if user not in negatives:
            stats["missing_negatives"] += 1
            if strict:
                raise ValueError(f"User {user!r} has a positive but no negatives")
            continue
        positive = normalize_id(positives[user])
        raw_negatives = [normalize_id(x) for x in negatives[user] if normalize_id(x)]
        if positive in raw_negatives:
            stats["positive_removed_from_negatives"] += raw_negatives.count(positive)
            raw_negatives = [x for x in raw_negatives if x != positive]
        unique_negatives = list(dict.fromkeys(raw_negatives))
        stats["duplicate_negatives_removed"] += len(raw_negatives) - len(unique_negatives)
        if len(unique_negatives) != expected_negatives:
            stats["wrong_negative_count"] += 1
            if strict:
                raise ValueError(
                    f"User {user!r} has {len(unique_negatives)} unique negatives; "
                    f"expected {expected_negatives}"
                )
            continue
        examples.append(Example(user, positive, tuple(unique_negatives)))
    stats["evaluated_users"] = len(examples)
    stats["input_users"] = len(all_users)
    return examples, dict(stats)


def dcg_for_rank(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def aggregate_metrics(ranks: Sequence[int], ks: Sequence[int]) -> Dict[str, float]:
    n = len(ranks)
    if n == 0:
        raise ValueError("No users were evaluated")
    result: Dict[str, float] = {}
    for k in ks:
        result[f"HR@{k}"] = sum(rank <= k for rank in ranks) / n
        result[f"NDCG@{k}"] = sum(dcg_for_rank(rank, k) for rank in ranks) / n
    result["MRR"] = sum(1.0 / rank for rank in ranks) / n
    result["mean_rank"] = statistics.fmean(ranks)
    result["median_rank"] = float(statistics.median(ranks))
    return result


def random_baseline(candidate_count: int, ks: Sequence[int]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for k in ks:
        result[f"HR@{k}"] = min(k, candidate_count) / candidate_count
        result[f"NDCG@{k}"] = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, min(k, candidate_count) + 1)
        ) / candidate_count
    return result


# def rank_examples(
#     examples: Sequence[Example],
#     popularity: Mapping[str, int],
#     seed: int,
# ) -> Tuple[List[int], List[Dict[str, Any]]]:
#     """Rank by descending popularity with unbiased random tie-breaking."""
#     rng = random.Random(seed)
#     ranks: List[int] = []
#     rows: List[Dict[str, Any]] = []
#     for example in examples:
#         candidates = [example.positive, *example.negatives]
#         tie_break = {item: rng.random() for item in candidates}
#         ranked = sorted(
#             candidates,
#             key=lambda item: (-int(popularity.get(item, 0)), tie_break[item]),
#         )
#         rank = ranked.index(example.positive) + 1
#         ranks.append(rank)
#         rows.append({
#             "user": example.user,
#             "positive_item": example.positive,
#             "positive_popularity": int(popularity.get(example.positive, 0)),
#             "rank": rank,
#             "reciprocal_rank": 1.0 / rank,
#             "num_candidates": len(candidates),
#         })
#     return ranks, rows
def rank_examples(
    examples: Sequence[Example],
    popularity: Mapping[str, int],
    seed: int,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Rank candidates using the conservative tie policy."""
    ranks: List[int] = []
    rows: List[Dict[str, Any]] = []

    for example in examples:
        positive_score = int(popularity.get(example.positive, 0))

        # All negatives with scores equal to or greater than the
        # positive score are conservatively ranked ahead.
        rank = 1 + sum(
            int(popularity.get(negative, 0)) >= positive_score
            for negative in example.negatives
        )

        ranks.append(rank)
        rows.append({
            "user": example.user,
            "positive_item": example.positive,
            "positive_popularity": positive_score,
            "rank": rank,
            "reciprocal_rank": 1.0 / rank,
            "num_candidates": 1 + len(example.negatives),
        })

    return ranks, rows


def popularity_diagnostics(
    examples: Sequence[Example], popularity: Mapping[str, int]
) -> Dict[str, float]:
    positive_pop = []
    negative_pop = []
    positive_percentiles = []
    pos_above_all = 0
    pos_below_all = 0
    for example in examples:
        pos = int(popularity.get(example.positive, 0))
        negs = [int(popularity.get(x, 0)) for x in example.negatives]
        positive_pop.append(pos)
        negative_pop.extend(negs)
        pos_above_all += int(pos > max(negs))
        pos_below_all += int(pos < min(negs))
        # Midrank percentile among this user's 100 candidates; 1.0 is most popular.
        less = sum(x < pos for x in negs)
        equal = sum(x == pos for x in negs)
        positive_percentiles.append((less + 0.5 * equal + 0.5) / (len(negs) + 1))
    n = len(examples)
    return {
        "mean_positive_popularity": statistics.fmean(positive_pop),
        "median_positive_popularity": float(statistics.median(positive_pop)),
        "mean_negative_popularity": statistics.fmean(negative_pop),
        "median_negative_popularity": float(statistics.median(negative_pop)),
        "zero_popularity_positive_fraction": sum(x == 0 for x in positive_pop) / n,
        "zero_popularity_negative_fraction": sum(x == 0 for x in negative_pop) / len(negative_pop),
        "positive_more_popular_than_all_negatives_fraction": pos_above_all / n,
        "positive_less_popular_than_all_negatives_fraction": pos_below_all / n,
        "mean_positive_popularity_percentile": statistics.fmean(positive_percentiles),
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def write_summary_csv(
    path: Path,
    run_rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int],
    include_group: bool = False,
) -> None:
    fields = ["dataset"]
    if include_group:
        fields.append("group")
    fields += ["method", "seed", "num_users"]
    fields += [name for k in ks for name in (f"HR@{k}", f"NDCG@{k}")]
    fields += ["MRR", "mean_rank", "median_rank"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(run_rows)


def mean_and_sample_std(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def build_item_groups(
    popularity: Mapping[str, int],
    fraction: float = ITEM_GROUP_FRACTION,
) -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    """Return top/bottom popularity groups computed from target-domain TRAIN."""
    if not 0.0 < fraction < 0.5:
        raise ValueError("ITEM_GROUP_FRACTION must be between 0 and 0.5")
    ordered = sorted(popularity, key=lambda item: (-int(popularity[item]), item))
    group_size = int(len(ordered) * fraction)
    if group_size == 0:
        raise ValueError("Too few training items to construct warm/cold groups")
    warm_items = set(ordered[:group_size])
    cold_items = set(ordered[-group_size:])
    return warm_items, cold_items, {
        "definition": (
            "Items ranked by target-domain TRAIN interaction count; top 35% are "
            "warm, bottom 35% are cold, and middle 30% are excluded."
        ),
        "fraction_each": fraction,
        "num_training_items": len(ordered),
        "num_warm_items": len(warm_items),
        "num_cold_items": len(cold_items),
        "num_middle_items": len(ordered) - len(warm_items) - len(cold_items),
        "warm_min_popularity": min(int(popularity[item]) for item in warm_items),
        "cold_max_popularity": max(int(popularity[item]) for item in cold_items),
        "boundary_tie_rule": "item ID ascending",
    }


def extract_user_ids(payload: Any, dataset: str) -> Set[str]:
    """Extract user IDs from common cold-user JSON/JSONL structures."""
    ids: Set[str] = set()
    if payload is None:
        return ids
    if isinstance(payload, (str, int, float)):
        value = normalize_id(payload)
        if value:
            ids.add(value)
        return ids
    if isinstance(payload, list):
        for value in payload:
            ids.update(extract_user_ids(value, dataset))
        return ids
    if not isinstance(payload, Mapping):
        return ids

    for key in (dataset, dataset.lower(), dataset.capitalize()):
        if key in payload:
            return extract_user_ids(payload[key], dataset)

    user_value = first_present(payload, USER_KEYS)
    if user_value is not None:
        value = normalize_id(user_value)
        if value:
            ids.add(value)

    for key in ("cold_user_ids", "user_ids", "users", "data", "records", "examples"):
        if key in payload:
            ids.update(extract_user_ids(payload[key], dataset))

    structural = set(USER_KEYS) | {
        "cold_user_ids", "user_ids", "users", "data", "records", "examples",
        "prompt", "history", "target", "answer", "split", "metadata",
    }
    if not ids and payload and all(str(key) not in structural for key in payload):
        for key in payload:
            value = normalize_id(key)
            if value:
                ids.add(value)
    return ids


def load_cold_user_ids(path: Path, dataset: str) -> Set[str]:
    if path.suffix.lower() == ".jsonl":
        ids: Set[str] = set()
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    ids.update(extract_user_ids(json.loads(line), dataset))
        return ids
    with path.open("r", encoding="utf-8-sig") as handle:
        return extract_user_ids(json.load(handle), dataset)


def find_cold_user_ids(dataset: str, dataset_dir: Path) -> Tuple[Set[str], Path]:
    """Locate the fixed 1,000-user cold-user list without CLI arguments."""
    exact_candidates = [
        dataset_dir / COLD_USER_ID_FILE,
        dataset_dir / "step2_prompts" / "cluster" / "cold_user" / COLD_USER_ID_FILE,
        dataset_dir / "step2_prompts" / "cluster" / "cold_user" / "test_prompt.json",
        DATA_ROOT / COLD_USER_ID_FILE,
        PROJECT_ROOT / COLD_USER_ID_FILE,
        PROJECT_ROOT.parent / COLD_USER_ID_FILE,
    ]
    discovered = list(dataset_dir.rglob(COLD_USER_ID_FILE))
    discovered += [
        path for path in dataset_dir.rglob("test_prompt.json")
        if "cold_user" in {part.lower() for part in path.parts}
    ]
    seen: Set[Path] = set()
    for path in [*exact_candidates, *sorted(discovered)]:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        ids = load_cold_user_ids(path, dataset)
        if ids:
            return ids, path
    raise FileNotFoundError(
        f"Cannot find cold-user IDs for {dataset}. Put {COLD_USER_ID_FILE} under "
        f"{dataset_dir}, or keep the existing cold_user/test_prompt.json beneath it."
    )


def evaluate_dataset(dataset: str, dataset_dir: Path) -> Dict[str, Any]:
    """Evaluate one target domain using the fixed project files."""
    train_path = locate_named_file(dataset_dir, TRAIN_FILE)
    negative_path = locate_named_file(dataset_dir, SHARED_NEGATIVE_FILE)
    output_dir = OUTPUT_ROOT / dataset

    popularity, train_rows, train_ucol, train_icol = load_train_interactions(
        train_path,
        user_column=None,
        # shared_negative_samples.jsonl uses target_itemID/negative_itemIDs,
        # so popularity must be counted in the same public itemID namespace.
        item_column="itemID",
        popularity_mode=POPULARITY_MODE,
    )
    # Read both the target and 99 negatives from the SAME shared-candidate
    # record. This prevents accidental mixing of internal item_id values with
    # public itemID values.
    positives, negatives = load_combined_candidates(
        negative_path,
        user_column="user_id",
        positive_column="target_itemID",
        negatives_column="negative_itemIDs",
        split=SPLIT,
    )
    candidate_sources = {
        "positive_and_negatives": str(negative_path.resolve()),
        "positive_field": "target_itemID",
        "negative_field": "negative_itemIDs",
    }

    examples, validation = build_examples(
        positives,
        negatives,
        EXPECTED_NEGATIVES,
        strict=True,
    )
    diagnostics = popularity_diagnostics(examples, popularity)
    warm_items, cold_items, item_group_definition = build_item_groups(popularity)
    cold_user_ids, cold_user_source = find_cold_user_ids(dataset, dataset_dir)
    candidate_count = EXPECTED_NEGATIVES + 1
    random_metrics = random_baseline(candidate_count, KS)

    output_dir.mkdir(parents=True, exist_ok=True)
    group_run_summaries: Dict[str, List[Dict[str, Any]]] = {
        "general": [],
        "warm_item": [],
        "cold_item": [],
        "cold_user": [],
    }
    metric_names = [name for k in KS for name in (f"HR@{k}", f"NDCG@{k}")]
    metric_names += ["MRR", "mean_rank", "median_rank"]

    for seed in TIE_BREAK_SEEDS:
        ranks, user_rows = rank_examples(examples, popularity, seed)
        metrics = aggregate_metrics(ranks, KS)
        for row in user_rows:
            positive_item = str(row["positive_item"])
            if positive_item in warm_items:
                item_group = "warm_item"
            elif positive_item in cold_items:
                item_group = "cold_item"
            else:
                item_group = "middle_or_unseen"
            row.update({
                "dataset": dataset,
                "method": "MostPop",
                "split": SPLIT,
                "seed": seed,
                "item_group": item_group,
                "is_cold_user": str(row["user"]) in cold_user_ids,
            })
            for k in KS:
                row[f"HR@{k}"] = float(row["rank"] <= k)
                row[f"NDCG@{k}"] = dcg_for_rank(row["rank"], k)
        write_jsonl(output_dir / f"{SPLIT}_user_ranks_seed_{seed}.jsonl", user_rows)
        summary_row: Dict[str, Any] = {
            "dataset": dataset,
            "group": "general",
            "method": "MostPop",
            "seed": seed,
            "num_users": len(examples),
            **metrics,
        }
        group_run_summaries["general"].append(summary_row)

        group_filters = {
            "warm_item": [row for row in user_rows if row["item_group"] == "warm_item"],
            "cold_item": [row for row in user_rows if row["item_group"] == "cold_item"],
            "cold_user": [row for row in user_rows if row["is_cold_user"]],
        }
        for group, rows in group_filters.items():
            if not rows:
                raise ValueError(f"No matched test users for group {dataset}/{group}")
            group_metrics = aggregate_metrics([int(row["rank"]) for row in rows], KS)
            group_run_summaries[group].append({
                "dataset": dataset,
                "group": group,
                "method": "MostPop",
                "seed": seed,
                "num_users": len(rows),
                **group_metrics,
            })
        write_json(output_dir / f"summary_seed_{seed}.json", summary_row)

    group_aggregate = {
        group: {
            name: mean_and_sample_std([float(row[name]) for row in rows])
            for name in metric_names
        }
        for group, rows in group_run_summaries.items()
    }
    aggregate = group_aggregate["general"]
    all_group_rows = [
        row
        for group in ("general", "warm_item", "cold_item", "cold_user")
        for row in group_run_summaries[group]
    ]
    first_seed_rows = {
        group: rows[0]["num_users"] for group, rows in group_run_summaries.items()
    }
    final_summary = {
        "dataset": dataset,
        "method": "MostPop",
        "split": SPLIT,
        "definition": (
            "Target-domain training interaction count; candidates ranked in descending "
            "popularity; equal-popularity ties broken uniformly at random."
        ),
        "popularity_mode": POPULARITY_MODE,
        "train_file": str(train_path.resolve()),
        "train_user_column": train_ucol,
        "train_item_column": train_icol,
        "train_interaction_rows": train_rows,
        "num_items_with_training_popularity": len(popularity),
        "candidate_sources": candidate_sources,
        "expected_negatives_per_user": EXPECTED_NEGATIVES,
        "candidate_count_per_user": candidate_count,
        "seeds_for_tie_breaking": list(TIE_BREAK_SEEDS),
        "validation": validation,
        "popularity_diagnostics": diagnostics,
        "item_group_definition": item_group_definition,
        "cold_user_definition": {
            "definition": "Users listed in the project's fixed cold-user ID file.",
            "source": str(cold_user_source.resolve()),
            "num_ids_in_source": len(cold_user_ids),
            "num_ids_matched_to_test_candidates": first_seed_rows["cold_user"],
        },
        "group_counts": first_seed_rows,
        "random_ranking_expectation": random_metrics,
        "runs": group_run_summaries["general"],
        "aggregate": aggregate,
        "group_runs": group_run_summaries,
        "group_aggregate": group_aggregate,
    }
    write_json(output_dir / "mostpop_summary.json", final_summary)
    write_summary_csv(
        output_dir / "mostpop_runs.csv", group_run_summaries["general"], KS,
        include_group=True,
    )
    write_summary_csv(
        output_dir / "mostpop_group_runs.csv", all_group_rows, KS,
        include_group=True,
    )

    print(f"\n[{dataset}] Evaluated {len(examples)} users")
    print(f"Popularity: {POPULARITY_MODE}, computed from TRAIN only: {train_path}")
    print("Shared candidates:", candidate_sources)
    print(
        "Groups: "
        + ", ".join(f"{group}={count}" for group, count in first_seed_rows.items())
    )
    print(f"Cold-user IDs: {cold_user_source}")
    for group in ("general", "warm_item", "cold_item", "cold_user"):
        print(f"  {group}:")
        for name in [x for k in KS for x in (f"HR@{k}", f"NDCG@{k}")]:
            value = group_aggregate[group][name]
            print(f"    {name}: {value['mean']:.4f} ± {value['std']:.4f}")
    print("Random-ranking expectation:")
    for name, value in random_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Saved results to {output_dir.resolve()}")
    return final_summary


def main() -> None:
    data_root = locate_data_root()
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset root: {data_root}")
    print("MostPop uses target-domain TRAIN interaction counts only.")
    print("Negatives are read from shared_negative_samples.jsonl; no negatives are resampled.")

    all_summaries = {}
    for dataset in DATASETS:
        all_summaries[dataset] = evaluate_dataset(dataset, data_root / dataset)

    compact = {
        dataset: summary["group_aggregate"]
        for dataset, summary in all_summaries.items()
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_ROOT / "all_datasets_summary.json", compact)
    print(f"\nFinished all datasets. Combined summary: {OUTPUT_ROOT / 'all_datasets_summary.json'}")


if __name__ == "__main__":
    main()
