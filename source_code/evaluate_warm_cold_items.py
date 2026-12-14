"""Evaluate Step-2 ranking results in warm- and cold-item scenarios.

The script does not run model inference again. It:
  1. calculates item popularity from training interactions only;
  2. defines the top 35% of items as warm and the bottom 35% as cold;
  3. assigns each test user according to the user's positive target item;
  4. aggregates HR, NDCG, MRR, and rank statistics for each group.

Edit the configuration constants below and run this file directly.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Iterable


# ---------------------------------------------------------------------------
# Configuration: modify these values directly.
# ---------------------------------------------------------------------------
DATA_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/datasets")
SAVE_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/save_paras")

TASK = "specific"
DATASET = "beauty"
METHOD = "cluster"
EMBEDDING_CONTROL = "correct"
FUSION_METHOD = "norm"
SEED = 2026

WARM_RATIO = 0.35
COLD_RATIO = 0.35
RANKING_KS = [1, 3, 5, 10]

# The current train.csv stores one training interaction per row. Therefore,
# item popularity is the occurrence count of itemID across all rows.
ITEM_ID_COLUMN = "itemID"
HISTORY_ITEM_COLUMN = "history_item_ID"
COUNT_HISTORY_INTERACTIONS = False

DATA_DIR = DATA_ROOT / TASK / DATASET
TRAIN_PATH = DATA_DIR / "train.csv"

# ID_title.txt is used only to establish the item universe. Interaction counts
# still come exclusively from train.csv. Set this to None to use only items
# observed in the training interactions.
ITEM_CATALOG_PATH: Path | None = DATA_DIR / "ID_title.txt"

EXPERIMENT = f"{EMBEDDING_CONTROL}_{FUSION_METHOD}"
RESULT_DIR = (
    SAVE_ROOT
    / TASK
    / DATASET
    / METHOD
    / EXPERIMENT
    / f"seed_{SEED}"
    / "best_model"
    / "test_results"
)
USER_RANKS_PATH = RESULT_DIR / "test_user_ranks.jsonl"

SUMMARY_OUTPUT_PATH = RESULT_DIR / "warm_cold_metrics.json"
USER_OUTPUT_PATH = RESULT_DIR / "test_user_ranks_with_warm_cold_group.jsonl"
ITEM_GROUP_OUTPUT_PATH = RESULT_DIR / "warm_cold_item_groups.json"


def normalize_item_id(value: object) -> str | None:
    """Convert numeric and string item IDs to a consistent string form."""
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'")
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        numeric = float(text)
        if numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text


def parse_history_item_ids(value: object) -> list[str]:
    """Parse a serialized history_item_ID field into normalized item IDs."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, (list, tuple, set)):
        values: Iterable[object] = parsed
    elif parsed is not None:
        values = [parsed]
    else:
        # Fallback for simple comma- or pipe-separated histories.
        cleaned = text.strip("[]")
        values = cleaned.replace("|", ",").split(",")

    normalized = []
    for value_item in values:
        item_id = normalize_item_id(value_item)
        if item_id is not None:
            normalized.append(item_id)
    return normalized


def load_training_popularity(path: Path) -> tuple[Counter[str], int]:
    """Count item interactions using the training split only.

    With the current interaction-level train.csv, every row contributes one
    occurrence of ITEM_ID_COLUMN. The optional history-list branch is retained
    only for compatibility with an alternative one-row-per-user format.
    """
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    counts: Counter[str] = Counter()
    num_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        if ITEM_ID_COLUMN not in fieldnames:
            raise ValueError(
                f"{path} does not contain {ITEM_ID_COLUMN!r}; "
                f"available columns={sorted(fieldnames)}"
            )
        if COUNT_HISTORY_INTERACTIONS and HISTORY_ITEM_COLUMN not in fieldnames:
            raise ValueError(
                f"{path} does not contain {HISTORY_ITEM_COLUMN!r}; "
                f"available columns={sorted(fieldnames)}"
            )

        for row in reader:
            num_rows += 1
            if COUNT_HISTORY_INTERACTIONS:
                counts.update(parse_history_item_ids(row.get(HISTORY_ITEM_COLUMN)))
            target = normalize_item_id(row.get(ITEM_ID_COLUMN))
            if target is not None:
                counts[target] += 1

    if not counts:
        raise ValueError(f"No valid training interactions were found in {path}")
    return counts, num_rows


def load_item_catalog(path: Path | None) -> set[str]:
    """Load item IDs from the first tab-separated field of ID_title.txt."""
    if path is None:
        return set()
    if not path.exists():
        print(f"Warning: catalog file not found; using training items only: {path}")
        return set()

    item_ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item_id = normalize_item_id(line.split("\t", 1)[0])
            if item_id is not None:
                item_ids.add(item_id)
    return item_ids


def make_item_groups(
    popularity: Counter[str], item_universe: set[str]
) -> tuple[set[str], set[str], set[str], list[dict]]:
    """Create exact-size warm/middle/cold groups with deterministic ties."""
    if not 0.0 < WARM_RATIO < 1.0:
        raise ValueError(f"WARM_RATIO must be in (0, 1), got {WARM_RATIO}")
    if not 0.0 < COLD_RATIO < 1.0:
        raise ValueError(f"COLD_RATIO must be in (0, 1), got {COLD_RATIO}")
    if WARM_RATIO + COLD_RATIO > 1.0:
        raise ValueError("WARM_RATIO + COLD_RATIO cannot exceed 1")

    universe = set(item_universe) | set(popularity)
    if not universe:
        raise ValueError("The item universe is empty")

    # Popularity descending; item ID provides deterministic boundary handling
    # when several items have the same interaction count.
    ordered = sorted(universe, key=lambda item: (-popularity[item], item))
    num_items = len(ordered)
    num_warm = int(math.floor(num_items * WARM_RATIO))
    num_cold = int(math.floor(num_items * COLD_RATIO))
    if num_warm == 0 or num_cold == 0:
        raise ValueError(
            f"Too few items ({num_items}) for the requested warm/cold ratios"
        )

    warm_items = set(ordered[:num_warm])
    cold_items = set(ordered[num_items - num_cold :])
    middle_items = universe - warm_items - cold_items
    if warm_items & cold_items:
        raise AssertionError("Warm and cold item groups overlap")

    item_rows = [
        {
            "item_id": item,
            "training_interactions": int(popularity[item]),
            "group": (
                "warm"
                if item in warm_items
                else "cold"
                if item in cold_items
                else "middle"
            ),
        }
        for item in ordered
    ]
    return warm_items, cold_items, middle_items, item_rows


def load_user_results(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Per-user ranking file not found: {path}")

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {error}"
                ) from error
            if "positive_candidate_id" not in row or "rank" not in row:
                raise ValueError(
                    f"Missing positive_candidate_id or rank at "
                    f"{path}:{line_number}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"No per-user ranking rows were found in {path}")
    return rows


def aggregate_ranking_metrics(rows: list[dict]) -> dict:
    """Calculate ranking metrics directly from each positive item's rank."""
    if not rows:
        return {
            "num_users": 0,
            "mrr": None,
            "mean_positive_rank": None,
            "median_positive_rank": None,
            **{f"hr_at_{k}": None for k in RANKING_KS},
            **{f"ndcg_at_{k}": None for k in RANKING_KS},
        }

    ranks = [int(row["rank"]) for row in rows]
    if any(rank < 1 for rank in ranks):
        raise ValueError("Every rank must be a positive integer")

    result = {
        "num_users": len(ranks),
        "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
        "mean_positive_rank": sum(ranks) / len(ranks),
        "median_positive_rank": float(median(ranks)),
    }
    for k in sorted(set(RANKING_KS)):
        result[f"hr_at_{k}"] = sum(rank <= k for rank in ranks) / len(ranks)
        result[f"ndcg_at_{k}"] = sum(
            1.0 / math.log2(rank + 1) if rank <= k else 0.0
            for rank in ranks
        ) / len(ranks)
    return result


def main() -> None:
    popularity, num_train_rows = load_training_popularity(TRAIN_PATH)
    catalog_items = load_item_catalog(ITEM_CATALOG_PATH)
    warm_items, cold_items, middle_items, item_rows = make_item_groups(
        popularity, catalog_items
    )

    user_results = load_user_results(USER_RANKS_PATH)
    grouped_results: dict[str, list[dict]] = {
        "warm": [],
        "cold": [],
        "middle": [],
        "unknown": [],
    }
    annotated_rows = []

    for row in user_results:
        target = normalize_item_id(row["positive_candidate_id"])
        if target in warm_items:
            group = "warm"
        elif target in cold_items:
            group = "cold"
        elif target in middle_items:
            group = "middle"
        else:
            group = "unknown"

        annotated = dict(row)
        annotated["positive_item_group"] = group
        annotated["positive_item_training_interactions"] = (
            int(popularity[target]) if target is not None else 0
        )
        annotated_rows.append(annotated)
        grouped_results[group].append(annotated)

    summary = {
        "configuration": {
            "task": TASK,
            "dataset": DATASET,
            "sampling_method": METHOD,
            "embedding_control": EMBEDDING_CONTROL,
            "fusion_method": FUSION_METHOD,
            "seed": SEED,
            "warm_ratio": WARM_RATIO,
            "cold_ratio": COLD_RATIO,
            "ranking_ks": sorted(set(RANKING_KS)),
            "popularity_source": str(TRAIN_PATH),
            "item_catalog_path": (
                str(ITEM_CATALOG_PATH) if ITEM_CATALOG_PATH is not None else None
            ),
            "user_ranks_path": str(USER_RANKS_PATH),
            "count_history_interactions": COUNT_HISTORY_INTERACTIONS,
        },
        "training_statistics": {
            "num_train_rows": num_train_rows,
            "num_training_interactions": int(sum(popularity.values())),
            "num_items_with_training_interactions": len(popularity),
            "num_catalog_items": len(catalog_items),
            "num_items_in_grouping_universe": len(item_rows),
        },
        "item_groups": {
            "num_warm_items": len(warm_items),
            "num_middle_items": len(middle_items),
            "num_cold_items": len(cold_items),
            "warm_min_training_interactions": min(
                popularity[item] for item in warm_items
            ),
            "cold_max_training_interactions": max(
                popularity[item] for item in cold_items
            ),
            "tie_rule": (
                "interaction count descending, then normalized item ID "
                "ascending; exact floor(ratio * number_of_items) groups"
            ),
        },
        "test_assignment": {
            "num_test_users": len(user_results),
            "num_warm_users": len(grouped_results["warm"]),
            "num_middle_users": len(grouped_results["middle"]),
            "num_cold_users": len(grouped_results["cold"]),
            "num_unknown_users": len(grouped_results["unknown"]),
        },
        "warm": aggregate_ranking_metrics(grouped_results["warm"]),
        "cold": aggregate_ranking_metrics(grouped_results["cold"]),
        # Retained for diagnostics; the paper's warm/cold comparison normally
        # reports only the two groups above.
        "middle": aggregate_ranking_metrics(grouped_results["middle"]),
        "unknown": aggregate_ranking_metrics(grouped_results["unknown"]),
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUTPUT_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ITEM_GROUP_OUTPUT_PATH.write_text(
        json.dumps(
            {
                "popularity_source": str(TRAIN_PATH),
                "warm_ratio": WARM_RATIO,
                "cold_ratio": COLD_RATIO,
                "items": item_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with USER_OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in annotated_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved summary to: {SUMMARY_OUTPUT_PATH}")
    print(f"Saved item groups to: {ITEM_GROUP_OUTPUT_PATH}")
    print(f"Saved annotated user results to: {USER_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
