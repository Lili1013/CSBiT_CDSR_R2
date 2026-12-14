"""Prepare nine probabilistic and deterministic sequence variants.

Input interactions CSV columns:
    user_id,item_id,itemID,time,domain_id,rating

ID_title.txt supported line formats (mapped itemID and title):
    itemID<TAB>title
    itemID::title
    itemID,title

Example:
    python prepare_sampling_variants.py \
        --interactions interactions.csv \
        --titles ID_title.txt \
        --embeddings item_embedding_ds_8B.pt \
        --output_dir prepared_data \
        --budget 10 --seed 2026
Output:
train.csv: the training data
validation.csv: the validation data, the length is equal to the user number
test.csv: the test data, the length is equal to the user number
item_popularity_train_only.csv: each item's popularity in the training data
sample_method_evaluation.jsonl each record:
{
  "user_id": "A123456",
  "split": "validation",
  "history": [
    {
      "item_id": "B000001",
      "itemID": "125",
      "title": "Item title A",
      "time": 1451606400,
      "domain_id": "0",
      "rating": 5.0
    },
    {
      "item_id": "B000002",
      "itemID": "368",
      "title": "Item title B",
      "time": 1454284800,
      "domain_id": "1",
      "rating": 4.0
    }
  ],
  "target_item_id": "B000003",
  "target_itemID": "521",
  "target_title": "Target item title",
  "target_domain_id": "0",
  "target_time": 1456790400
}

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize


REQUIRED_COLUMNS = {"user_id", "item_id", "itemID", "time", "domain_id", "rating"}


# Step 1: read and validate user-item interactions.
def load_interactions(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        dtype={
            "user_id": str,
            "item_id": str,
            "itemID": str,
            "domain_id": str,
        },
    )
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Interactions CSV is missing columns: {sorted(missing)}")
    non_null = ["user_id", "item_id", "itemID", "time", "domain_id"]
    if df[non_null].isna().any().any():
        raise ValueError(f"These columns cannot contain null values: {non_null}")

    original_to_mapped = df.groupby("item_id")["itemID"].nunique()
    bad_original = original_to_mapped[original_to_mapped > 1].index.tolist()
    if bad_original:
        raise ValueError(
            "Some item_id values map to multiple itemID values. Examples: "
            f"{bad_original[:20]}"
        )
    mapped_to_original = df.groupby("itemID")["item_id"].nunique()
    bad_mapped = mapped_to_original[mapped_to_original > 1].index.tolist()
    if bad_mapped:
        raise ValueError(
            "Some itemID values map to multiple item_id values. Examples: "
            f"{bad_mapped[:20]}"
        )

    # Numeric timestamps and parseable datetime strings are both supported.
    numeric_ts = pd.to_numeric(df["time"], errors="coerce")
    if numeric_ts.notna().all():
        df["_time_order"] = numeric_ts
    else:
        parsed_ts = pd.to_datetime(df["time"], errors="coerce", utc=True)
        if parsed_ts.isna().any():
            bad = df.loc[parsed_ts.isna(), "time"].head(5).tolist()
            raise ValueError(f"Unparseable timestamps, examples: {bad}")
        df["_time_order"] = parsed_ts

    # mergesort is stable when two interactions have the same timestamp.
    df = df.sort_values(
        ["user_id", "_time_order"], kind="mergesort"
    ).reset_index(drop=True)
    df["sequence_position"] = df.groupby("user_id").cumcount()
    return df


# Step 2: load item_id -> title. The first separator is used so titles may
# contain further commas/tabs/:: characters.
def load_item_titles(txt_path: str | Path) -> Dict[str, str]:
    path = Path(txt_path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    title_map: Dict[str, str] = {}

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        if "\t" in line:
            item_id, title = line.split("\t", 1)
        elif "::" in line:
            item_id, title = line.split("::", 1)
        elif "," in line:
            item_id, title = next(csv.reader([line], skipinitialspace=True))[:2]
        else:
            raise ValueError(
                f"Cannot identify separator in {path.name}, line {line_no}: {raw_line!r}"
            )

        item_id, title = str(item_id).strip(), str(title).strip()
        # Allow an optional header.
        if line_no == 1 and item_id.lower() in {"item_id", "itemid", "asin"}:
            continue
        if not item_id or not title:
            raise ValueError(f"Empty item_id/title at line {line_no}")
        if item_id in title_map and title_map[item_id] != title:
            raise ValueError(f"Conflicting titles found for item_id={item_id!r}")
        title_map[item_id] = title

    if not title_map:
        raise ValueError(f"No item titles were read from {path}")
    return title_map


def attach_titles(df: pd.DataFrame, title_map: Mapping[str, str]) -> pd.DataFrame:
    result = df.copy()
    result["title"] = result["itemID"].map(title_map)
    missing = result.loc[result["title"].isna(), "itemID"].drop_duplicates()
    if len(missing):
        examples = missing.head(20).tolist()
        raise ValueError(
            f"{len(missing)} item IDs have no title in ID_title.txt. Examples: {examples}"
        )
    return result


# Step 3: chronological leave-one-out split per user.
# train: all except last two; validation target: penultimate; test target: last.
def leave_one_out_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sizes = df.groupby("user_id")["item_id"].transform("size")
    eligible = df.loc[sizes >= 3].copy()
    dropped_users = df.loc[sizes < 3, "user_id"].nunique()
    if dropped_users:
        print(f"Warning: dropped {dropped_users} users with fewer than 3 interactions")

    positions = eligible.groupby("user_id").cumcount()
    group_sizes = eligible.groupby("user_id")["item_id"].transform("size")
    train = eligible.loc[positions < group_sizes - 2].copy()
    val_targets = eligible.loc[positions == group_sizes - 2].copy()
    test_targets = eligible.loc[positions == group_sizes - 1].copy()
    return train, val_targets, test_targets


# Step 4: compute global item popularity strictly from training interactions.
def compute_training_popularity(train_df: pd.DataFrame) -> Dict[str, int]:
    return train_df["itemID"].value_counts().astype(int).to_dict()


# Step 5: load the precomputed embeddings. When the .pt file contains one
# tensor, row i must correspond to line i in ID_title.txt.
def build_or_load_embeddings(
    title_map: Mapping[str, str],
    required_item_ids: Iterable[str],
    embedding_path: str | Path,
) -> Dict[str, np.ndarray]:
    embedding_path = Path(embedding_path)
    if not embedding_path.exists():
        raise FileNotFoundError(f"Embedding file does not exist: {embedding_path}")
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to read item_embedding_ds_8B.pt") from exc

    try:
        saved = torch.load(embedding_path, map_location="cpu", weights_only=True)
    except TypeError:
        saved = torch.load(embedding_path, map_location="cpu")
    title_item_ids = list(title_map.keys())  # preserves ID_title.txt line order

    if isinstance(saved, torch.Tensor):
        vectors = saved.detach().float().cpu().numpy()
        if vectors.ndim != 2:
            raise ValueError(
                f"Expected a 2-D embedding tensor, but got shape {vectors.shape}"
            )
        if len(vectors) != len(title_item_ids):
            raise ValueError(
                "Embedding/title count mismatch: "
                f"{len(vectors)} embedding rows versus "
                f"{len(title_item_ids)} lines in ID_title.txt. "
                "The tensor rows must follow exactly the same line order as ID_title.txt."
            )
        embedding_map = dict(zip(title_item_ids, vectors))
    elif isinstance(saved, np.ndarray):
        vectors = np.asarray(saved, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(title_item_ids):
            raise ValueError(
                f"Invalid embedding array shape {vectors.shape}; expected "
                f"({len(title_item_ids)}, embedding_dim)"
            )
        embedding_map = dict(zip(title_item_ids, vectors))
    elif isinstance(saved, Mapping):
        # Also support files saved directly as {item_id: embedding}.
        embedding_map = {}
        for item_id, vector in saved.items():
            if isinstance(vector, torch.Tensor):
                vector = vector.detach().float().cpu().numpy()
            vector = np.asarray(vector, dtype=np.float32).reshape(-1)
            embedding_map[str(item_id)] = vector
    else:
        raise TypeError(
            "Unsupported embedding object. Expected torch.Tensor, numpy.ndarray, "
            "or a mapping from item_id to embedding."
        )

    required_ids = set(map(str, required_item_ids))
    missing_ids = sorted(required_ids - set(embedding_map))
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} interaction items have no embedding. "
            f"Examples: {missing_ids[:20]}"
        )

    # DBSCAN uses cosine distance. Normalize here once rather than repeatedly
    # for every user sequence. Zero vectors are rejected because cosine
    # similarity is undefined for them.
    selected_map: Dict[str, np.ndarray] = {}
    dimensions = set()
    zero_vector_ids = []
    for item_id in required_ids:
        vector = np.asarray(embedding_map[item_id], dtype=np.float32).reshape(-1)
        dimensions.add(vector.shape[0])
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            zero_vector_ids.append(item_id)
        else:
            selected_map[item_id] = vector / norm

    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent embedding dimensions found: {sorted(dimensions)}")
    if zero_vector_ids:
        raise ValueError(
            f"Found {len(zero_vector_ids)} zero embeddings. "
            f"Examples: {sorted(zero_vector_ids)[:20]}"
        )
    return selected_map


def build_budget_groups(labels: np.ndarray) -> Tuple[List[List[int]], List[str]]:
    """Build dense-cluster groups plus one optional noise budget pool.

    Noise items remain semantically unclustered. They are placed together only
    for first-level budget allocation; this does not assert that they form a
    coherent semantic cluster. Item selection is subsequently performed inside
    the noise candidate pool using the same rule as for dense clusters.
    """
    labels = np.asarray(labels, dtype=int)
    groups: List[List[int]] = []
    group_types: List[str] = []

    for label in sorted(set(labels.tolist()) - {-1}):
        groups.append(np.flatnonzero(labels == label).tolist())
        group_types.append("cluster")

    noise_indices = np.flatnonzero(labels == -1).tolist()
    if noise_indices:
        groups.append(noise_indices)
        group_types.append("noise_pool")

    if not groups:
        raise RuntimeError("DBSCAN produced neither clusters nor noise items")
    return groups, group_types


# Step 6: proportional allocation with the largest-remainder correction.
def allocate_cluster_budget(
    clusters: Sequence[Sequence[int]],
    budget: int,
    item_ids: Sequence[str],
    popularity: Mapping[str, int],
) -> np.ndarray:
    sizes = np.asarray([len(c) for c in clusters], dtype=int)
    effective_budget = min(budget, int(sizes.sum()))
    quotas = effective_budget * sizes / sizes.sum()
    allocated = np.floor(quotas).astype(int)
    remaining = effective_budget - int(allocated.sum())

    # Larger fractional remainder first; ties use larger cluster popularity;
    # final cluster index makes the result deterministic.
    total_pop = np.asarray(
        [sum(popularity.get(item_ids[i], 0) for i in cluster) for cluster in clusters]
    )
    order = sorted(
        range(len(clusters)),
        key=lambda c: (-(quotas[c] - allocated[c]), -total_pop[c], c),
    )
    for c in order[:remaining]:
        allocated[c] += 1

    assert int(allocated.sum()) == effective_budget
    assert np.all(allocated <= sizes)
    return allocated


def weighted_sample_without_replacement(
    indices: Sequence[int],
    sample_size: int,
    item_ids: Sequence[str],
    popularity: Mapping[str, int],
    rng: np.random.Generator,
) -> List[int]:
    candidates = list(indices)
    selected: List[int] = []
    for _ in range(min(sample_size, len(candidates))):
        weights = np.asarray(
            [popularity.get(item_ids[i], 0) for i in candidates], dtype=float
        )
        probabilities = weights / weights.sum() if weights.sum() > 0 else None
        chosen_pos = int(rng.choice(len(candidates), p=probabilities))
        selected.append(candidates.pop(chosen_pos))
    return selected


# Step 7: history construction strategies.
def sample_original(history: pd.DataFrame, **_: object) -> pd.DataFrame:
    return history.copy()


def sample_recency(history: pd.DataFrame, budget: int, **_: object) -> pd.DataFrame:
    return history.iloc[-min(budget, len(history)) :].copy()


def sample_random(
    history: pd.DataFrame, budget: int, rng: np.random.Generator, **_: object
) -> pd.DataFrame:
    k = min(budget, len(history))
    indices = np.sort(rng.choice(len(history), size=k, replace=False))
    return history.iloc[indices].copy()


def sample_popularity(
    history: pd.DataFrame,
    budget: int,
    popularity: Mapping[str, int],
    rng: np.random.Generator,
    **_: object,
) -> pd.DataFrame:
    """Globally popularity-weighted sampling without replacement.

    Popularity is calculated from training interactions only. More popular
    items have a higher probability of being retained, but the method does not
    deterministically take the top-B items. Selected interactions are restored
    to their original chronological order before being returned.
    """
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    selected_positions = weighted_sample_without_replacement(
        indices=range(len(history)),
        sample_size=budget,
        item_ids=item_ids,
        popularity=popularity,
        rng=rng,
    )
    selected_positions.sort()
    assert len(selected_positions) == budget
    return history.iloc[selected_positions].copy()


def sample_popularity_top(
    history: pd.DataFrame,
    budget: int,
    popularity: Mapping[str, int],
    **_: object,
) -> pd.DataFrame:
    """Select the globally most popular Top-B history interactions.

    Ties in popularity are resolved by the original chronological position.
    The selected interactions are finally restored to chronological order.
    """
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    ranked_positions = sorted(
        range(len(history)),
        key=lambda position: (-popularity.get(item_ids[position], 0), position),
    )
    selected_positions = sorted(ranked_positions[:budget])
    assert len(selected_positions) == budget
    return history.iloc[selected_positions].copy()


def sample_cluster(
    history: pd.DataFrame,
    budget: int,
    embeddings: Mapping[str, np.ndarray],
    popularity: Mapping[str, int],
    rng: np.random.Generator,
    eps: float,
    min_samples: int,
    **_: object,
) -> pd.DataFrame:
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    matrix = normalize(np.vstack([embeddings[i] for i in item_ids]), norm="l2")
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)
    budget_groups, _ = build_budget_groups(labels)

    allocations = allocate_cluster_budget(
        budget_groups, budget, item_ids, popularity
    )
    selected_positions: List[int] = []
    for group, k_group in zip(budget_groups, allocations):
        selected_positions.extend(
            weighted_sample_without_replacement(
                group, int(k_group), item_ids, popularity, rng
            )
        )

    # Restore the original chronological order.
    selected_positions.sort()
    assert len(selected_positions) == min(budget, len(history))
    return history.iloc[selected_positions].copy()


def sample_cluster_top(
    history: pd.DataFrame,
    budget: int,
    embeddings: Mapping[str, np.ndarray],
    popularity: Mapping[str, int],
    eps: float,
    min_samples: int,
    **_: object,
) -> pd.DataFrame:
    """Retain Top-k popular items per dense cluster and the noise budget pool.

    Budgets use the same largest-remainder allocation as the probabilistic
    cluster method. Unlike sample_cluster(), selection inside every dense
    cluster and the noise pool is deterministic rather than weighted random.
    """
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    matrix = normalize(np.vstack([embeddings[i] for i in item_ids]), norm="l2")
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)
    budget_groups, _ = build_budget_groups(labels)

    allocations = allocate_cluster_budget(
        budget_groups, budget, item_ids, popularity
    )
    selected_positions: List[int] = []
    for group, k_group in zip(budget_groups, allocations):
        ranked_group = sorted(
            group,
            key=lambda position: (-popularity.get(item_ids[position], 0), position),
        )
        selected_positions.extend(ranked_group[: int(k_group)])

    selected_positions.sort()
    assert len(selected_positions) == min(budget, len(history))
    return history.iloc[selected_positions].copy()


def sample_cluster_random(
    history: pd.DataFrame,
    budget: int,
    embeddings: Mapping[str, np.ndarray],
    popularity: Mapping[str, int],
    rng: np.random.Generator,
    eps: float,
    min_samples: int,
    **_: object,
) -> pd.DataFrame:
    """Uniformly sample items within each DBSCAN budget group.

    DBSCAN clustering, noise handling, and proportional budget allocation are
    identical to ``sample_cluster``. The only change is that every interaction
    within a dense cluster or the noise pool has the same selection
    probability. Selected interactions are returned in chronological order.
    """
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    matrix = normalize(np.vstack([embeddings[i] for i in item_ids]), norm="l2")
    labels = DBSCAN(
        eps=eps, min_samples=min_samples, metric="cosine"
    ).fit_predict(matrix)
    budget_groups, _ = build_budget_groups(labels)
    allocations = allocate_cluster_budget(
        budget_groups, budget, item_ids, popularity
    )

    selected_positions: List[int] = []
    for group, k_group in zip(budget_groups, allocations):
        k_group = int(k_group)
        if k_group:
            selected_positions.extend(
                rng.choice(group, size=k_group, replace=False).tolist()
            )

    selected_positions.sort()
    assert len(selected_positions) == min(budget, len(history))
    return history.iloc[selected_positions].copy()


def sample_cluster_recency(
    history: pd.DataFrame,
    budget: int,
    embeddings: Mapping[str, np.ndarray],
    popularity: Mapping[str, int],
    eps: float,
    min_samples: int,
    **_: object,
) -> pd.DataFrame:
    """Retain the most recent items within each DBSCAN budget group.

    DBSCAN clustering, noise handling, and proportional budget allocation are
    identical to ``sample_cluster``. Within every dense cluster and the noise
    pool, larger row positions are more recent because histories have already
    been sorted chronologically. The final sequence is restored to global
    chronological order.
    """
    if len(history) <= budget:
        return history.copy()

    item_ids = history["itemID"].astype(str).tolist()
    matrix = normalize(np.vstack([embeddings[i] for i in item_ids]), norm="l2")
    labels = DBSCAN(
        eps=eps, min_samples=min_samples, metric="cosine"
    ).fit_predict(matrix)
    budget_groups, _ = build_budget_groups(labels)
    allocations = allocate_cluster_budget(
        budget_groups, budget, item_ids, popularity
    )

    selected_positions: List[int] = []
    for group, k_group in zip(budget_groups, allocations):
        most_recent_first = sorted(group, reverse=True)
        selected_positions.extend(most_recent_first[: int(k_group)])

    selected_positions.sort()
    assert len(selected_positions) == min(budget, len(history))
    return history.iloc[selected_positions].copy()

SAMPLERS = {
    "original": sample_original,
    "cluster": sample_cluster,
    "cluster_top": sample_cluster_top,
    "cluster_random": sample_cluster_random,
    "cluster_recency": sample_cluster_recency,
    "recency": sample_recency,
    "random": sample_random,
    "popularity": sample_popularity,
    "popularity_top": sample_popularity_top,
}

# Only generate the newly added variants. Add other SAMPLERS keys here when
# their evaluation files need to be regenerated.
METHODS_TO_RUN = (
    "cluster_random",
    "cluster_recency",
)

def history_to_records(history: pd.DataFrame) -> List[dict]:
    columns = ["item_id", "itemID", "title", "time", "domain_id", "rating"]
    return history[columns].to_dict(orient="records")


def make_local_seed(global_seed: int, user_id: str, split: str, method: str) -> int:
    key = f"{global_seed}|{user_id}|{split}|{method}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


# Step 8: create validation/test examples without target leakage.
def build_evaluation_examples(
    full_df: pd.DataFrame,
    val_targets: pd.DataFrame,
    test_targets: pd.DataFrame,
    method: str,
    seed: int,
    sampler_kwargs: dict,
) -> Iterable[dict]:
    sampler = SAMPLERS[method]
    print(sampler)
    grouped = {u: g.reset_index(drop=True) for u, g in full_df.groupby("user_id")}

    for split, targets in (("validation", val_targets), ("test", test_targets)):
        for row in targets.itertuples(index=False):
            sequence = grouped[row.user_id]
            target_pos = int(row.sequence_position)
            if target_pos < 0 or target_pos >= len(sequence):
                raise RuntimeError(
                    f"Invalid target position {target_pos} for user {row.user_id}"
                )
            history = sequence.iloc[:target_pos].copy()

            # Deterministic per user/split/method, independent of iteration order.
            local_seed = make_local_seed(seed, row.user_id, split, method)
            rng = np.random.default_rng(local_seed)
            sampled = sampler(history=history, rng=rng, **sampler_kwargs)
            yield {
                "user_id": row.user_id,
                "split": split,
                "method": method,
                "history_length_before": len(history),
                "history_length_after": len(sampled),
                "history": history_to_records(sampled),
                "target_item_id": row.item_id,
                "target_itemID": row.itemID,
                "target_title": row.title,
                "target_domain_id": row.domain_id,
                "target_time": row.time,
            }


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interactions",
        type=str,
        # default=(
        #     "/data/lwang9/CDR_data_process/"
        #     "data_process_LLM_CDR/datasets/"
        #     "general/inter_data.csv"
        # ),
        default=(
            "/data/lwang9/CDR_data_process/"
            "data_process_LLM_CDR/datasets/"
            "specific/toys/inter_data.csv"
        ),
    )

    parser.add_argument(
        "--titles",
        type=str,
        # default=(
        #     "/data/lwang9/CDR_data_process/"
        #     "data_process_LLM_CDR/datasets/"
        #     "general/ID_title.txt"
        # ),
        default=(
            "/data/lwang9/CDR_data_process/"
            "data_process_LLM_CDR/datasets/"
            "specific/toys/ID_title.txt"
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        # default="../datasets/general",
        default="../datasets/specific/toys",
    )

    parser.add_argument(
        "--budget",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=0.4,
    )

    parser.add_argument(
        "--min_samples",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--embeddings",
        type=str,
        # default=(
        #     "/data/lwang9/CDR_data_process/"
        #     "data_process_LLM_CDR/datasets/"
        #     "general/item_embedding_ds_8B.pt"
        # ),
        default=(
            "/data/lwang9/CDR_data_process/"
            "data_process_LLM_CDR/datasets/"
            "specific/toys/item_embedding_ds_8B.pt"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.budget <= 0:
        raise ValueError("--budget must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep title_map separately: its insertion order is the line order in
    # ID_title.txt and therefore defines the row alignment of the saved tensor.
    title_map = load_item_titles(args.titles)
    df = attach_titles(load_interactions(args.interactions), title_map)
    train, val_targets, test_targets = leave_one_out_split(df)
    popularity = compute_training_popularity(train)

    embeddings = build_or_load_embeddings(
        title_map=title_map,
        required_item_ids=df["itemID"].unique(),
        embedding_path=args.embeddings,
    )

    # Save the split for auditability. Popularity must be computed from train.csv only.
    public_columns = [
        "user_id",
        "item_id",
        "itemID",
        "time",
        "domain_id",
        "rating",
        "title",
        "sequence_position",
    ]
    train[public_columns].to_csv(output_dir / "train.csv", index=False)
    val_targets[public_columns].to_csv(output_dir / "validation_targets.csv", index=False)
    test_targets[public_columns].to_csv(output_dir / "test_targets.csv", index=False)
    pd.DataFrame(
        sorted(popularity.items()), columns=["itemID", "training_interaction_count"]
    ).to_csv(output_dir / "item_popularity_train_only.csv", index=False)

    sampler_kwargs = {
        "budget": args.budget,
        "embeddings": embeddings,
        "popularity": popularity,
        "eps": args.eps,
        "min_samples": args.min_samples,
    }
    unknown_methods = set(METHODS_TO_RUN) - set(SAMPLERS)
    if unknown_methods:
        raise ValueError(
            f"Unknown methods in METHODS_TO_RUN: {sorted(unknown_methods)}"
        )

    for method in SAMPLERS:
        examples = build_evaluation_examples(
            full_df=df,
            val_targets=val_targets,
            test_targets=test_targets,
            method=method,
            seed=args.seed,
            sampler_kwargs=sampler_kwargs,
        )
        write_jsonl(examples, output_dir / f"{method}_evaluation.jsonl")

    print(f"Finished. Files written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
