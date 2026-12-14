"""Select DBSCAN parameters for per-user semantic interaction clustering.

The script performs an internal-quality grid search only. It uses each user's
training history (all interactions except the latest validation/test items),
so parameter selection does not inspect held-out interactions.

Example:
    python select_dbscan_params.py \
        --interactions interactions.csv \
        --titles ID_title.txt \
        --embeddings item_embedding_ds_8B.pt \
        --output_dir dbscan_search \
        --eps_values 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 \
        --min_samples_values 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


def load_interactions(path: str | Path) -> pd.DataFrame:
    # item_id is the original item identifier; itemID is its mapped identifier.
    # ID_title.txt and the rows of item_embedding_ds_8B.pt both use itemID.
    df = pd.read_csv(
        path
    )
    required = {"user_id", "item_id", "itemID", "time"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Interactions file is missing columns: {sorted(missing)}")
    if df[list(required)].isna().any().any():
        raise ValueError(
            "user_id, item_id, itemID and timestamp cannot contain null values"
        )

    # Verify that the original-to-mapped ID relationship is one-to-one in the
    # interaction data. This catches corrupted or inconsistent ID mappings.
    item_id_to_mapped_count = df.groupby("item_id")["itemID"].nunique()
    inconsistent_original_ids = item_id_to_mapped_count[
        item_id_to_mapped_count > 1
    ].index.tolist()
    if inconsistent_original_ids:
        raise ValueError(
            "Some item_id values map to multiple itemID values. Examples: "
            f"{inconsistent_original_ids[:20]}"
        )

    mapped_to_item_id_count = df.groupby("itemID")["item_id"].nunique()
    inconsistent_mapped_ids = mapped_to_item_id_count[
        mapped_to_item_id_count > 1
    ].index.tolist()
    if inconsistent_mapped_ids:
        raise ValueError(
            "Some itemID values map to multiple original item_id values. Examples: "
            f"{inconsistent_mapped_ids[:20]}"
        )

    numeric_time = pd.to_numeric(df["time"], errors="coerce")
    if numeric_time.notna().all():
        df["_time_order"] = numeric_time
    else:
        datetime_time = pd.to_datetime(df["time"], errors="coerce", utc=True)
        if datetime_time.isna().any():
            examples = df.loc[datetime_time.isna(), "time"].head(5).tolist()
            raise ValueError(f"Unparseable time, examples: {examples}")
        df["_time_order"] = datetime_time

    return df.sort_values(
        ["user_id", "_time_order"], kind="mergesort"
    ).reset_index(drop=True)


def load_title_item_ids(path: str | Path) -> list[str]:
    """Read item IDs in exactly the line order used to create the .pt file."""
    item_ids: list[str] = []
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(
                    f"Expected tab-separated item_id and title at line {line_number}"
                )
            item_id = line.split("\t", 1)[0].strip()
            if line_number == 1 and item_id.lower() in {"item_id", "itemid", "asin"}:
                continue
            if not item_id:
                raise ValueError(f"Empty item_id at line {line_number}")
            item_ids.append(item_id)

    if len(item_ids) != len(set(item_ids)):
        duplicates = pd.Series(item_ids)[pd.Series(item_ids).duplicated()].unique()
        raise ValueError(f"Duplicate item IDs in ID_title.txt: {duplicates[:10].tolist()}")
    if not item_ids:
        raise ValueError("No item IDs were read from ID_title.txt")
    return item_ids


def load_embedding_map(
    embedding_path: str | Path,
    title_item_ids: Sequence[str],
    required_item_ids: Iterable[str],
) -> Dict[str, np.ndarray]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to load the .pt embedding file") from exc

    try:
        saved = torch.load(embedding_path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        saved = torch.load(embedding_path, map_location="cpu")

    if isinstance(saved, torch.Tensor):
        matrix = saved.detach().float().cpu().numpy()
        if matrix.ndim != 2:
            raise ValueError(f"Expected a 2-D embedding tensor; got {matrix.shape}")
        if len(matrix) != len(title_item_ids):
            raise ValueError(
                f"Embedding/title mismatch: {len(matrix)} tensor rows versus "
                f"{len(title_item_ids)} item IDs"
            )
        embedding_map = dict(zip(title_item_ids, matrix))
    elif isinstance(saved, Mapping):
        embedding_map = {}
        for item_id, vector in saved.items():
            if isinstance(vector, torch.Tensor):
                vector = vector.detach().float().cpu().numpy()
            embedding_map[str(item_id)] = np.asarray(vector, dtype=np.float32).reshape(-1)
    else:
        raise TypeError("The .pt file must contain a Tensor or {item_id: embedding} mapping")

    required = set(map(str, required_item_ids))
    missing = sorted(required - set(embedding_map))
    if missing:
        raise ValueError(
            f"{len(missing)} interaction items have no embedding. Examples: {missing[:20]}"
        )

    result: Dict[str, np.ndarray] = {}
    dimensions = set()
    zero_ids = []
    for item_id in required:
        vector = np.asarray(embedding_map[item_id], dtype=np.float32).reshape(-1)
        dimensions.add(len(vector))
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all():
            raise ValueError(f"Non-finite embedding found for item_id={item_id}")
        if norm == 0.0:
            zero_ids.append(item_id)
        else:
            result[item_id] = vector / norm

    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent embedding dimensions: {sorted(dimensions)}")
    if zero_ids:
        raise ValueError(f"Zero embeddings found, examples: {sorted(zero_ids)[:20]}")
    return result


def build_training_histories(
    df: pd.DataFrame,
    min_sequence_length: int,
    max_users: int | None,
    seed: int,
) -> Dict[str, list[str]]:
    """Drop each user's latest two items, then retain sufficiently long histories."""
    position = df.groupby("user_id").cumcount()
    size = df.groupby("user_id")["item_id"].transform("size")
    train = df.loc[position < size - 2].copy()

    histories = {
        # Use itemID here because it is the key used by ID_title.txt and the
        # precomputed embedding tensor. Original item_id is not used by DBSCAN.
        user_id: group["itemID"].astype(str).tolist()
        for user_id, group in train.groupby("user_id", sort=False)
        if len(group) >= min_sequence_length
    }
    if not histories:
        raise ValueError(
            "No eligible histories remain. Reduce --min_sequence_length or "
            "check the interaction data."
        )

    if max_users is not None and len(histories) > max_users:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(sorted(histories), size=max_users, replace=False)
        histories = {user_id: histories[user_id] for user_id in sorted(chosen)}
    return histories


def evaluate_one_user(matrix: np.ndarray, labels: np.ndarray) -> dict:
    n_items = len(labels)
    valid_mask = labels != -1
    valid_labels = labels[valid_mask]
    cluster_ids = np.unique(valid_labels)
    num_clusters = len(cluster_ids)
    noise_count = int((~valid_mask).sum())
    clustered_count = n_items - noise_count

    cluster_sizes = [int((valid_labels == label).sum()) for label in cluster_ids]
    largest_cluster_ratio = (
        max(cluster_sizes) / n_items if cluster_sizes else np.nan
    )

    silhouette = np.nan
    if num_clusters >= 2 and clustered_count > num_clusters:
        silhouette = float(
            silhouette_score(
                matrix[valid_mask],
                valid_labels,
                metric="cosine",
            )
        )

    return {
        "n_items": n_items,
        "num_clusters": num_clusters,
        "noise_count": noise_count,
        "noise_ratio": noise_count / n_items,
        "largest_cluster_ratio": largest_cluster_ratio,
        "silhouette": silhouette,
        "is_degenerate": int(num_clusters <= 1),
    }


def aggregate_parameter_result(
    eps: float,
    min_samples: int,
    user_metrics: pd.DataFrame,
) -> dict:
    silhouette_values = user_metrics["silhouette"].dropna()
    total_items = int(user_metrics["n_items"].sum())
    total_noise = int(user_metrics["noise_count"].sum())
    silhouette_user_ratio = len(silhouette_values) / len(user_metrics)
    mean_silhouette = (
        float(silhouette_values.mean()) if len(silhouette_values) else np.nan
    )
    weighted_noise_ratio = total_noise / total_items

    # Diagnostic ranking score. It rewards separation, item coverage, and the
    # proportion of users for which at least two clusters can be evaluated.
    selection_score = (
        mean_silhouette * (1.0 - weighted_noise_ratio) * silhouette_user_ratio
        if np.isfinite(mean_silhouette)
        else -np.inf
    )

    return {
        "eps": eps,
        "min_samples": min_samples,
        "num_users": len(user_metrics),
        "mean_num_clusters": user_metrics["num_clusters"].mean(),
        "median_num_clusters": user_metrics["num_clusters"].median(),
        "mean_noise_ratio_macro": user_metrics["noise_ratio"].mean(),
        "noise_ratio_item_weighted": weighted_noise_ratio,
        "degenerate_user_ratio": user_metrics["is_degenerate"].mean(),
        "silhouette_valid_users": len(silhouette_values),
        "silhouette_valid_user_ratio": silhouette_user_ratio,
        "mean_cosine_silhouette": mean_silhouette,
        "median_cosine_silhouette": (
            float(silhouette_values.median()) if len(silhouette_values) else np.nan
        ),
        "mean_largest_cluster_ratio": user_metrics["largest_cluster_ratio"].mean(),
        "selection_score": selection_score,
    }


def run_grid_search(
    histories: Mapping[str, Sequence[str]],
    embedding_map: Mapping[str, np.ndarray],
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
    save_user_metrics: bool,
    output_dir: Path,
) -> pd.DataFrame:
    summary_rows = []
    for min_samples in min_samples_values:
        for eps in eps_values:
            rows = []
            for user_id, item_ids in histories.items():
                matrix = np.vstack([embedding_map[item_id] for item_id in item_ids])
                labels = DBSCAN(
                    eps=eps,
                    min_samples=min_samples,
                    metric="cosine",
                ).fit_predict(matrix)
                metrics = evaluate_one_user(matrix, labels)
                metrics.update(
                    {"user_id": user_id, "eps": eps, "min_samples": min_samples}
                )
                rows.append(metrics)

            user_metrics = pd.DataFrame(rows)
            summary_rows.append(
                aggregate_parameter_result(eps, min_samples, user_metrics)
            )
            if save_user_metrics:
                name = f"user_metrics_eps_{eps:g}_min_{min_samples}.csv"
                user_metrics.to_csv(output_dir / name, index=False)

            print(
                f"eps={eps:g}, min_samples={min_samples}: "
                f"clusters={user_metrics['num_clusters'].mean():.3f}, "
                f"noise={user_metrics['noise_ratio'].mean():.3f}, "
                f"valid_silhouette_users={user_metrics['silhouette'].notna().mean():.3f}"
            )

    results = pd.DataFrame(summary_rows)
    return results.sort_values(
        ["selection_score", "mean_cosine_silhouette"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)


def choose_recommendation(
    results: pd.DataFrame,
    max_noise_ratio: float,
    max_degenerate_ratio: float,
) -> tuple[pd.Series, str]:
    eligible = results.loc[
        (results["noise_ratio_item_weighted"] <= max_noise_ratio)
        & (results["degenerate_user_ratio"] <= max_degenerate_ratio)
        & np.isfinite(results["mean_cosine_silhouette"])
    ]
    if len(eligible):
        return eligible.iloc[0], "passed_constraints"
    return results.iloc[0], "fallback_no_configuration_passed_constraints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid-search DBSCAN parameters for user-level semantic clustering"
    )
    parser.add_argument("--interactions", type = str, default="/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/inter_data.csv")
    parser.add_argument("--titles", type=str, default='/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/ID_title.txt')
    parser.add_argument(
        "--embeddings",
        default='/data/lwang9/CDR_data_process/data_process_LLM_CDR/datasets/general/item_embedding_ds_8B.pt',
        help="Path to the precomputed item_embedding_ds_8B.pt file",
    )
    parser.add_argument("--output_dir", type=str, default = '/home/lwang9/Data/CSBiT_CDSR_R2/datasets/general')
    parser.add_argument(
        "--eps_values",
        type=float,
        nargs="+",
        default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        # default=[0.10],
    )
    parser.add_argument(
        "--min_samples_values", type=int, nargs="+",
        default=[2, 3, 4]
        # default = [2]
    )
    parser.add_argument(
        "--min_sequence_length",
        type=int,
        default=11,
        help="Minimum training-history length; 11 targets users affected by B=10 sampling",
    )
    parser.add_argument(
        "--max_users",
        type=int,
        default=None,
        help="Optional deterministic user subsample for faster exploratory search",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max_noise_ratio", type=float, default=0.50)
    parser.add_argument("--max_degenerate_ratio", type=float, default=0.80)
    parser.add_argument("--save_user_metrics", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(eps <= 0 for eps in args.eps_values):
        raise ValueError("All eps values must be positive")
    if any(value < 2 for value in args.min_samples_values):
        raise ValueError("All min_samples values must be at least 2")

    output_dir = args.output_dir
    # output_dir.mkdir(parents=True, exist_ok=True)

    interactions = load_interactions(args.interactions)
    # interactions.to_csv(f"{output_dir}/dbscan_grid_search_summary.csv", index=False)
    histories = build_training_histories(
        interactions,
        min_sequence_length=args.min_sequence_length,
        max_users=args.max_users,
        seed=args.seed,
    )
    required_items = {item for sequence in histories.values() for item in sequence}
    title_item_ids = load_title_item_ids(args.titles)
    embedding_map = load_embedding_map(
        args.embeddings,
        title_item_ids=title_item_ids,
        required_item_ids=required_items,
    )

    results = run_grid_search(
        histories=histories,
        embedding_map=embedding_map,
        eps_values=sorted(set(args.eps_values)),
        min_samples_values=sorted(set(args.min_samples_values)),
        save_user_metrics=args.save_user_metrics,
        output_dir=output_dir,
    )
    results.to_csv(f"{output_dir}/dbscan_grid_search_summary.csv", index=False)

    recommended, status = choose_recommendation(
        results,
        max_noise_ratio=args.max_noise_ratio,
        max_degenerate_ratio=args.max_degenerate_ratio,
    )
    recommendation = {
        "status": status,
        "recommended_eps": float(recommended["eps"]),
        "recommended_min_samples": int(recommended["min_samples"]),
        "selection_score": float(recommended["selection_score"]),
        "mean_cosine_silhouette": float(recommended["mean_cosine_silhouette"]),
        "noise_ratio_item_weighted": float(recommended["noise_ratio_item_weighted"]),
        "degenerate_user_ratio": float(recommended["degenerate_user_ratio"]),
        "silhouette_valid_user_ratio": float(
            recommended["silhouette_valid_user_ratio"]
        ),
        "num_users": int(recommended["num_users"]),
        "selection_note": (
            "This is an internal clustering recommendation. Confirm the final "
            "choice using recommendation performance on the validation set only."
        ),
    }
    with open(f"{output_dir}/recommended_dbscan_params.json","w",encoding="utf-8") as f:
        json.dump(recommendation, f, indent=2, ensure_ascii=False)

    print("\nRecommended diagnostic configuration:")
    print(json.dumps(recommendation, indent=2))
    # print(f"\nFull results: {(output_dir / 'dbscan_grid_search_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
