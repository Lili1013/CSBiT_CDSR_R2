"""Train the Step-2 cluster model for the strict cold-user scenario.

This is a dedicated entry point around the existing, validated training core
in train_step2_speed.py. It fixes the experimental factors to cluster sampling,
correct generalized embeddings, and normalized fusion, while adding cold-user
path resolution and leakage checks.
"""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from para_parser_cold_user import parse
from train_step2_speed import train
import os


def load_prompt_users(path: str | Path) -> tuple[list[dict], set[str]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {path}")
    users = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "user" not in record:
            raise ValueError(f"Record {index} in {path} has no user field")
        users.add(str(record["user"]))
    return records, users


def load_cold_user_ids(path: str | Path, expected_count: int) -> set[str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cold-user ID file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        users = [str(user) for user in payload]
    elif isinstance(payload, dict) and isinstance(payload.get("user_ids"), list):
        users = [str(user) for user in payload["user_ids"]]
    else:
        raise ValueError(
            f"{path} must contain a user-ID list or an object with user_ids"
        )
    if len(users) != len(set(users)):
        raise ValueError(f"Duplicate user IDs found in {path}")
    if len(users) != expected_count:
        raise ValueError(
            f"{path} contains {len(users)} users, but "
            f"num_cold_users={expected_count}"
        )
    return set(users)


def configure_cold_user_paths(args) -> dict[str, Path]:
    """Set every cold-user path explicitly before entering shared training."""
    data_dir = Path(args.data_root) / args.task / args.dataset
    prompt_dir = data_dir / "step2_prompts" / "cluster" / "cold_user"
    shared_dir = data_dir / "step2_prompts" / "cold_user_shared"
    experiment = "correct_norm"

    defaults = {
        "train_prompt": prompt_dir / "train_prompt.json",
        "valid_prompt": prompt_dir / "validation_prompt.json",
        "train_reps": data_dir / "train_user_reps_cluster.pt",
        "valid_reps": data_dir / "validation_user_reps_cluster.pt",
        "cold_user_ids": (
            shared_dir / f"cold_user_ids_{args.num_cold_users}.json"
        ),
        "validation_user_ids": (
            shared_dir
            / f"shared_validation_users_{args.validation_users}.json"
        ),
        "output": (
            Path(args.save_root)
            / args.task
            / args.dataset
            / "cluster"
            / "cold_user"
            / experiment
            / f"seed_{args.seed}"
            / "best_model"
        ),
    }

    args.train_prompt_path = str(
        Path(args.train_prompt_path) if args.train_prompt_path else defaults["train_prompt"]
    )
    args.valid_prompt_path = str(
        Path(args.valid_prompt_path) if args.valid_prompt_path else defaults["valid_prompt"]
    )
    args.train_user_reps_path = str(
        Path(args.train_user_reps_path) if args.train_user_reps_path else defaults["train_reps"]
    )
    args.valid_user_reps_path = str(
        Path(args.valid_user_reps_path) if args.valid_user_reps_path else defaults["valid_reps"]
    )
    args.cold_user_ids_path = str(
        Path(args.cold_user_ids_path) if args.cold_user_ids_path else defaults["cold_user_ids"]
    )
    args.validation_user_ids_path = str(
        Path(args.validation_user_ids_path)
        if args.validation_user_ids_path
        else defaults["validation_user_ids"]
    )
    args.output_dir = str(
        Path(args.output_dir) if args.output_dir else defaults["output"]
    )
    return {key: Path(value) for key, value in defaults.items()}


def validate_cold_user_inputs(args) -> None:
    """Fail before model loading if a selected cold user leaked into training."""
    train_records, train_users = load_prompt_users(args.train_prompt_path)
    valid_records, valid_users = load_prompt_users(args.valid_prompt_path)
    cold_users = load_cold_user_ids(
        args.cold_user_ids_path, args.num_cold_users
    )

    train_overlap = train_users & cold_users
    valid_overlap = valid_users & cold_users
    if train_overlap or valid_overlap:
        raise ValueError(
            "Cold-user leakage detected: "
            f"train_overlap={len(train_overlap)}, "
            f"valid_overlap={len(valid_overlap)}, "
            f"train_examples={sorted(train_overlap)[:10]}, "
            f"valid_examples={sorted(valid_overlap)[:10]}"
        )

    for path in (args.train_user_reps_path, args.valid_user_reps_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Representation file does not exist: {path}")

    logger.info(
        f"Cold-user inputs verified: cold_users={len(cold_users)}, "
        f"train_records={len(train_records)}, train_users={len(train_users)}, "
        f"valid_records={len(valid_records)}, valid_users={len(valid_users)}"
    )


def annotate_saved_metrics(args) -> None:
    """Record the dedicated scenario and exact input paths after training."""
    metrics_path = Path(args.output_dir) / "best_metrics.json"
    if not metrics_path.is_file():
        logger.warning(f"No best_metrics.json found at {metrics_path}")
        return
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    metrics.update(
        {
            "scenario": "cold_user",
            "sampling_method": "cluster",
            "embedding_control": "correct",
            "fusion_method": "norm",
            "train_prompt_path": args.train_prompt_path,
            "valid_prompt_path": args.valid_prompt_path,
            "cold_user_ids_path": args.cold_user_ids_path,
        }
    )
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse()
    configure_cold_user_paths(args)
    validate_cold_user_inputs(args)

    logger.info("Cold-user Step-2 configuration:")
    logger.info("  method=cluster, embedding_control=correct, fusion=norm")
    logger.info(f"  train_prompt={args.train_prompt_path}")
    logger.info(f"  valid_prompt={args.valid_prompt_path}")
    logger.info(f"  cold_user_ids={args.cold_user_ids_path}")
    logger.info(f"  output_dir={args.output_dir}")

    train(args)
    annotate_saved_metrics(args)


if __name__ == "__main__":
    main()
