"""Configuration dedicated to Step-2 cold-user training.

The experimental design is intentionally fixed to:
  sampling method = cluster;
  embedding control = correct;
  fusion method = norm.

The default paths match the files generated previously for the Toys dataset.
Every path can still be overridden from the command line when necessary.
"""

from __future__ import annotations

import argparse


PROJECT_ROOT = "/data/lwang9/CSBiT_CDSR_R2"
DATA_ROOT = f"{PROJECT_ROOT}/datasets"
SAVE_ROOT = f"{PROJECT_ROOT}/save_paras"
DEFAULT_TASK = "specific"
DEFAULT_DATASET = "grocery"
DEFAULT_SEED = 2026
DEFAULT_NUM_COLD_USERS = 1000
DEFAULT_VALIDATION_USERS = 1000

DATASET_DIR = f"{DATA_ROOT}/{DEFAULT_TASK}/{DEFAULT_DATASET}"
COLD_PROMPT_DIR = f"{DATASET_DIR}/step2_prompts/cluster/cold_user"
COLD_SHARED_DIR = f"{DATASET_DIR}/step2_prompts/cold_user_shared"
DEFAULT_OUTPUT_DIR = (
    f"{SAVE_ROOT}/{DEFAULT_TASK}/{DEFAULT_DATASET}/cluster/cold_user/"
    f"correct_norm/seed_{DEFAULT_SEED}/best_model"
)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step-2 cluster-model training for the cold-user scenario"
    )

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--cutoff_len", type=int, default=2048)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        nargs="+",
        default=["q_proj", "v_proj"],
    )

    parser.add_argument(
        "--train_on_inputs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep false so loss is computed only on the 0/1 response",
    )
    parser.add_argument(
        "--load_8bit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="/data/lwang9/LLM_CDR/DeepSeek-R1-Distill-Llama-8B/",
    )

    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--control_seed", type=int, default=2026)
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument(
        "--num_cold_users", type=int, default=DEFAULT_NUM_COLD_USERS
    )

    parser.add_argument(
        "--validation_users", type=int, default=DEFAULT_VALIDATION_USERS
    )
    parser.add_argument("--validation_sampling_seed", type=int, default=2026)
    parser.add_argument(
        "--validation_user_ids_path",
        type=str,
        default=(
            f"{COLD_SHARED_DIR}/"
            f"shared_validation_users_{DEFAULT_VALIDATION_USERS}.json"
        ),
    )
    parser.add_argument(
        "--expected_validation_negatives",
        type=int,
        default=99,
    )
    parser.add_argument(
        "--ranking_ks",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
    )
    parser.add_argument("--selection_k", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)

    parser.add_argument(
        "--attn_implementation",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
        default="auto",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--device_placement",
        choices=["single", "auto"],
        default="single",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--length_bucket_multiplier", type=int, default=50)
    parser.add_argument("--log_every_steps", type=int, default=20)
    parser.add_argument(
        "--compute_validation_loss",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--save_optimizer_state",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default=DATA_ROOT,
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default=SAVE_ROOT,
    )
    parser.add_argument(
        "--train_prompt_path",
        type=str,
        default=f"{COLD_PROMPT_DIR}/train_prompt.json",
    )
    parser.add_argument(
        "--valid_prompt_path",
        type=str,
        default=f"{COLD_PROMPT_DIR}/validation_prompt.json",
    )
    parser.add_argument(
        "--train_user_reps_path",
        type=str,
        default=f"{DATASET_DIR}/train_user_reps_cluster.pt",
    )
    parser.add_argument(
        "--valid_user_reps_path",
        type=str,
        default=f"{DATASET_DIR}/validation_user_reps_cluster.pt",
    )
    parser.add_argument(
        "--cold_user_ids_path",
        type=str,
        default=(
            f"{COLD_SHARED_DIR}/"
            f"cold_user_ids_{DEFAULT_NUM_COLD_USERS}.json"
        ),
    )
    parser.add_argument(
        "--output_dir", type=str, default=DEFAULT_OUTPUT_DIR
    )

    args = parser.parse_args()

    # Fixed experimental factors for this dedicated entry point. These fields
    # are required by the shared train_step2_speed.train implementation.
    args.scenario = "cold_user"
    args.method = "cluster"
    args.embedding_control = "correct"
    args.fusion_method = "norm"
    return args

