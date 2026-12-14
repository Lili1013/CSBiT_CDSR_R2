"""Default configuration for Step-2 domain-specific LoRA training."""

from __future__ import annotations

import argparse

from tensorboard import default


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step-2 domain-specific model")

    parser.add_argument("--batch_size", type=int, default=4,
                        help="Effective batch size after gradient accumulation")
    parser.add_argument(
        "--micro_batch_size",
        type=int,
        default=1,
        help=(
            "Per-device DataLoader batch size. Use 1 for 2,048-token "
            "training on a 24 GiB GPU; the effective batch size is retained "
            "through gradient accumulation"
        ),
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=2,
        help="Validation inference batch size; 2 is the memory-safe default",
    )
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
        help=(
            "Normally false so loss is computed only on the response tokens "
            "(the 0/1 label and EOS), matching the existing experiments"
        ),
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
        # default = "/data/lwang9/CSBiT_CDSR_R2/save_paras/specific/grocery/cluster_recency/direct_step1_finetune/seed_2026/best_model"
    )

    parser.add_argument("--task", type=str, default="specific")
    parser.add_argument("--dataset", type=str, default="beauty")
    parser.add_argument(
        "--method",
        choices=[
            "original",
            "cluster",
            "cluster_top",
            "cluster_random",
            "cluster_recency",
            "recency",
            "random",
            "popularity",
            "popularity_top",
        ],
        default="cluster",
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--embedding_control",
        choices=[
            "correct",
            "shuffled",
            "random",
            "mean",
            "generic_token",
            "no_step1",
        ],
        default="correct",
    )
    parser.add_argument(
        "--fusion_method",
        choices=["direct", "norm", "projector"],
        default="norm",
    )
    parser.add_argument("--control_seed", type=int, default=2026)
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument(
        "--validation_users",
        type=int,
        default=1000,
        help="Number of validation users; all candidate records are retained",
    )
    parser.add_argument(
        "--validation_sampling_seed",
        type=int,
        default=2026,
        help="Fixed independently of the training seed",
    )
    parser.add_argument(
        "--validation_user_ids_path",
        type=str,
        default=None,
        help=(
            "Shared validation-user JSON. It is created once if absent and "
            "reused by every method and training seed"
        ),
    )
    parser.add_argument(
        "--expected_validation_negatives",
        type=int,
        default=99,
        help="Required negatives per validation user; use -1 to disable count check",
    )
    parser.add_argument(
        "--ranking_ks",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="K values used for validation HR@K and NDCG@K",
    )
    parser.add_argument(
        "--selection_k",
        type=int,
        default=10,
        help="Select the best checkpoint using validation NDCG at this K",
    )
    parser.add_argument("--patience", type=int, default=2)

    parser.add_argument(
        "--attn_implementation",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
        default="auto",
        help="Attention backend; auto prefers FlashAttention-2 and falls back to SDPA",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Recompute activations during backward to reduce GPU memory. "
            "Enabled by default for 2,048-token prompts; use "
            "--no-gradient_checkpointing only when sufficient memory is free"
        ),
    )
    parser.add_argument(
        "--device_placement",
        choices=["single", "auto"],
        default="single",
        help=(
            "single keeps the complete quantized model on one visible GPU; "
            "auto permits Accelerate model dispatch"
        ),
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--length_bucket_multiplier", type=int, default=50)
    parser.add_argument("--log_every_steps", type=int, default=20)
    parser.add_argument(
        "--compute_validation_loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compute full-vocabulary validation loss. Disabled by default "
            "because checkpoint selection uses NDCG"
        ),
    )
    parser.add_argument(
        "--save_optimizer_state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save optimizer and early-stopping state for a true resume",
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default="/data/lwang9/CSBiT_CDSR_R2/datasets",
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default="/data/lwang9/CSBiT_CDSR_R2/save_paras",
    )
    parser.add_argument("--train_prompt_path", type=str, default=None)
    parser.add_argument("--valid_prompt_path", type=str, default=None)
    parser.add_argument("--train_user_reps_path", type=str, default=None)
    parser.add_argument("--valid_user_reps_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    return parser.parse_args()
