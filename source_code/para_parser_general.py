import argparse


def parse():
    parser = argparse.ArgumentParser(
        description="Step-1 item preference prediction"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        metavar="N",
        help="Effective global batch size",
    )

    parser.add_argument(
        "--micro_batch_size",
        type=int,
        default=4,
        metavar="N",
        help="Batch size processed by each GPU at one time",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        metavar="N",
        help="Number of training epochs",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        metavar="LR",
        help="Learning rate",
    )

    parser.add_argument(
        "--cutoff_len",
        type=int,
        default=512,
        help="Maximum number of input tokens",
    )

    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank",
    )

    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--lora_target_modules",
        nargs="+",
        type=str,
        default=["q_proj", "v_proj"],
    )

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--base_model_path",
        type=str,
        default=(
            "/data/kedxu/LLM_CDR/"
            "DeepSeek-R1-Distill-Llama-8B/"
        ),
    )

    parser.add_argument(
        "--task",
        type=str,
        default="general",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="beauty",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2022,
    )

    parser.add_argument(
        "--group_by_length",
        action="store_true",
        default=False,
        help="Group training samples with similar token lengths",
    )

    parser.add_argument(
        "--method",
        type=str,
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
        default="recency",
    )
    parser.add_argument(
        "--validation_sampling_seed",
        type=int,
        default=2026,
    )
    return parser.parse_args()