"""Extract candidate-independent user representations for Step 2."""

from __future__ import annotations

import json
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault(
    "CUDA_VISIBLE_DEVICES",
    "0",
)
import re
import warnings
from pathlib import Path

# Configure the allocator before importing torch/initializing CUDA.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from loguru import logger
from tqdm import tqdm

from llm_rep import Llm_Rep


warnings.filterwarnings("ignore")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
torch.set_num_threads(1)


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except (AttributeError, RuntimeError):
        pass
    return "cpu"


def extract_history(input_text: str) -> str:
    """Remove the candidate and return only the user interaction history."""
    text = str(input_text).strip()
    patterns = [
        r"The user has interacted with the following items:\s*(.*?)"
        r"\.?\s*Candidate item:\s*",
        r"Domain-specific interaction history:\s*(.*?)"
        r"\.?\s*Candidate item:\s*",
        r"Interaction history:\s*(.*?)"
        r"\.?\s*Candidate item:\s*",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            history = match.group(1).strip().rstrip(".")
            if not history:
                raise ValueError("The extracted interaction history is empty")
            return history
    raise ValueError(
        "Cannot locate the history/candidate delimiters in Input. "
        f"Input prefix: {text[:200]!r}"
    )


def load_one_history_per_user(path: str | Path) -> tuple[list[str], list[str]]:
    """Keep only the first candidate record for each user.

    This does not assume how many negatives were generated. Therefore, it
    works for train/validation data with one positive plus one negative and
    test data with one positive plus 99 negatives.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    user_histories: dict[str, str] = {}
    for index, record in enumerate(records):
        if "user" not in record or "Input" not in record:
            raise ValueError(f"Record {index} in {path} lacks user or Input")

        user_id = str(record["user"])

        # build_step1_instructions.py stores all candidate records of a user
        # together. Their interaction histories are identical, so only the
        # first record is needed, regardless of the negative-sample count.
        if user_id in user_histories:
            continue

        user_histories[user_id] = extract_history(record["Input"])

    users = list(user_histories)
    histories = [user_histories[user_id] for user_id in users]
    logger.info(
        f"Loaded {len(records)} candidate records and {len(users)} unique users "
        f"from {path}"
    )
    return users, histories


def iter_batches(values_a, values_b, batch_size):
    for start in range(0, len(values_a), batch_size):
        end = start + batch_size
        yield values_a[start:end], values_b[start:end]


def save_embeddings(embeddings: dict[str, torch.Tensor], save_path: str | Path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if save_path.suffix == ".pt":
        # Prefer .pt: much smaller and faster than a JSON array of floats.
        torch.save(embeddings, save_path)
    elif save_path.suffix == ".json":
        serializable = {
            user_id: vector.float().tolist()
            for user_id, vector in embeddings.items()
        }
        with save_path.open("w", encoding="utf-8") as handle:
            json.dump(serializable, handle, ensure_ascii=False)
    else:
        raise ValueError("save_user_rep_path must end with .pt or .json")


def main(
    base_model: str,
    lora_weights: str,
    data_paths: list[str],
    batch_size: int,
    save_user_rep_path: str,
    load_8bit: bool = True,
    fine_tune: bool = True,
    max_length: int = 512,
):
    if not base_model:
        raise ValueError("base_model cannot be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    llm_rep = Llm_Rep(
        device=detect_device(),
        base_model=base_model,
        load_8bit=load_8bit,
        lora_weights=lora_weights,
        fine_tune=fine_tune,
        max_length=max_length,
    )

    trainable_parameters = [
        name
        for name, parameter in llm_rep.model.named_parameters()
        if parameter.requires_grad
    ]
    if trainable_parameters:
        examples = ", ".join(trainable_parameters[:5])
        raise RuntimeError(
            "The Step-1 model must be completely frozen during user "
            f"representation extraction. Trainable examples: {examples}"
        )
    if llm_rep.model.training:
        raise RuntimeError(
            "The Step-1 model must be in evaluation mode during extraction"
        )
    logger.info(
        "Loaded the frozen Step-1 model; [UserEmb] uses the fixed "
        "pretrained EOS input embedding"
    )

    all_embeddings: dict[str, torch.Tensor] = {}
    for data_path in data_paths:
        users, histories = load_one_history_per_user(data_path)
        total_batches = (len(users) + batch_size - 1) // batch_size
        for user_batch, history_batch in tqdm(
            iter_batches(users, histories, batch_size),
            total=total_batches,
            desc=Path(data_path).name,
        ):
            batch_embeddings = llm_rep.get_user_rep(history_batch)
            for user_id, vector in zip(user_batch, batch_embeddings):
                if user_id in all_embeddings:
                    raise ValueError(f"Duplicate user across input files: {user_id}")
                all_embeddings[user_id] = vector.to(torch.float16)
            del batch_embeddings

    logger.info(
        f"Saving {len(all_embeddings)} user representations to "
        f"{save_user_rep_path}"
    )
    save_embeddings(all_embeddings, save_user_rep_path)


if __name__ == "__main__":
    # TASK = "specific"
    # DATASET = "beauty"
    # SPLIT = "validation"
    # METHOD = "cluster_recency"
    # seed = "seed_2023"
    TASK = os.environ.get(
        "TASK",
        "specific",
    )
    DATASET = os.environ.get(
        "DATASET",
        "grocery",
    )
    SPLIT = os.environ.get(
        "SPLIT",
        "validation",
    )
    METHOD = os.environ.get(
        "METHOD",
        "cluster",
    )

    seed_value = os.environ.get(
        "SEED",
        "2022",
    )
    seed = (
        seed_value
        if seed_value.startswith("seed_")
        else f"seed_{seed_value}"
    )

    BASE_MODEL = "/data/kedxu/LLM_CDR/DeepSeek-R1-Distill-Llama-8B/"
    LORA_WEIGHTS = (
        f"/data/kedxu/CSBiT_CDSR_R2/save_paras/general/{METHOD}/{seed}/"
        f"best_model/best_adapter"
    )
    DATA_PATHS = [
        f"/data/kedxu/CSBiT_CDSR_R2/datasets/{TASK}/{DATASET}/step2_prompts/{METHOD}/"
        f"{SPLIT}_prompt.json"
    ]
    #for cold user
    # DATA_PATHS = [
    #     f"/data/lwang9/CSBiT_CDSR_R2/datasets/{TASK}/{DATASET}/step2_prompts/cold_user_shared/"
    #     f"{SPLIT}_prompt.json"
    # ]
    SAVE_PATH = (
        f"/data/kedxu/CSBiT_CDSR_R2/datasets/{TASK}/{DATASET}/{seed}/"
        f"{SPLIT}_user_reps_{METHOD}.pt"
    )
    # # for cold user
    # SAVE_PATH = (
    #     f"/data/lwang9/CSBiT_CDSR_R2/datasets/{TASK}/{DATASET}/{seed}/"
    #     f"{SPLIT}_user_reps_{METHOD}_cold_user.pt"
    # )

    main(
        base_model=BASE_MODEL,
        lora_weights=LORA_WEIGHTS,
        data_paths=DATA_PATHS,
        # The extractor automatically splits an unusually long batch after an
        # OOM, but a small starting batch avoids the failed allocation and is
        # safer when another process shares the GPU.
        batch_size=2,
        save_user_rep_path=SAVE_PATH,
        load_8bit=True,
        fine_tune=True,
        max_length=512,
    )
