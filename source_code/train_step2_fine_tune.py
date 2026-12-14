"""Continue fine-tuning the multi-domain Step-1 LoRA on a target domain.

This control does not extract or inject [UserEmb].  It loads the Step-1 LoRA
trained on multi-domain data and directly continues updating that same adapter
with target-domain binary preference prompts.  The best checkpoint is selected
with validation NDCG, using complete candidate groups per user.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file as load_safetensors
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from para_parser_specific import parse


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


USER_TOKEN = "[UserEmb]"
IGNORE_INDEX = -100
VECTOR_CONTROLS = {"correct", "shuffled", "random", "mean"}

# Speed-oriented defaults. They can also be supplied by para_parser_specific.py;
# getattr(args, ..., default) below keeps this file compatible with the old parser.
DEFAULT_NUM_WORKERS = 2
DEFAULT_LENGTH_BUCKET_MULTIPLIER = 50
DEFAULT_LOG_EVERY_STEPS = 20
DEFAULT_GRADIENT_CHECKPOINTING = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_seed(global_seed: int, *parts: object) -> int:
    key = "|".join([str(global_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def load_json_array(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return records


def select_complete_validation_users(
    records: Sequence[dict],
    num_users: int,
    sampling_seed: int,
    user_ids_path: str | Path,
) -> tuple[list[dict], list[str]]:
    """Create/reuse one shared user list and retain every candidate per user."""
    available_users = sorted({str(record["user"]) for record in records})
    available_set = set(available_users)
    if num_users < 0:
        return list(records), available_users
    if num_users < 1:
        raise ValueError("validation_users must be positive or -1 for all users")

    user_ids_path = Path(user_ids_path)
    if user_ids_path.is_file():
        with user_ids_path.open("r", encoding="utf-8") as handle:
            saved = json.load(handle)
        if isinstance(saved, list):
            selected_users = [str(user) for user in saved]
        elif isinstance(saved, dict) and isinstance(saved.get("user_ids"), list):
            selected_users = [str(user) for user in saved["user_ids"]]
            saved_seed = saved.get("sampling_seed")
            if saved_seed is not None and int(saved_seed) != sampling_seed:
                raise ValueError(
                    f"{user_ids_path} was generated with sampling_seed="
                    f"{saved_seed}, but the current value is {sampling_seed}"
                )
        else:
            raise ValueError(
                f"{user_ids_path} must contain a user-ID list or an object "
                "with a user_ids list"
            )
        if len(selected_users) != len(set(selected_users)):
            raise ValueError(f"Duplicate user IDs found in {user_ids_path}")
        if len(selected_users) != num_users:
            raise ValueError(
                f"{user_ids_path} contains {len(selected_users)} users, but "
                f"validation_users={num_users}"
            )
        logger.info(
            f"Loaded {len(selected_users)} shared validation users from "
            f"{user_ids_path}"
        )
    else:
        if num_users > len(available_users):
            raise ValueError(
                f"Requested {num_users} validation users, but only "
                f"{len(available_users)} are available"
            )
        selected_users = sorted(
            random.Random(sampling_seed).sample(available_users, num_users)
        )
        user_ids_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sampling_seed": sampling_seed,
            "num_users": num_users,
            "source_user_count": len(available_users),
            "user_ids": selected_users,
        }
        user_ids_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            f"Created {user_ids_path} with {len(selected_users)} shared "
            "validation users"
        )

    missing_users = sorted(set(selected_users) - available_set)
    if missing_users:
        raise ValueError(
            f"The validation prompt is missing {len(missing_users)} users "
            f"listed in {user_ids_path}; examples={missing_users[:10]}"
        )
    selected_set = set(selected_users)
    selected_records = [
        record
        for record in records
        if str(record["user"]) in selected_set
    ]
    return selected_records, selected_users


def load_user_representations(path: str | Path) -> dict[str, torch.Tensor]:
    """Load .pt (preferred) or legacy JSON user-vector dictionaries."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"User-representation file does not exist: {path}")
    if path.suffix == ".pt":
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            raw = torch.load(path, map_location="cpu")
    elif path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    else:
        raise ValueError(f"Unsupported representation format: {path.suffix}")
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a user->vector dictionary in {path}")

    representations: dict[str, torch.Tensor] = {}
    hidden_size: int | None = None
    for user_id, value in raw.items():
        vector = torch.as_tensor(value, dtype=torch.float32).reshape(-1).contiguous()
        if hidden_size is None:
            hidden_size = vector.numel()
        elif vector.numel() != hidden_size:
            raise ValueError(
                f"Inconsistent vector size for user {user_id}: "
                f"{vector.numel()} versus {hidden_size}"
            )
        vector.requires_grad_(False)
        representations[str(user_id)] = vector
    if not representations:
        raise ValueError(f"No user representations found in {path}")
    logger.info(
        f"Loaded {len(representations)} frozen vectors with dimension "
        f"{hidden_size} from {path}"
    )
    return representations


def build_derangement(users: Sequence[str], seed: int) -> dict[str, str]:
    """Create a deterministic mapping in which no user maps to itself."""
    users = sorted(set(str(user) for user in users))
    if len(users) < 2:
        raise ValueError("At least two users are required for shuffled control")
    ordered = users.copy()
    random.Random(seed).shuffle(ordered)
    shifted = ordered[1:] + ordered[:1]
    mapping = dict(zip(ordered, shifted))
    if any(user == other for user, other in mapping.items()):
        raise RuntimeError("Failed to construct a user derangement")
    return mapping


def deterministic_random_vector(
    user_id: str, dimension: int, norm: float, seed: int
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(stable_seed(seed, "random_user_vector", user_id))
    vector = torch.randn(dimension, generator=generator, dtype=torch.float32)
    return vector / vector.norm(p=2).clamp_min(1e-12) * float(norm)


def make_control_representations(
    control: str,
    train_base: dict[str, torch.Tensor] | None,
    valid_base: dict[str, torch.Tensor] | None,
    control_seed: int,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
    """Build frozen train/validation vectors for one experimental control."""
    if control in {"no_step1", "generic_token"}:
        return None, None
    if train_base is None or valid_base is None:
        raise ValueError(f"{control} control requires Step-1 representations")
    if control == "correct":
        return train_base, valid_base

    if control == "mean":
        train_mean = torch.stack(list(train_base.values())).mean(dim=0)
        train_mean.requires_grad_(False)
        return (
            {user: train_mean for user in train_base},
            {user: train_mean for user in valid_base},
        )

    if control == "random":
        dimension = next(iter(train_base.values())).numel()
        train_random = {
            user: deterministic_random_vector(
                user, dimension, vector.norm().item(), control_seed
            )
            for user, vector in train_base.items()
        }
        valid_random = {
            user: deterministic_random_vector(
                user, dimension, vector.norm().item(), control_seed
            )
            for user, vector in valid_base.items()
        }
        return train_random, valid_random

    if control == "shuffled":
        # If train and validation contain the same LOO users, using the same
        # derangement preserves the same deliberately incorrect identity map.
        train_users = set(train_base)
        valid_users = set(valid_base)
        if train_users == valid_users:
            mapping = build_derangement(sorted(train_users), control_seed)
            return (
                {user: train_base[mapping[user]] for user in train_base},
                {user: valid_base[mapping[user]] for user in valid_base},
            )
        logger.warning(
            "Train and validation user sets differ; constructing a deterministic "
            "derangement independently within each split"
        )
        train_mapping = build_derangement(sorted(train_users), control_seed)
        valid_mapping = build_derangement(sorted(valid_users), control_seed)
        return (
            {
                user: train_base[train_mapping[user]]
                for user in train_base
            },
            {
                user: valid_base[valid_mapping[user]]
                for user in valid_base
            },
        )
    raise ValueError(f"Unsupported embedding control: {control}")


def generate_prompt_prefix(data_point: dict, embedding_control: str) -> str:
    """Exact prompt used to train the original Step-1 model."""
    return (
        "### Instruction: Predict whether the user will buy the candidate item "
        "based on user preferences. Output 1 if the user likes the item, or 0 "
        "if they dislike it."
        f"### Input: {str(data_point['Input'])}"
        "### Output:"
    )


class Step2PromptDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict],
        tokenizer,
        user_token_id: int | None,
        cutoff_len: int,
        train_on_inputs: bool,
        embedding_control: str,
        available_users: set[str] | None,
    ) -> None:
        self.examples: list[dict] = []
        uses_vectors = embedding_control in VECTOR_CONTROLS
        for index, record in enumerate(records):
            missing = {"user", "Input", "Output"} - set(record)
            if missing:
                raise ValueError(
                    f"Prompt record {index} lacks fields {sorted(missing)}"
                )
            user_id = str(record["user"])
            if uses_vectors and (
                available_users is None or user_id not in available_users
            ):
                raise KeyError(
                    f"Prompt user {user_id} has no generalized representation"
                )
            output = str(record["Output"]).strip()
            if output not in {"0", "1"}:
                raise ValueError(
                    f"Prompt record {index} has invalid label {output!r}"
                )

            prompt_ids = tokenizer(
                generate_prompt_prefix(record, embedding_control),
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
            answer_ids = tokenizer(
                output, add_special_tokens=False, truncation=False
            )["input_ids"]
            if len(answer_ids) != 1:
                raise ValueError(
                    f"Label {output!r} must be one token, received {answer_ids}"
                )
            input_ids = prompt_ids + answer_ids
            if tokenizer.eos_token_id is not None:
                input_ids.append(tokenizer.eos_token_id)
            if len(input_ids) > cutoff_len:
                raise ValueError(
                    f"User {user_id} prompt has {len(input_ids)} tokens, "
                    f"exceeding cutoff_len={cutoff_len}. Increase cutoff_len "
                    "or shorten the history; silent truncation is disabled."
                )

            expected_user_tokens = 0 if embedding_control == "no_step1" else 1
            actual_user_tokens = (
                input_ids.count(user_token_id)
                if user_token_id is not None
                else 0
            )
            if actual_user_tokens != expected_user_tokens:
                raise ValueError(
                    f"User {user_id} prompt contains {actual_user_tokens} "
                    f"{USER_TOKEN} tokens; expected {expected_user_tokens}"
                )

            answer_position = len(prompt_ids)
            labels = input_ids.copy()
            if not train_on_inputs:
                labels[:answer_position] = [IGNORE_INDEX] * answer_position
            self.examples.append(
                {
                    "user": user_id,
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                    "answer_position": answer_position,
                    "output_label": int(output),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


class LengthBucketBatchSampler(Sampler):
    """Create shuffled batches whose examples have similar token lengths.

    Randomizing a large pool before sorting preserves stochastic training while
    avoiding the worst case where a short prompt is padded to the length of an
    unrelated 1k/2k-token prompt.
    """

    def __init__(
        self,
        dataset: Step2PromptDataset,
        batch_size: int,
        seed: int,
        bucket_multiplier: int = DEFAULT_LENGTH_BUCKET_MULTIPLIER,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if bucket_multiplier < 1:
            raise ValueError("bucket_multiplier must be positive")
        self.lengths = [len(example["input_ids"]) for example in dataset.examples]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.bucket_size = self.batch_size * int(bucket_multiplier)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches = []
        for start in range(0, len(indices), self.bucket_size):
            pool = indices[start : start + self.bucket_size]
            pool.sort(key=self.lengths.__getitem__)
            # Alternating direction prevents all short/long batches from
            # appearing in a fixed local order.
            if rng.random() < 0.5:
                pool.reverse()
            batches.extend(
                pool[offset : offset + self.batch_size]
                for offset in range(0, len(pool), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch: Sequence[dict]) -> dict:
        max_length = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_masks, labels, answer_positions = [], [], [], []
        for item in batch:
            padding = max_length - len(item["input_ids"])
            input_ids.append([pad_token_id] * padding + item["input_ids"])
            attention_masks.append([0] * padding + item["attention_mask"])
            labels.append([IGNORE_INDEX] * padding + item["labels"])
            answer_positions.append(item["answer_position"] + padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "answer_positions": torch.tensor(answer_positions, dtype=torch.long),
            "output_labels": torch.tensor(
                [item["output_label"] for item in batch], dtype=torch.long
            ),
            "user_ids": [item["user"] for item in batch],
        }
    return collate_fn


class UserEmbeddingFusion(nn.Module):
    def __init__(
        self,
        method: str,
        hidden_size: int,
        projection_dim: int,
        reference_norm: float,
    ) -> None:
        super().__init__()
        self.method = method
        self.hidden_size = hidden_size
        self.projection_dim = projection_dim
        self.register_buffer(
            "reference_norm", torch.tensor(float(reference_norm), dtype=torch.float32)
        )
        if method == "projector":
            if projection_dim < 1:
                raise ValueError("projection_dim must be positive")
            self.projector = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, projection_dim),
                nn.GELU(),
                nn.Linear(projection_dim, hidden_size),
            )
        elif method in {"direct", "norm"}:
            self.projector = None
        else:
            raise ValueError(f"Unsupported fusion method: {method}")

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        if self.method == "direct":
            return vectors
        if self.method == "norm":
            return (
                vectors
                / vectors.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
                * self.reference_norm
            )
        return self.projector(vectors)


def prepare_input_embeddings(
    model,
    batch: dict,
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    embedding_control: str,
    fusion: UserEmbeddingFusion,
) -> torch.Tensor:
    embedding_layer = model.get_input_embeddings()
    input_device = embedding_layer.weight.device
    input_ids = batch["input_ids"].to(input_device, non_blocking=True)
    token_embeddings = embedding_layer(input_ids)

    if embedding_control == "no_step1":
        return token_embeddings
    if user_token_id is None:
        raise ValueError("user_token_id is required when [UserEmb] is present")
    user_mask = input_ids.eq(user_token_id)
    counts = user_mask.sum(dim=1)
    if not torch.all(counts.eq(1)):
        raise ValueError(
            "Every non-no_step1 input must contain exactly one [UserEmb]; "
            f"received {counts.detach().cpu().tolist()}"
        )
    if embedding_control == "generic_token":
        return token_embeddings
    if representations is None:
        raise ValueError(f"{embedding_control} requires user representations")

    user_vectors = torch.stack(
        [representations[str(user)] for user in batch["user_ids"]]
    ).to(input_device, dtype=torch.float32)
    if user_vectors.shape[-1] != token_embeddings.shape[-1]:
        raise ValueError(
            f"User-vector size {user_vectors.shape[-1]} does not match model "
            f"hidden size {token_embeddings.shape[-1]}"
        )
    fused_vectors = fusion(user_vectors).to(dtype=token_embeddings.dtype)
    return torch.where(
        user_mask.unsqueeze(-1),
        fused_vectors.unsqueeze(1),
        token_embeddings,
    )


def unwrap_causal_lm(model):
    """Return the underlying Hugging Face causal-LM from a PEFT wrapper."""
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def efficient_answer_forward(
    model,
    input_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    answer_positions: torch.Tensor,
    zero_token_id: int,
    one_token_id: int,
) -> dict[str, torch.Tensor]:
    """Compute the exact masked LM loss without sequence-wide vocabulary logits.

    With train_on_inputs=False, only the answer and the optional EOS positions
    are supervised. The original CausalLM computes [B, L, |V|] logits anyway.
    Here the decoder still processes the complete causal context, but lm_head is
    applied only to supervised positions. This preserves the original loss.
    """
    causal_lm = unwrap_causal_lm(model)
    decoder = getattr(causal_lm, "model", None)
    lm_head = causal_lm.get_output_embeddings()
    if decoder is None or lm_head is None:
        raise AttributeError(
            "Efficient answer-only forward requires a Llama-style causal LM "
            "with .model and get_output_embeddings()."
        )

    decoder_outputs = decoder(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden_states = decoder_outputs.last_hidden_state
    answer_positions = answer_positions.to(hidden_states.device)
    labels = labels.to(hidden_states.device)
    rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)

    # The hidden state immediately before the answer predicts token 0 or 1.
    answer_hidden = hidden_states[rows, answer_positions - 1]
    selected_ids = torch.tensor(
        [zero_token_id, one_token_id],
        dtype=torch.long,
        device=lm_head.weight.device,
    )
    selected_weight = lm_head.weight.index_select(0, selected_ids)
    selected_bias = None
    if getattr(lm_head, "bias", None) is not None:
        selected_bias = lm_head.bias.index_select(0, selected_ids)
    binary_logits = F.linear(
        answer_hidden.to(selected_weight.device),
        selected_weight,
        selected_bias,
    )

    # Match Hugging Face causal-LM shifting exactly: hidden[:, t] predicts
    # labels[:, t + 1]. Under the default response-only loss this selects just
    # the answer and EOS targets (normally two positions per example).
    shifted_targets = labels[:, 1:]
    supervised_mask = shifted_targets.ne(IGNORE_INDEX)
    supervised_hidden = hidden_states[:, :-1][supervised_mask]
    supervised_targets = shifted_targets[supervised_mask]
    if supervised_targets.numel() == 0:
        raise ValueError("The batch contains no supervised response tokens")
    supervised_logits = lm_head(
        supervised_hidden.to(lm_head.weight.device)
    )
    loss = F.cross_entropy(
        supervised_logits.float(),
        supervised_targets.to(supervised_logits.device),
    )
    return {"loss": loss, "binary_logits": binary_logits}


def forward_batch(
    model,
    batch: dict,
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    embedding_control: str,
    fusion: UserEmbeddingFusion,
    zero_token_id: int,
    one_token_id: int,
    answer_only_loss: bool,
):
    input_embeddings = prepare_input_embeddings(
        model,
        batch,
        representations,
        user_token_id,
        embedding_control,
        fusion,
    )
    device = input_embeddings.device
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    answer_positions = batch["answer_positions"].to(device, non_blocking=True)

    if answer_only_loss:
        return efficient_answer_forward(
            model,
            input_embeddings,
            attention_mask,
            labels,
            answer_positions,
            zero_token_id,
            one_token_id,
        )

    # Compatibility path for train_on_inputs=True, where all prompt tokens are
    # supervised and answer-only vocabulary projection cannot be used.
    outputs = model(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
        return_dict=True,
    )
    rows = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
    next_token_logits = outputs.logits[
        rows, answer_positions.to(outputs.logits.device) - 1
    ]
    binary_logits = next_token_logits[:, [zero_token_id, one_token_id]]
    return {"loss": outputs.loss, "binary_logits": binary_logits}


def validate_ranking_records(
    records: Sequence[dict], expected_negatives: int
) -> None:
    """Require one positive and a fixed negative candidate set per user."""
    label_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for index, record in enumerate(records):
        if "user" not in record or "Output" not in record:
            raise ValueError(
                f"Validation record {index} must contain user and Output"
            )
        label = str(record["Output"]).strip()
        if label not in {"0", "1"}:
            raise ValueError(
                f"Validation record {index} has invalid label {label!r}"
            )
        label_counts[str(record["user"])][int(label)] += 1

    errors = []
    for user_id, (negative_count, positive_count) in label_counts.items():
        if positive_count != 1 or (
            expected_negatives >= 0 and negative_count != expected_negatives
        ):
            errors.append(
                f"{user_id}: positives={positive_count}, "
                f"negatives={negative_count}"
            )
            if len(errors) == 10:
                break
    if errors:
        expected = (
            str(expected_negatives)
            if expected_negatives >= 0
            else "an unrestricted number of"
        )
        raise ValueError(
            "Validation must be a ranking set with exactly one positive and "
            f"{expected} negatives per user. Invalid examples: {errors}"
        )


@torch.inference_mode()
def evaluate_ranking(
    model,
    fusion: UserEmbeddingFusion,
    dataloader: DataLoader,
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    embedding_control: str,
    zero_token_id: int,
    one_token_id: int,
    ranking_ks: Sequence[int],
    answer_only_loss: bool,
) -> dict[str, float]:
    """Evaluate candidates per user using the binary-token ranking score."""
    model.eval()
    fusion.eval()
    total_loss, total_examples = 0.0, 0
    user_candidates: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for batch in tqdm(dataloader, desc="validation ranking", leave=False):
        outputs = forward_batch(
            model,
            batch,
            representations,
            user_token_id,
            embedding_control,
            fusion,
            zero_token_id,
            one_token_id,
            answer_only_loss,
        )
        batch_size = len(batch["user_ids"])
        total_loss += float(outputs["loss"].item()) * batch_size
        total_examples += batch_size

        # Ranking by log p(1)/p(0) is equivalent to ranking by this logit
        # difference and avoids normalization over the full vocabulary.
        scores = (
            outputs["binary_logits"][:, 1]
            - outputs["binary_logits"][:, 0]
        ).float().cpu().tolist()
        labels = batch["output_labels"].cpu().tolist()
        for user_id, score, label in zip(batch["user_ids"], scores, labels):
            user_candidates[str(user_id)].append((float(score), int(label)))

    if total_examples == 0:
        raise ValueError("Validation DataLoader is empty")

    ks = sorted(set(int(k) for k in ranking_ks))
    if not ks or ks[0] < 1:
        raise ValueError(f"ranking_ks must contain positive integers: {ranking_ks}")
    metric_sums = {
        **{f"hr_at_{k}": 0.0 for k in ks},
        **{f"ndcg_at_{k}": 0.0 for k in ks},
        "mrr": 0.0,
    }
    ranks = []
    for user_id, candidates in user_candidates.items():
        positives = [score for score, label in candidates if label == 1]
        negatives = [score for score, label in candidates if label == 0]
        if len(positives) != 1:
            raise ValueError(
                f"User {user_id} has {len(positives)} positive candidates"
            )
        positive_score = positives[0]
        # Conservative deterministic tie policy: a tied negative is ranked
        # ahead of the positive. Exact floating-point ties are normally rare.
        rank = 1 + sum(score >= positive_score for score in negatives)
        ranks.append(rank)
        metric_sums["mrr"] += 1.0 / rank
        for k in ks:
            if rank <= k:
                metric_sums[f"hr_at_{k}"] += 1.0
                metric_sums[f"ndcg_at_{k}"] += 1.0 / math.log2(rank + 1)

    num_users = len(user_candidates)
    metrics = {
        "validation_loss": total_loss / total_examples,
        "validation_users": num_users,
        "validation_candidates": total_examples,
        "mean_positive_rank": float(sum(ranks) / num_users),
    }
    metrics.update(
        {name: value / num_users for name, value in metric_sums.items()}
    )
    return metrics


def load_resume_weights(model, checkpoint: str | Path) -> None:
    checkpoint = Path(checkpoint)
    safe_path = checkpoint / "adapter_model.safetensors"
    bin_path = checkpoint / "adapter_model.bin"
    if safe_path.is_file():
        state_dict = load_safetensors(str(safe_path))
    elif bin_path.is_file():
        try:
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"No adapter weights found in {checkpoint}")
    set_peft_model_state_dict(model, state_dict)


def resolve_paths(args) -> dict[str, Path]:
    data_dir = Path(args.data_root) / args.task / args.dataset
    return {
        "train_prompt": Path(
            args.train_prompt_path or data_dir / f"step2_prompts/{args.method}/train_prompt.json"
        ),
        "valid_prompt": Path(
            args.valid_prompt_path or data_dir / f"step2_prompts/{args.method}/validation_prompt.json"
        ),
        "valid_user_ids": Path(
            args.validation_user_ids_path
            or data_dir
            / f"step2_prompts/shared_validation_users_{args.validation_users}.json"
        ),
        "step1_adapter": (
            Path(args.save_root)
            / "general"
            / args.method
            / "best_model"
            / "best_adapter"
        ),
        "output": Path(
            args.output_dir
            or Path(args.save_root)
            / args.task
            / args.dataset
            / args.method
            / "direct_step1_finetune"
            / f"seed_{args.seed}"
            / "best_model"
        ),
    }


def train(args) -> None:

    # This experiment deliberately excludes generalized-vector injection.
    args.embedding_control = "no_step1"
    args.fusion_method = "direct"

    if args.batch_size < args.micro_batch_size:
        raise ValueError("batch_size must be >= micro_batch_size")
    if args.batch_size % args.micro_batch_size != 0:
        raise ValueError("batch_size must be divisible by micro_batch_size")
    if args.embedding_control in {"generic_token", "no_step1"} and (
        args.fusion_method != "direct"
    ):
        raise ValueError(
            f"fusion_method={args.fusion_method} is not applicable to "
            f"embedding_control={args.embedding_control}; use direct"
        )
    accumulation_steps = args.batch_size // args.micro_batch_size
    set_seed(args.seed)
    paths = resolve_paths(args)

    train_records = load_json_array(paths["train_prompt"])
    valid_records, selected_validation_users = select_complete_validation_users(
        load_json_array(paths["valid_prompt"]),
        args.validation_users,
        args.validation_sampling_seed,
        paths["valid_user_ids"],
    )
    validate_ranking_records(
        valid_records, args.expected_validation_negatives
    )

    train_base = valid_base = None
    if args.embedding_control in VECTOR_CONTROLS:
        train_base = load_user_representations(paths["train_reps"])
        valid_base = load_user_representations(paths["valid_reps"])
    train_reps, valid_reps = make_control_representations(
        args.embedding_control,
        train_base,
        valid_base,
        args.control_seed,
    )

    step1_adapter_path = paths["step1_adapter"]
    if not (step1_adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Step-1 adapter does not exist: {step1_adapter_path}"
        )
    tokenizer = AutoTokenizer.from_pretrained(step1_adapter_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    user_token_id: int | None = None
    if args.embedding_control != "no_step1":
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [USER_TOKEN]}
        )
        user_token_id = tokenizer.convert_tokens_to_ids(USER_TOKEN)
        if tokenizer(USER_TOKEN, add_special_tokens=False)["input_ids"] != [
            user_token_id
        ]:
            raise ValueError(f"{USER_TOKEN} must serialize as exactly one token")

    requested_attention = getattr(args, "attn_implementation", "auto")
    if requested_attention == "auto":
        requested_attention = (
            "flash_attention_2"
            if importlib.util.find_spec("flash_attn") is not None
            else "sdpa"
        )
    model_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
        "attn_implementation": requested_attention,
    }
    if args.load_8bit:
        model_kwargs["load_in_8bit"] = True
    logger.info(f"Attention implementation: {requested_attention}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path, **model_kwargs
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        # A flash-attn package can be present but incompatible with the local
        # CUDA/PyTorch build. Fall back safely without requiring a code edit.
        if (
            requested_attention != "flash_attention_2"
            or "flash" not in str(exc).lower()
        ):
            raise
        logger.warning(
            f"FlashAttention-2 could not be initialized ({exc}); falling "
            "back to PyTorch SDPA"
        )
        model_kwargs["attn_implementation"] = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path, **model_kwargs
        )
    if args.embedding_control != "no_step1":
        model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            embedding_weight = model.get_input_embeddings().weight
            embedding_weight[user_token_id].copy_(
                embedding_weight[tokenizer.eos_token_id]
            )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    use_gradient_checkpointing = bool(
        getattr(
            args,
            "gradient_checkpointing",
            DEFAULT_GRADIENT_CHECKPOINTING,
        )
    )
    if args.load_8bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
    logger.info(
        f"Gradient checkpointing: {use_gradient_checkpointing} "
        "(disable for speed; enable only if memory is insufficient)"
    )

    # Continue training the existing Step-1 LoRA instead of creating a fresh
    # target-domain adapter.  A saved target-domain checkpoint can be supplied
    # through resume_from_checkpoint to resume an interrupted experiment.
    adapter_to_load = Path(
        args.resume_from_checkpoint or step1_adapter_path
    )
    model = PeftModel.from_pretrained(
        model,
        adapter_to_load,
        is_trainable=True,
    )
    logger.info(f"Trainable adapter initialized from {adapter_to_load}")
    model.print_trainable_parameters()

    embedding_weight = model.get_input_embeddings().weight
    hidden_size = int(embedding_weight.shape[-1])
    # Exclude the newly appended marker from the reference norm.
    # A deterministic vocabulary subset avoids materializing the full 128k x
    # hidden_size embedding matrix in float32 merely to estimate its norm.
    reference_count = min(4096, embedding_weight.shape[0] - 1)
    reference_rows = embedding_weight[:reference_count]
    reference_norm = float(
        reference_rows.detach().float().norm(p=2, dim=-1).mean().item()
    )
    fusion = UserEmbeddingFusion(
        args.fusion_method,
        hidden_size,
        args.projection_dim,
        reference_norm,
    ).to(embedding_weight.device)

    for name, representations in (("train", train_reps), ("validation", valid_reps)):
        if representations is not None:
            size = next(iter(representations.values())).numel()
            if size != hidden_size:
                raise ValueError(
                    f"{name} user-vector dimension {size} does not match "
                    f"model hidden size {hidden_size}"
                )

    train_dataset = Step2PromptDataset(
        train_records,
        tokenizer,
        user_token_id,
        args.cutoff_len,
        args.train_on_inputs,
        args.embedding_control,
        set(train_reps) if train_reps is not None else None,
    )
    valid_dataset = Step2PromptDataset(
        valid_records,
        tokenizer,
        user_token_id,
        args.cutoff_len,
        args.train_on_inputs,
        args.embedding_control,
        set(valid_reps) if valid_reps is not None else None,
    )
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    num_workers = int(getattr(args, "num_workers", DEFAULT_NUM_WORKERS))
    bucket_multiplier = int(
        getattr(
            args,
            "length_bucket_multiplier",
            DEFAULT_LENGTH_BUCKET_MULTIPLIER,
        )
    )
    train_batch_sampler = LengthBucketBatchSampler(
        train_dataset,
        args.micro_batch_size,
        args.seed,
        bucket_multiplier,
    )
    valid_batch_sampler = LengthBucketBatchSampler(
        valid_dataset,
        args.eval_batch_size,
        args.validation_sampling_seed,
        bucket_multiplier,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_batch_sampler,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_sampler=valid_batch_sampler,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    zero_ids = tokenizer("0", add_special_tokens=False)["input_ids"]
    one_ids = tokenizer("1", add_special_tokens=False)["input_ids"]
    if len(zero_ids) != 1 or len(one_ids) != 1:
        raise ValueError(f"Labels must be one token: 0={zero_ids}, 1={one_ids}")
    zero_token_id, one_token_id = zero_ids[0], one_ids[0]

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    trainable_parameters.extend(p for p in fusion.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    logger.info(
        f"control={args.embedding_control}, fusion={args.fusion_method}, "
        f"train_records={len(train_dataset)}, valid_records={len(valid_dataset)}, "
        f"valid_users={len(selected_validation_users)}, "
        f"output={paths['output']}"
    )

    if args.selection_k not in args.ranking_ks:
        args.ranking_ks = sorted(set([*args.ranking_ks, args.selection_k]))
    selection_metric = f"ndcg_at_{args.selection_k}"
    best_selection_value, patience_counter = -1.0, 0
    answer_only_loss = not args.train_on_inputs
    if answer_only_loss:
        logger.info(
            "Efficient response-only projection enabled: full-vocabulary "
            "logits are computed only for supervised answer/EOS positions"
        )
    else:
        logger.info(
            "train_on_inputs=True: using the compatibility full-sequence "
            "language-model projection"
        )
    log_every_steps = max(
        1, int(getattr(args, "log_every_steps", DEFAULT_LOG_EVERY_STEPS))
    )
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        train_batch_sampler.set_epoch(epoch)
        model.train()
        fusion.train()
        running_loss, optimizer_steps = None, 0
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(progress):
            outputs = forward_batch(
                model,
                batch,
                train_reps,
                user_token_id,
                args.embedding_control,
                fusion,
                zero_token_id,
                one_token_id,
                answer_only_loss,
            )
            loss = outputs["loss"]
            (loss / accumulation_steps).backward()
            detached_loss = loss.detach().float()
            running_loss = (
                detached_loss
                if running_loss is None
                else running_loss + detached_loss
            )
            should_step = (
                (step + 1) % accumulation_steps == 0
                or step + 1 == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, args.max_grad_norm
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            if step % log_every_steps == 0 or step + 1 == len(train_loader):
                progress.set_postfix(loss=f"{detached_loss.item():.4f}")

        train_loss = (
            float(running_loss.item()) / max(len(train_loader), 1)
            if running_loss is not None
            else 0.0
        )
        validation_metrics = evaluate_ranking(
            model,
            fusion,
            valid_loader,
            valid_reps,
            user_token_id,
            args.embedding_control,
            zero_token_id,
            one_token_id,
            args.ranking_ks,
            answer_only_loss,
        )
        valid_loss = validation_metrics["validation_loss"]
        selection_value = validation_metrics[selection_metric]
        ranking_log = ", ".join(
            f"{name}={value:.6f}"
            for name, value in validation_metrics.items()
            if name.startswith("hr_at_") or name.startswith("ndcg_at_")
        )
        logger.info(
            f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, "
            f"valid_loss={valid_loss:.6f}, {ranking_log}, "
            f"mrr={validation_metrics['mrr']:.6f}, "
            f"optimizer_steps={optimizer_steps}"
        )
        if selection_value > best_selection_value:
            best_selection_value, patience_counter = selection_value, 0
            output_dir = paths["output"]
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            metrics = {
                "experiment": "direct_step1_domain_finetune",
                "selection_metric": selection_metric,
                "best_selection_value": best_selection_value,
                "validation_metrics": validation_metrics,
                "epoch": epoch + 1,
                "sampling_method": args.method,
                "initial_step1_adapter": str(paths["step1_adapter"]),
                "uses_generalized_user_embedding": False,
                "seed": args.seed,
                "control_seed": args.control_seed,
                "validation_sampling_seed": args.validation_sampling_seed,
                "validation_user_ids_path": str(paths["valid_user_ids"]),
                "train_user_reps_path": (
                    str(paths["train_reps"])
                    if args.embedding_control in VECTOR_CONTROLS
                    else None
                ),
                "valid_user_reps_path": (
                    str(paths["valid_reps"])
                    if args.embedding_control in VECTOR_CONTROLS
                    else None
                ),
            }
            (output_dir / "best_metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(f"Saved new best model to {output_dir}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(
                    f"Early stopping; best {selection_metric}="
                    f"{best_selection_value:.6f}"
                )
                break


if __name__ == "__main__":
    train(parse())
