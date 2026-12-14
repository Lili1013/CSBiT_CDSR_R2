"""Evaluate either Step-2 or the ``w/o step-2`` ablation.

The script evaluates the standard general scenario and mirrors
train_step2.py exactly where it matters:
  * identical serialized prompt;
  * identical [UserEmb] replacement and fusion module;
  * identical embedding controls;
  * candidate score = logit("1") - logit("0");
  * one positive plus 99 negatives grouped by user.
  * durable per-candidate checkpoints with automatic resume.
  * checkpoint isolation and metadata validation.

In ``without_step2`` mode the domain-specific adapter, generalized user
vectors, and fusion module are not used.  The evaluator loads the Step-1
adapter trained on multi-domain data and serializes every test example with
the exact Step-1 prompt used during training.

Edit the configuration constants below and run this file directly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Select the physical GPU before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
# ---------------------------------------------------------------------------
# Configuration: modify these values directly.
# ---------------------------------------------------------------------------
BASE_MODEL_PATH = Path(
    "/data/lwang9/LLM_CDR/DeepSeek-R1-Distill-Llama-8B/"
)
DATA_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/datasets")
SAVE_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/save_paras")
#
TASK = "specific"
DATASET = "grocery"
SCENARIO = "general"
METHOD = "cluster"
SEED = 2026

# ``step2`` evaluates the ordinary domain-specific model.
# ``without_step2`` directly evaluates the Step-1 multi-domain model.
EVALUATION_VARIANT = "without_step2"  # one of: step2, without_step2
STEP1_TASK = "general"

# Must match the corresponding Step-2 training run.
EMBEDDING_CONTROL = "correct"
FUSION_METHOD = "norm"
CONTROL_SEED = 2026

EXPECTED_TEST_NEGATIVES = 99
RANKING_KS = [1, 3, 5, 10]
CUTOFF_LEN = 4000
EVAL_BATCH_SIZE = 4
LOAD_IN_8BIT = True

# Reuse the exact common token prefix of all candidates belonging to one user.
# This avoids recomputing the instruction, [UserEmb], and interaction history
# for every candidate. Set to False to run the original full-prompt evaluator.
USE_PREFIX_CACHE = True

# Incremental checkpointing. Candidate scores are appended after every batch;
# the file is flushed and fsynced every N batches. On restart, validated rows
# are loaded and already-scored records are skipped automatically.
RESUME_PARTIAL_RESULTS = True
CHECKPOINT_EVERY_BATCHES = 100

# -1 evaluates every test user. Set a positive value only for debugging.
MAX_TEST_USERS = -1
TEST_USER_SAMPLING_SEED = 2026

DATA_DIR = DATA_ROOT / TASK / DATASET
EXPERIMENT = f"{EMBEDDING_CONTROL}_{FUSION_METHOD}"
TEST_PROMPT_PATH = DATA_DIR / f"step2_prompts/{METHOD}/test_prompt.json"
TEST_USER_REPS_PATH = DATA_DIR / f"test_user_reps_{METHOD}.pt"
TRAIN_USER_REPS_PATH = DATA_DIR / f"train_user_reps_{METHOD}.pt"
STEP2_CHECKPOINT_PATH = (
    SAVE_ROOT
    / TASK
    / DATASET
    / METHOD
    / EXPERIMENT
    / f"seed_{SEED}"
    / "best_model"
)
STEP1_CHECKPOINT_PATH = (
    SAVE_ROOT / STEP1_TASK / METHOD / "best_model" / "best_adapter"
)
CHECKPOINT_PATH = (
    STEP1_CHECKPOINT_PATH
    if EVALUATION_VARIANT == "without_step2"
    else STEP2_CHECKPOINT_PATH
)
ACTIVE_EMBEDDING_CONTROL = (
    "no_step1"
    if EVALUATION_VARIANT == "without_step2"
    else EMBEDDING_CONTROL
)
RESULT_DIR = (
    SAVE_ROOT
    / TASK
    / DATASET
    / METHOD
    / "ablations"
    / EVALUATION_VARIANT
    / f"seed_{SEED}"
    / "test_results"
    if EVALUATION_VARIANT == "without_step2"
    else CHECKPOINT_PATH / "test_results"
)
PARTIAL_SCORES_PATH = RESULT_DIR / "test_candidate_scores.partial.jsonl"
PARTIAL_META_PATH = RESULT_DIR / "test_candidate_scores.partial.meta.json"


USER_TOKEN = "[UserEmb]"
VECTOR_CONTROLS = {"correct", "shuffled", "random", "mean"}
ALL_CONTROLS = VECTOR_CONTROLS | {"generic_token", "no_step1"}
CANDIDATE_ID_PATTERN = re.compile(r"Candidate item:\s*item ID:\s*([^,.;]+)")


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


def validate_checkpoint_metadata() -> None:
    """Ensure the selected checkpoint matches the general Step-2 run."""
    metadata_path = CHECKPOINT_PATH / "best_metrics.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Step-2 checkpoint metadata does not exist: {metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    expected = {
        "sampling_method": METHOD,
        "embedding_control": EMBEDDING_CONTROL,
        "fusion_method": FUSION_METHOD,
        "seed": SEED,
    }
    mismatches = []
    for key, expected_value in expected.items():
        actual_value = metadata.get(key)
        if actual_value != expected_value:
            mismatches.append(
                f"{key}: checkpoint={actual_value!r}, "
                f"configured={expected_value!r}"
            )
    if mismatches:
        raise ValueError(
            "The checkpoint does not match the requested general-scenario "
            f"configuration: {mismatches}"
        )


def load_user_representations(path: str | Path) -> dict[str, torch.Tensor]:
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

    result: dict[str, torch.Tensor] = {}
    dimension: int | None = None
    for user_id, value in raw.items():
        vector = torch.as_tensor(value, dtype=torch.float32).reshape(-1).contiguous()
        if dimension is None:
            dimension = vector.numel()
        elif vector.numel() != dimension:
            raise ValueError(
                f"Inconsistent representation dimension for user {user_id}: "
                f"{vector.numel()} versus {dimension}"
            )
        vector.requires_grad_(False)
        result[str(user_id)] = vector
    if not result:
        raise ValueError(f"No user representations found in {path}")
    logger.info(
        f"Loaded {len(result)} frozen vectors with dimension {dimension} "
        f"from {path}"
    )
    return result


def build_derangement(users: Sequence[str], seed: int) -> dict[str, str]:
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


def make_test_control_representations(
    control: str,
    test_base: dict[str, torch.Tensor] | None,
    train_base: dict[str, torch.Tensor] | None,
    control_seed: int,
) -> dict[str, torch.Tensor] | None:
    """Reproduce the requested Step-2 embedding-control condition."""
    if control in {"no_step1", "generic_token"}:
        return None
    if test_base is None:
        raise ValueError(f"{control} requires test user representations")
    if control == "correct":
        return test_base

    if control == "mean":
        if train_base is None:
            raise ValueError("mean control requires training representations")
        train_mean = torch.stack(list(train_base.values())).mean(dim=0)
        train_mean.requires_grad_(False)
        return {user: train_mean for user in test_base}

    if control == "random":
        dimension = next(iter(test_base.values())).numel()
        return {
            user: deterministic_random_vector(
                user, dimension, vector.norm().item(), control_seed
            )
            for user, vector in test_base.items()
        }

    if control == "shuffled":
        # When all LOO splits share users, this reproduces the same identity
        # mapping used during training. Otherwise, it remains a valid fixed
        # different-user control within the test split.
        mapping_users = (
            sorted(train_base)
            if train_base is not None and set(train_base) == set(test_base)
            else sorted(test_base)
        )
        mapping = build_derangement(mapping_users, control_seed)
        return {user: test_base[mapping[user]] for user in test_base}

    raise ValueError(f"Unsupported embedding control: {control}")


def generate_prompt_prefix(data_point: dict, embedding_control: str) -> str:
    """Use the exact serialization of the model being evaluated."""
    if EVALUATION_VARIANT == "without_step2":
        # Keep this byte-for-byte consistent with prompt_prefix() in
        # train_llm_phase_1.py.  In particular, do not insert [UserEmb].
        return (
            "### Instruction: Predict whether the user will buy the candidate "
            "item based on user preferences. Output 1 if the user likes the "
            "item, or 0 if they dislike it."
            f"### Input: {str(data_point['Input'])}"
            "### Output:"
        )

    # Ordinary Step-2 serialization.
    prefix = "The user has interacted with the following items: "
    _, found, inter_his_cand = str(data_point["Input"]).partition(prefix)
    if not found:
        raise ValueError(
            f"Input for user {data_point.get('user')} does not contain "
            f"the expected prefix {prefix!r}"
        )
    inter_his_cand = inter_his_cand.strip()
    if embedding_control != "no_step1":
        return (
            "### Instruction: Given the user’s general preferences and "
            "domain-specific interaction history. Predict whether the user "
            "will buy the candidate item based on user preferences. Output 1 "
            "if the user likes the item, or 0 if they dislike it."
            f"### Input: User general preferences: {USER_TOKEN}. "
            "Domain-specific interaction history: "
            f"{inter_his_cand}"
            "Output: "
        )
    return (
        "### Instruction: Given the domain-specific interaction history. "
        "Predict whether the user will buy the candidate item based on user "
        "preferences. Output 1 if the user likes the item, or 0 if they "
        "dislike it."
        "### Input: Domain-specific interaction history: "
        f"{inter_his_cand}"
        "Output: "
    )


def candidate_id_from_record(record: dict, fallback: str) -> str:
    match = CANDIDATE_ID_PATTERN.search(str(record.get("Input", "")))
    return match.group(1).strip() if match else fallback


def validate_test_records(records: Sequence[dict], expected_negatives: int) -> None:
    label_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for index, record in enumerate(records):
        missing = {"user", "Input", "Output"} - set(record)
        if missing:
            raise ValueError(
                f"Test record {index} lacks fields {sorted(missing)}"
            )
        label = str(record["Output"]).strip()
        if label not in {"0", "1"}:
            raise ValueError(f"Test record {index} has invalid label {label!r}")
        label_counts[str(record["user"])][int(label)] += 1

    errors = []
    for user_id, (negative_count, positive_count) in label_counts.items():
        if positive_count != 1 or (
            expected_negatives >= 0 and negative_count != expected_negatives
        ):
            errors.append(
                f"{user_id}: positives={positive_count}, negatives={negative_count}"
            )
            if len(errors) == 10:
                break
    if errors:
        raise ValueError(
            "Test prompts must contain exactly one positive and "
            f"{expected_negatives} negatives per user. Invalid examples: {errors}"
        )


def optionally_sample_complete_users(
    records: Sequence[dict], max_users: int, seed: int
) -> list[dict]:
    if max_users < 0:
        return list(records)
    users = sorted({str(record["user"]) for record in records})
    if max_users > len(users):
        raise ValueError(
            f"Requested {max_users} test users, but only {len(users)} exist"
        )
    selected = set(random.Random(seed).sample(users, max_users))
    return [record for record in records if str(record["user"]) in selected]


class Step2TestDataset(Dataset):
    """Tokenize prompts without appending the ground-truth answer token."""

    def __init__(
        self,
        records: Sequence[dict],
        tokenizer,
        user_token_id: int | None,
        cutoff_len: int,
        embedding_control: str,
        available_users: set[str] | None,
    ) -> None:
        self.examples: list[dict] = []
        uses_vectors = embedding_control in VECTOR_CONTROLS
        for index, record in enumerate(records):
            user_id = str(record["user"])
            if uses_vectors and (
                available_users is None or user_id not in available_users
            ):
                raise KeyError(
                    f"Test user {user_id} has no generalized representation"
                )
            label = str(record["Output"]).strip()
            if label not in {"0", "1"}:
                raise ValueError(
                    f"Test record {index} has invalid label {label!r}"
                )
            prompt_ids = tokenizer(
                generate_prompt_prefix(record, embedding_control),
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
            if len(prompt_ids) > cutoff_len:
                raise ValueError(
                    f"User {user_id} test prompt has {len(prompt_ids)} tokens, "
                    f"exceeding CUTOFF_LEN={cutoff_len}. Increase CUTOFF_LEN; "
                    "silent truncation is disabled."
                )

            expected_tokens = 0 if embedding_control == "no_step1" else 1
            actual_tokens = (
                prompt_ids.count(user_token_id)
                if user_token_id is not None
                else 0
            )
            if actual_tokens != expected_tokens:
                raise ValueError(
                    f"User {user_id} prompt contains {actual_tokens} "
                    f"{USER_TOKEN} tokens; expected {expected_tokens}"
                )
            self.examples.append(
                {
                    "record_index": index,
                    "user": user_id,
                    "candidate_id": candidate_id_from_record(
                        record, fallback=str(index)
                    ),
                    "input_ids": prompt_ids,
                    "attention_mask": [1] * len(prompt_ids),
                    "answer_position": len(prompt_ids),
                    "output_label": int(label),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch: Sequence[dict]) -> dict:
        max_length = max(len(item["input_ids"]) for item in batch)
        input_ids, masks, positions = [], [], []
        for item in batch:
            padding = max_length - len(item["input_ids"])
            input_ids.append([pad_token_id] * padding + item["input_ids"])
            masks.append([0] * padding + item["attention_mask"])
            positions.append(item["answer_position"] + padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "answer_positions": torch.tensor(positions, dtype=torch.long),
            "output_labels": torch.tensor(
                [item["output_label"] for item in batch], dtype=torch.long
            ),
            "user_ids": [item["user"] for item in batch],
            "candidate_ids": [item["candidate_id"] for item in batch],
            "record_indices": [item["record_index"] for item in batch],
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


def _file_identity(path: Path) -> dict:
    """Return lightweight identity data used to prevent invalid resumes."""
    if not path.is_file():
        return {"path": str(path.resolve()), "exists": False}
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "exists": True,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def evaluation_signature(num_records: int) -> tuple[str, dict]:
    """Fingerprint every setting that can change candidate scores."""
    adapter_path = CHECKPOINT_PATH / "adapter_model.safetensors"
    if not adapter_path.is_file():
        adapter_path = CHECKPOINT_PATH / "adapter_model.bin"
    payload = {
        "evaluation_variant": EVALUATION_VARIANT,
        "task": TASK,
        "dataset": DATASET,
        "scenario": SCENARIO,
        "method": METHOD,
        "seed": SEED,
        "embedding_control": ACTIVE_EMBEDDING_CONTROL,
        "fusion_method": (
            None if EVALUATION_VARIANT == "without_step2" else FUSION_METHOD
        ),
        "control_seed": CONTROL_SEED,
        "expected_test_negatives": EXPECTED_TEST_NEGATIVES,
        "cutoff_len": CUTOFF_LEN,
        "max_test_users": MAX_TEST_USERS,
        "test_user_sampling_seed": TEST_USER_SAMPLING_SEED,
        "use_prefix_cache": USE_PREFIX_CACHE,
        "num_records": num_records,
        "test_prompt": _file_identity(TEST_PROMPT_PATH),
        "test_user_reps": (
            _file_identity(TEST_USER_REPS_PATH)
            if ACTIVE_EMBEDDING_CONTROL in VECTOR_CONTROLS
            else None
        ),
        "adapter": _file_identity(adapter_path),
        "fusion": (
            None
            if EVALUATION_VARIANT == "without_step2"
            else _file_identity(CHECKPOINT_PATH / "user_embedding_fusion.pt")
        ),
        "prompt_template": (
            "step1_binary_preference"
            if EVALUATION_VARIANT == "without_step2"
            else "step2_domain_specific"
        ),
        "score": "logit('1') - logit('0')",
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest(), payload


class CandidateScoreCheckpoint:
    """Append candidate scores durably and restore them after interruption."""

    def __init__(self, examples: Sequence[dict]) -> None:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        self.expected = {
            int(example["record_index"]): example for example in examples
        }
        self.signature, signature_payload = evaluation_signature(len(examples))
        self.completed: dict[int, dict] = {}
        self.batch_count = 0

        if not RESUME_PARTIAL_RESULTS:
            PARTIAL_SCORES_PATH.unlink(missing_ok=True)
            PARTIAL_META_PATH.unlink(missing_ok=True)

        if PARTIAL_SCORES_PATH.is_file():
            if not PARTIAL_META_PATH.is_file():
                raise ValueError(
                    f"Found {PARTIAL_SCORES_PATH} without its metadata file "
                    f"{PARTIAL_META_PATH}; move or remove the partial file"
                )
            metadata = json.loads(PARTIAL_META_PATH.read_text(encoding="utf-8"))
            if metadata.get("signature") != self.signature:
                raise ValueError(
                    "The existing partial candidate scores were produced by "
                    "a different evaluation configuration. Move or remove "
                    f"{PARTIAL_SCORES_PATH} and {PARTIAL_META_PATH}."
                )
            self._load_existing_rows()
        else:
            metadata = {
                "signature": self.signature,
                "configuration": signature_payload,
            }
            temporary_path = PARTIAL_META_PATH.with_suffix(".json.tmp")
            temporary_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_path, PARTIAL_META_PATH)

        self.handle = PARTIAL_SCORES_PATH.open(
            "a", encoding="utf-8", buffering=1
        )
        logger.info(
            f"Resume checkpoint contains {len(self.completed)}/{len(self.expected)} "
            f"candidate scores: {PARTIAL_SCORES_PATH}"
        )

    def _validate_row(self, row: dict) -> tuple[int, dict]:
        record_index = int(row["record_index"])
        if record_index not in self.expected:
            raise ValueError(
                f"Partial score has unknown record_index={record_index}"
            )
        expected = self.expected[record_index]
        normalized = {
            "record_index": record_index,
            "user": str(row["user"]),
            "candidate_id": str(row["candidate_id"]),
            "score": float(row["score"]),
            "label": int(row["label"]),
        }
        if (
            normalized["user"] != str(expected["user"])
            or normalized["candidate_id"] != str(expected["candidate_id"])
            or normalized["label"] != int(expected["output_label"])
        ):
            raise ValueError(
                f"Partial score metadata disagrees with record {record_index}"
            )
        return record_index, normalized

    def _load_existing_rows(self) -> None:
        valid_rows = []
        with PARTIAL_SCORES_PATH.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                if line_number != len(lines):
                    raise ValueError(
                        f"Corrupt JSON at line {line_number} of "
                        f"{PARTIAL_SCORES_PATH}"
                    )
                logger.warning(
                    "Ignoring an incomplete final checkpoint line left by "
                    "the interrupted process"
                )
                break
            record_index, row = self._validate_row(raw)
            previous = self.completed.get(record_index)
            if previous is not None and previous != row:
                raise ValueError(
                    f"Conflicting duplicate score for record {record_index}"
                )
            if previous is None:
                self.completed[record_index] = row
                valid_rows.append(row)

        # Rewrite only when an incomplete last line or duplicate rows existed.
        if len(valid_rows) != len(lines):
            temporary_path = PARTIAL_SCORES_PATH.with_suffix(".jsonl.tmp")
            with temporary_path.open("w", encoding="utf-8") as handle:
                for row in valid_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(temporary_path, PARTIAL_SCORES_PATH)

    def append_batch(self, rows: Sequence[dict]) -> None:
        for raw in rows:
            record_index, row = self._validate_row(raw)
            previous = self.completed.get(record_index)
            if previous is not None:
                if previous != row:
                    raise ValueError(
                        f"Conflicting duplicate score for record {record_index}"
                    )
                continue
            self.handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.completed[record_index] = row

        self.batch_count += 1
        if self.batch_count % CHECKPOINT_EVERY_BATCHES == 0:
            self.flush()
            logger.info(
                f"Checkpointed {len(self.completed)}/{len(self.expected)} "
                "candidate scores"
            )

    def flush(self) -> None:
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def close(self) -> None:
        if not self.handle.closed:
            self.flush()
            self.handle.close()

    def as_user_candidates(self) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for record_index in sorted(self.completed):
            row = self.completed[record_index]
            grouped[row["user"]].append(
                {
                    "candidate_id": row["candidate_id"],
                    "score": row["score"],
                    "label": row["label"],
                }
            )
        return grouped


def prepare_input_embeddings(
    model,
    batch: dict,
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    embedding_control: str,
    fusion: UserEmbeddingFusion,
) -> torch.Tensor:
    embedding_layer = model.get_input_embeddings()
    device = embedding_layer.weight.device
    input_ids = batch["input_ids"].to(device)
    token_embeddings = embedding_layer(input_ids)
    if embedding_control == "no_step1":
        return token_embeddings
    if user_token_id is None:
        raise ValueError("user_token_id is required when [UserEmb] is present")
    user_mask = input_ids.eq(user_token_id)
    counts = user_mask.sum(dim=1)
    if not torch.all(counts.eq(1)):
        raise ValueError(
            "Every input must contain exactly one [UserEmb]; received "
            f"{counts.detach().cpu().tolist()}"
        )
    if embedding_control == "generic_token":
        return token_embeddings
    if representations is None:
        raise ValueError(f"{embedding_control} requires representations")
    user_vectors = torch.stack(
        [representations[str(user)] for user in batch["user_ids"]]
    ).to(device, dtype=torch.float32)
    if user_vectors.shape[-1] != token_embeddings.shape[-1]:
        raise ValueError(
            f"User-vector dimension {user_vectors.shape[-1]} does not match "
            f"model hidden size {token_embeddings.shape[-1]}"
        )
    fused = fusion(user_vectors).to(dtype=token_embeddings.dtype)
    return torch.where(
        user_mask.unsqueeze(-1), fused.unsqueeze(1), token_embeddings
    )


def load_model_tokenizer_and_fusion():
    if not CHECKPOINT_PATH.is_dir():
        raise FileNotFoundError(f"Best-model directory does not exist: {CHECKPOINT_PATH}")
    adapter_config = CHECKPOINT_PATH / "adapter_config.json"
    if not adapter_config.is_file():
        raise FileNotFoundError(f"LoRA adapter config is missing: {adapter_config}")

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    user_token_id: int | None = None
    if ACTIVE_EMBEDDING_CONTROL != "no_step1":
        user_token_id = tokenizer.convert_tokens_to_ids(USER_TOKEN)
        serialized = tokenizer(USER_TOKEN, add_special_tokens=False)["input_ids"]
        if serialized != [user_token_id] or user_token_id == tokenizer.unk_token_id:
            raise ValueError(
                f"Checkpoint tokenizer does not contain {USER_TOKEN} as one token"
            )

    model_kwargs = {"device_map": "auto"}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16
        if LOAD_IN_8BIT:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True
            )
    else:
        model_kwargs["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, **model_kwargs
    )

    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    if user_token_id is not None:
        with torch.no_grad():
            input_weight = model.get_input_embeddings().weight
            input_weight[user_token_id].copy_(
                input_weight[tokenizer.eos_token_id]
            )
            output_layer = model.get_output_embeddings()
            if output_layer is not None:
                output_layer.weight[user_token_id].copy_(
                    output_layer.weight[tokenizer.eos_token_id]
                )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = USE_PREFIX_CACHE
    model = PeftModel.from_pretrained(model, CHECKPOINT_PATH)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # The Step-1 model consumes the history and candidate directly.  A dummy
    # identity fusion object keeps the evaluator interface uniform, but it is
    # never applied because ACTIVE_EMBEDDING_CONTROL is ``no_step1``.
    if EVALUATION_VARIANT == "without_step2":
        hidden_size = int(model.config.hidden_size)
        fusion = UserEmbeddingFusion(
            "direct", hidden_size, hidden_size, reference_norm=1.0
        )
        fusion.to(model.get_input_embeddings().weight.device)
        fusion.eval()
        return model, tokenizer, fusion, None

    fusion_path = CHECKPOINT_PATH / "user_embedding_fusion.pt"
    if not fusion_path.is_file():
        raise FileNotFoundError(f"Fusion checkpoint is missing: {fusion_path}")
    try:
        fusion_payload = torch.load(
            fusion_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        fusion_payload = torch.load(fusion_path, map_location="cpu")
    saved_method = str(fusion_payload["method"])
    if saved_method != FUSION_METHOD:
        raise ValueError(
            f"Configured FUSION_METHOD={FUSION_METHOD!r}, but checkpoint "
            f"contains {saved_method!r}"
        )
    hidden_size = int(fusion_payload["hidden_size"])
    projection_dim = int(fusion_payload["projection_dim"])
    fusion = UserEmbeddingFusion(
        saved_method,
        hidden_size,
        projection_dim,
        reference_norm=1.0,
    )
    fusion.load_state_dict(fusion_payload["state_dict"], strict=True)
    fusion.to(model.get_input_embeddings().weight.device)
    fusion.eval()
    for parameter in fusion.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer, fusion, user_token_id


@torch.inference_mode()
def evaluate_full_prompts(
    model,
    fusion: UserEmbeddingFusion,
    dataloader: DataLoader,
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    zero_token_id: int,
    one_token_id: int,
    checkpoint: CandidateScoreCheckpoint,
) -> tuple[dict, list[dict]]:
    for batch in tqdm(dataloader, desc="test ranking"):
        input_embeddings = prepare_input_embeddings(
            model,
            batch,
            representations,
            user_token_id,
            ACTIVE_EMBEDDING_CONTROL,
            fusion,
        )
        device = input_embeddings.device
        outputs = model(
            inputs_embeds=input_embeddings,
            attention_mask=batch["attention_mask"].to(device),
            use_cache=False,
            return_dict=True,
        )
        positions = batch["answer_positions"].to(outputs.logits.device)
        rows = torch.arange(len(batch["user_ids"]), device=outputs.logits.device)
        next_logits = outputs.logits[rows, positions - 1]
        scores = (
            next_logits[:, one_token_id] - next_logits[:, zero_token_id]
        ).float().cpu().tolist()
        labels = batch["output_labels"].tolist()
        score_rows = []
        for record_index, user_id, candidate_id, score, label in zip(
            batch["record_indices"], batch["user_ids"],
            batch["candidate_ids"], scores, labels
        ):
            score_rows.append(
                {
                    "record_index": int(record_index),
                    "user": str(user_id),
                    "candidate_id": str(candidate_id),
                    "score": float(score),
                    "label": int(label),
                }
            )
        checkpoint.append_batch(score_rows)

    if len(checkpoint.completed) != len(checkpoint.expected):
        raise RuntimeError("Evaluation ended before every candidate was scored")
    return compute_ranking_metrics(checkpoint.as_user_candidates())


def common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
    """Return the exact longest common token prefix length."""
    if not sequences:
        return 0
    shortest = min(len(sequence) for sequence in sequences)
    for position in range(shortest):
        token = sequences[0][position]
        if any(sequence[position] != token for sequence in sequences[1:]):
            return position
    return shortest


def repeat_past_key_values(past_key_values, batch_size: int):
    """Repeat a one-example KV cache along its batch dimension.

    Recent Transformers versions may return a Cache object, while older
    versions return a tuple of per-layer key/value tensors. We temporarily
    convert a Cache object to legacy tensors for batch repetition, then convert
    the repeated tensors back to the original Cache type. Newer LLaMA code
    calls Cache.get_seq_length(), so returning the temporary tuple would fail.
    """
    if batch_size == 1:
        return past_key_values

    original_cache_type = None
    legacy_cache = past_key_values
    if hasattr(past_key_values, "to_legacy_cache"):
        original_cache_type = type(past_key_values)
        legacy_cache = past_key_values.to_legacy_cache()

    if not isinstance(legacy_cache, (tuple, list)):
        raise TypeError(
            "Unsupported past_key_values type for prefix caching: "
            f"{type(past_key_values)!r}"
        )

    repeated_layers = []
    for layer in legacy_cache:
        if not isinstance(layer, (tuple, list)):
            raise TypeError(
                "Each legacy cache layer must be a tuple/list, received "
                f"{type(layer)!r}"
            )
        repeated_layers.append(
            tuple(
                value.repeat_interleave(batch_size, dim=0)
                if torch.is_tensor(value)
                else value
                for value in layer
            )
        )
    repeated_legacy_cache = tuple(repeated_layers)

    # Transformers >= 4.43 expects a Cache instance in LLaMA.forward.
    if original_cache_type is not None:
        from_legacy_cache = getattr(
            original_cache_type, "from_legacy_cache", None
        )
        if from_legacy_cache is None:
            raise TypeError(
                f"Cache type {original_cache_type.__name__} provides "
                "to_legacy_cache() but not from_legacy_cache(); this "
                "Transformers version is unsupported by prefix caching"
            )
        return from_legacy_cache(repeated_legacy_cache)

    # Older Transformers versions still consume the legacy tuple directly.
    return repeated_legacy_cache


@torch.inference_mode()
def evaluate_with_prefix_cache(
    model,
    fusion: UserEmbeddingFusion,
    examples: Sequence[dict],
    representations: dict[str, torch.Tensor] | None,
    user_token_id: int | None,
    zero_token_id: int,
    one_token_id: int,
    pad_token_id: int,
    checkpoint: CandidateScoreCheckpoint,
) -> tuple[dict, list[dict]]:
    """Score candidates after computing each user's common prefix once."""
    grouped_examples: dict[str, list[dict]] = defaultdict(list)
    for example in examples:
        grouped_examples[str(example["user"])].append(example)

    embedding_layer = model.get_input_embeddings()
    input_device = embedding_layer.weight.device
    prefix_lengths: list[int] = []
    suffix_lengths: list[int] = []

    # Calculate statistics from the complete test set, not only from the
    # unfinished portion of a resumed run.
    prefix_length_by_user = {}
    for user_id, candidates in grouped_examples.items():
        token_sequences = [candidate["input_ids"] for candidate in candidates]
        prefix_length = common_prefix_length(token_sequences)
        prefix_length = min(
            prefix_length,
            min(len(sequence) for sequence in token_sequences) - 1,
        )
        if prefix_length <= 0:
            raise ValueError(
                f"User {user_id} candidates have no reusable token prefix"
            )
        prefix_length_by_user[user_id] = prefix_length
        prefix_lengths.append(prefix_length)
        suffix_lengths.extend(
            len(candidate["input_ids"]) - prefix_length
            for candidate in candidates
        )

    pending_users = [
        user_id
        for user_id in sorted(grouped_examples)
        if any(
            int(candidate["record_index"]) not in checkpoint.completed
            for candidate in grouped_examples[user_id]
        )
    ]

    progress = tqdm(pending_users, desc="test ranking (prefix cache)")
    for user_id in progress:
        all_candidates = grouped_examples[user_id]
        candidates = [
            candidate for candidate in all_candidates
            if int(candidate["record_index"]) not in checkpoint.completed
        ]
        prefix_length = prefix_length_by_user[user_id]
        token_sequences = [candidate["input_ids"] for candidate in all_candidates]

        prefix_ids = torch.tensor(
            [token_sequences[0][:prefix_length]],
            dtype=torch.long,
            device=input_device,
        )
        prefix_batch = {
            "input_ids": prefix_ids,
            "user_ids": [user_id],
        }
        prefix_embeddings = prepare_input_embeddings(
            model,
            prefix_batch,
            representations,
            user_token_id,
            ACTIVE_EMBEDDING_CONTROL,
            fusion,
        )
        prefix_mask = torch.ones(
            (1, prefix_length), dtype=torch.long, device=input_device
        )
        prefix_outputs = model(
            inputs_embeds=prefix_embeddings,
            attention_mask=prefix_mask,
            use_cache=True,
            return_dict=True,
        )
        if prefix_outputs.past_key_values is None:
            raise RuntimeError(
                "The model did not return past_key_values although use_cache=True"
            )
        prefix_cache = prefix_outputs.past_key_values
        for start in range(0, len(candidates), EVAL_BATCH_SIZE):
            chunk = candidates[start : start + EVAL_BATCH_SIZE]
            suffixes = [
                candidate["input_ids"][prefix_length:]
                for candidate in chunk
            ]
            if any(not suffix for suffix in suffixes):
                raise RuntimeError(
                    f"User {user_id} produced an empty candidate suffix"
                )
            max_suffix_length = max(len(suffix) for suffix in suffixes)
            # Right padding is safe here: logits are gathered at each suffix's
            # true final position, before any padding token.
            padded_suffixes = [
                suffix + [pad_token_id] * (max_suffix_length - len(suffix))
                for suffix in suffixes
            ]
            suffix_ids = torch.tensor(
                padded_suffixes, dtype=torch.long, device=input_device
            )
            suffix_embeddings = embedding_layer(suffix_ids)

            batch_size = len(chunk)
            suffix_mask = torch.zeros(
                (batch_size, max_suffix_length),
                dtype=torch.long,
                device=input_device,
            )
            for row, suffix in enumerate(suffixes):
                suffix_mask[row, : len(suffix)] = 1
            attention_mask = torch.cat(
                [
                    torch.ones(
                        (batch_size, prefix_length),
                        dtype=torch.long,
                        device=input_device,
                    ),
                    suffix_mask,
                ],
                dim=1,
            )

            outputs = model(
                inputs_embeds=suffix_embeddings,
                attention_mask=attention_mask,
                past_key_values=repeat_past_key_values(
                    prefix_cache, batch_size
                ),
                # True also makes recent Transformers versions normalize a
                # legacy tuple cache to their current Cache implementation.
                # The returned extended cache is discarded after scoring.
                use_cache=True,
                return_dict=True,
            )
            rows = torch.arange(batch_size, device=outputs.logits.device)
            final_positions = torch.tensor(
                [len(suffix) - 1 for suffix in suffixes],
                dtype=torch.long,
                device=outputs.logits.device,
            )
            next_logits = outputs.logits[rows, final_positions]
            scores = (
                next_logits[:, one_token_id] - next_logits[:, zero_token_id]
            ).float().cpu().tolist()

            score_rows = []
            for candidate, score in zip(chunk, scores):
                score_rows.append(
                    {
                        "record_index": int(candidate["record_index"]),
                        "user": user_id,
                        "candidate_id": str(candidate["candidate_id"]),
                        "score": float(score),
                        "label": int(candidate["output_label"]),
                    }
                )
            checkpoint.append_batch(score_rows)

        del prefix_outputs, prefix_cache, prefix_embeddings

    if len(checkpoint.completed) != len(checkpoint.expected):
        raise RuntimeError("Evaluation ended before every candidate was scored")
    metrics, user_results = compute_ranking_metrics(
        checkpoint.as_user_candidates()
    )
    metrics["prefix_cache_enabled"] = True
    metrics["mean_cached_prefix_tokens"] = float(np.mean(prefix_lengths))
    metrics["mean_candidate_suffix_tokens"] = float(np.mean(suffix_lengths))
    return metrics, user_results


def compute_ranking_metrics(
    user_candidates: Mapping[str, Sequence[dict]],
) -> tuple[dict, list[dict]]:
    ks = sorted(set(int(k) for k in RANKING_KS))
    if not ks or ks[0] < 1:
        raise ValueError(f"RANKING_KS must be positive: {RANKING_KS}")
    sums = {
        **{f"hr_at_{k}": 0.0 for k in ks},
        **{f"ndcg_at_{k}": 0.0 for k in ks},
        "mrr": 0.0,
    }
    user_results = []
    for user_id in sorted(user_candidates):
        candidates = user_candidates[user_id]
        positives = [item for item in candidates if item["label"] == 1]
        negatives = [item for item in candidates if item["label"] == 0]
        if len(positives) != 1:
            raise ValueError(f"User {user_id} has {len(positives)} positives")
        positive = positives[0]
        # Conservative deterministic tie policy, identical to validation.
        rank = 1 + sum(
            item["score"] >= positive["score"] for item in negatives
        )
        reciprocal_rank = 1.0 / rank
        sums["mrr"] += reciprocal_rank
        per_user = {
            "user": user_id,
            "positive_candidate_id": positive["candidate_id"],
            "positive_score": positive["score"],
            "rank": rank,
            "reciprocal_rank": reciprocal_rank,
        }
        for k in ks:
            hit = float(rank <= k)
            ndcg = 1.0 / math.log2(rank + 1) if rank <= k else 0.0
            sums[f"hr_at_{k}"] += hit
            sums[f"ndcg_at_{k}"] += ndcg
            per_user[f"hr_at_{k}"] = hit
            per_user[f"ndcg_at_{k}"] = ndcg
        user_results.append(per_user)

    num_users = len(user_results)
    if num_users == 0:
        raise ValueError("No test users were evaluated")
    ranks = [row["rank"] for row in user_results]
    metrics = {
        "num_users": num_users,
        "num_candidates": sum(len(items) for items in user_candidates.values()),
        "candidates_per_user": 1 + EXPECTED_TEST_NEGATIVES,
        "mean_positive_rank": float(sum(ranks) / num_users),
        "median_positive_rank": float(np.median(ranks)),
        **{name: value / num_users for name, value in sums.items()},
    }
    return metrics, user_results


def main() -> None:
    if EVALUATION_VARIANT not in {"step2", "without_step2"}:
        raise ValueError(
            "EVALUATION_VARIANT must be 'step2' or 'without_step2'"
        )
    if ACTIVE_EMBEDDING_CONTROL not in ALL_CONTROLS:
        raise ValueError(
            f"Unsupported embedding control={ACTIVE_EMBEDDING_CONTROL}"
        )
    if EVALUATION_VARIANT == "step2" and ACTIVE_EMBEDDING_CONTROL in {
        "generic_token", "no_step1"
    } and (
        FUSION_METHOD != "direct"
    ):
        raise ValueError(
            f"{ACTIVE_EMBEDDING_CONTROL} must use FUSION_METHOD='direct'"
        )
    if EVAL_BATCH_SIZE < 1:
        raise ValueError("EVAL_BATCH_SIZE must be positive")
    if CHECKPOINT_EVERY_BATCHES < 1:
        raise ValueError("CHECKPOINT_EVERY_BATCHES must be positive")
    set_seed(SEED)

    if EVALUATION_VARIANT == "step2":
        validate_checkpoint_metadata()
    all_records = load_json_array(TEST_PROMPT_PATH)
    validate_test_records(all_records, EXPECTED_TEST_NEGATIVES)
    test_records = optionally_sample_complete_users(
        all_records, MAX_TEST_USERS, TEST_USER_SAMPLING_SEED
    )
    # Validate again after optional user-level debugging sample.
    validate_test_records(test_records, EXPECTED_TEST_NEGATIVES)

    test_base = train_base = None
    if ACTIVE_EMBEDDING_CONTROL in VECTOR_CONTROLS:
        test_base = load_user_representations(TEST_USER_REPS_PATH)
        if ACTIVE_EMBEDDING_CONTROL in {"mean", "shuffled"}:
            train_base = load_user_representations(TRAIN_USER_REPS_PATH)
    test_representations = make_test_control_representations(
        ACTIVE_EMBEDDING_CONTROL, test_base, train_base, CONTROL_SEED
    )

    model, tokenizer, fusion, user_token_id = load_model_tokenizer_and_fusion()
    dataset = Step2TestDataset(
        test_records,
        tokenizer,
        user_token_id,
        CUTOFF_LEN,
        ACTIVE_EMBEDDING_CONTROL,
        set(test_representations) if test_representations is not None else None,
    )
    zero_ids = tokenizer("0", add_special_tokens=False)["input_ids"]
    one_ids = tokenizer("1", add_special_tokens=False)["input_ids"]
    if len(zero_ids) != 1 or len(one_ids) != 1:
        raise ValueError(f"0 and 1 must each be one token: {zero_ids}, {one_ids}")

    checkpoint = CandidateScoreCheckpoint(dataset.examples)
    initially_completed = len(checkpoint.completed)
    logger.info(
        f"Candidates already complete={initially_completed}; remaining="
        f"{len(dataset.examples) - initially_completed}"
    )

    logger.info(
        f"evaluation_variant={EVALUATION_VARIANT}, scenario={SCENARIO}, "
        f"checkpoint={CHECKPOINT_PATH}, "
        f"test_users="
        f"{len({str(row['user']) for row in test_records})}, "
        f"test_records={len(test_records)}, "
        f"control={ACTIVE_EMBEDDING_CONTROL}, "
        f"fusion="
        f"{None if EVALUATION_VARIANT == 'without_step2' else FUSION_METHOD}, "
        f"prefix_cache={USE_PREFIX_CACHE}"
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_start = time.perf_counter()

    try:
        if USE_PREFIX_CACHE:
            metrics, user_results = evaluate_with_prefix_cache(
                model,
                fusion,
                dataset.examples,
                test_representations,
                user_token_id,
                zero_ids[0],
                one_ids[0],
                tokenizer.pad_token_id,
                checkpoint,
            )
        else:
            pending_indices = [
                index for index, example in enumerate(dataset.examples)
                if int(example["record_index"]) not in checkpoint.completed
            ]
            pending_dataset = Subset(dataset, pending_indices)
            dataloader = DataLoader(
                pending_dataset,
                batch_size=EVAL_BATCH_SIZE,
                shuffle=False,
                collate_fn=make_collate_fn(tokenizer.pad_token_id),
                pin_memory=torch.cuda.is_available(),
            )
            metrics, user_results = evaluate_full_prompts(
                model,
                fusion,
                dataloader,
                test_representations,
                user_token_id,
                zero_ids[0],
                one_ids[0],
                checkpoint,
            )
            metrics["prefix_cache_enabled"] = False
    finally:
        checkpoint.close()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start
    newly_scored = len(checkpoint.completed) - initially_completed
    metrics["inference_seconds"] = float(inference_seconds)
    metrics["resumed_candidate_scores"] = initially_completed
    metrics["new_candidate_scores"] = newly_scored
    metrics["candidates_per_second_this_run"] = float(
        newly_scored / inference_seconds
    )

    result = {
        "task": TASK,
        "dataset": DATASET,
        "evaluation_variant": EVALUATION_VARIANT,
        "scenario": SCENARIO,
        "sampling_method": METHOD,
        "embedding_control": ACTIVE_EMBEDDING_CONTROL,
        "fusion_method": (
            None if EVALUATION_VARIANT == "without_step2" else FUSION_METHOD
        ),
        "seed": SEED,
        "control_seed": CONTROL_SEED,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "test_prompt_path": str(TEST_PROMPT_PATH),
        "test_user_reps_path": (
            str(TEST_USER_REPS_PATH)
            if ACTIVE_EMBEDDING_CONTROL in VECTOR_CONTROLS
            else None
        ),
        "candidate_score": "logit('1') - logit('0')",
        "tie_policy": "all tied negatives rank before the positive",
        "prefix_cache_enabled": USE_PREFIX_CACHE,
        "partial_candidate_scores_path": str(PARTIAL_SCORES_PATH),
        "resume_signature": checkpoint.signature,
        "inference_time_scope": (
            "unfinished candidate scoring in this invocation only; excludes "
            "model/tokenizer loading, prompt tokenization, and "
            "user-representation loading"
        ),
        "metrics": metrics,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULT_DIR / "test_metrics.json"
    details_path = RESULT_DIR / "test_user_ranks.jsonl"
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with details_path.open("w", encoding="utf-8") as handle:
        for row in user_results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Test results:")
    for name, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {name}: {value:.6f}")
        else:
            logger.info(f"  {name}: {value}")
    logger.info(f"Saved aggregate metrics to {metrics_path}")
    logger.info(f"Saved per-user ranks to {details_path}")

if __name__ == "__main__":
    main()
