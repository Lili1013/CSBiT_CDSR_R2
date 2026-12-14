"""Prepare a strict cold-user Step-2 experiment without retraining Step 1.

The selected cold users:
  * are test users with at least RECENT_HISTORY_LENGTH interactions;
  * were not used by Step-1 training or validation;
  * are removed from Step-2 training and validation;
  * are evaluated with only their most recent interactions.

The script prepares data only. Step-2 must subsequently be retrained using
the generated train/valid prompts, and cold-user representations must be
re-extracted from the generated test prompts using the frozen Step-1 model.

Edit the configuration constants below and run this file directly.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence
import os

# ---------------------------------------------------------------------------
# Configuration: modify these values directly.
# ---------------------------------------------------------------------------
DATA_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/datasets")
TASK = "specific"
DATASET = "beauty"
# DATASET = os.environ.get("METHOD", "toys")

NUM_COLD_USERS = 1000
SELECTION_SEED = 2026
RECENT_HISTORY_LENGTH = 3
EXPECTED_TEST_NEGATIVES = 99

# Step-1 methods used the same sampled users. Therefore, one method's prompt
# files are sufficient to recover the shared Step-1 user cohort. Add any other
# Step-1 files that exposed users during training or checkpoint selection.
STEP1_REFERENCE_METHOD = "cluster"
STEP1_PROMPT_ROOT = DATA_ROOT / "general" / "step1_prompts"
STEP1_SEEN_USER_FILES = [
    STEP1_PROMPT_ROOT / STEP1_REFERENCE_METHOD / "train_prompt.json",
    STEP1_PROMPT_ROOT / STEP1_REFERENCE_METHOD / "validation_prompt.json",
]

DATA_DIR = DATA_ROOT / TASK / DATASET
STEP2_PROMPT_ROOT = DATA_DIR / "step2_prompts"

# The original sequence must be used to obtain the actual three most recent
# interactions. Taking the last three items from an already sampled sequence
# may not produce the three most recent original interactions.
REFERENCE_TEST_METHOD = "original"
REFERENCE_TEST_PROMPT_PATH = (
    STEP2_PROMPT_ROOT / REFERENCE_TEST_METHOD / "test_prompt.json"
)

# Used to ensure every selected cold user originally appeared in both Step-2
# train and validation data before being removed.
REFERENCE_STEP2_METHOD = "cluster"

# Existing methods are processed; missing method folders are reported and
# skipped. Add or remove names to match the experiments being trained.
# METHODS = [
#     "original",
#     "cluster",
#     "cluster_top",
#     "cluster_random",
#     "cluster_recency",
#     "recency",
#     "random",
#     "popularity",
#     "popularity_top",
# ]
METHODS = [
    "cluster"
]

# Output structure:
# step2_prompts/cold_user_shared/cold_user_ids_1000.json
# step2_prompts/<method>/cold_user/train_prompt.json
# step2_prompts/<method>/cold_user/valid_prompt.json
# step2_prompts/<method>/cold_user/test_prompt.json
SHARED_OUTPUT_DIR = STEP2_PROMPT_ROOT / "cold_user_shared"
COLD_USER_IDS_PATH = SHARED_OUTPUT_DIR / f"cold_user_ids_{NUM_COLD_USERS}.json"
SUMMARY_PATH = SHARED_OUTPUT_DIR / "cold_user_preparation_summary.json"


HISTORY_PREFIX = "The user has interacted with the following items: "
CANDIDATE_PATTERN = re.compile(r"\.\s*Candidate item:\s*", re.IGNORECASE)
ITEM_BOUNDARY_PATTERN = re.compile(r";\s*(?=item ID:)", re.IGNORECASE)


def read_json_or_jsonl(path: Path) -> list:
    """Read either a JSON array or a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        first_non_space = ""
        while True:
            char = handle.read(1)
            if not char:
                break
            if not char.isspace():
                first_non_space = char
                break
        handle.seek(0)
        if first_non_space in {"[", "{"}:
            payload = json.load(handle)
            if isinstance(payload, list):
                return payload
            if isinstance(payload, dict):
                # A plain user-id dictionary is also accepted.
                return [{"user": user_id} for user_id in payload]
            raise ValueError(f"Unsupported JSON payload in {path}")

        rows = []
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {error}"
                ) from error
        return rows


def write_json_array(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(list(records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def user_id_from_record(record: object, path: Path) -> str:
    if isinstance(record, dict):
        for key in ("user", "user_id", "userID"):
            if key in record:
                value = str(record[key]).strip()
                if value:
                    return value
    elif isinstance(record, (str, int)):
        value = str(record).strip()
        if value:
            return value
    raise ValueError(f"Cannot obtain a user ID from a record in {path}: {record}")


def load_user_ids(paths: Iterable[Path]) -> tuple[set[str], dict[str, int]]:
    users = set()
    counts = {}
    for path in paths:
        records = read_json_or_jsonl(path)
        file_users = {user_id_from_record(record, path) for record in records}
        users.update(file_users)
        counts[str(path)] = len(file_users)
    return users, counts


def group_by_user(records: Sequence[dict], source: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} in {source} is not a dictionary")
        grouped[user_id_from_record(record, source)].append(record)
    return dict(grouped)


def split_history_and_candidate(input_text: str, user_id: str) -> tuple[str, list[str], str]:
    """Return serialization prefix, chronological history items, candidate."""
    prefix_index = input_text.find(HISTORY_PREFIX)
    if prefix_index < 0:
        raise ValueError(
            f"Input for user {user_id} does not contain {HISTORY_PREFIX!r}"
        )

    history_start = prefix_index + len(HISTORY_PREFIX)
    before_history = input_text[:history_start]
    remainder = input_text[history_start:]
    matches = list(CANDIDATE_PATTERN.finditer(remainder))
    if not matches:
        raise ValueError(f"Input for user {user_id} has no Candidate item marker")
    marker = matches[-1]

    history_text = remainder[: marker.start()].strip().rstrip(".").strip()
    candidate_text = "Candidate item: " + remainder[marker.end() :].strip()
    history_items = [
        item.strip()
        for item in ITEM_BOUNDARY_PATTERN.split(history_text)
        if item.strip()
    ]
    if not history_items:
        raise ValueError(f"Input for user {user_id} contains an empty history")
    return before_history, history_items, candidate_text


def truncate_record(record: dict, recent_length: int) -> dict:
    user_id = str(record["user"])
    before_history, history_items, candidate_text = split_history_and_candidate(
        str(record["Input"]), user_id
    )
    if len(history_items) < recent_length:
        raise ValueError(
            f"User {user_id} has only {len(history_items)} history items; "
            f"required={recent_length}"
        )
    retained = history_items[-recent_length:]
    updated = dict(record)
    updated["Input"] = (
        before_history
        + "; ".join(retained)
        + ". "
        + candidate_text
    )
    return updated


def history_signature(record: dict) -> tuple[str, ...]:
    user_id = str(record["user"])
    _, history_items, _ = split_history_and_candidate(str(record["Input"]), user_id)
    return tuple(history_items)


def validate_test_user_records(user_id: str, records: Sequence[dict]) -> int:
    expected_records = 1 + EXPECTED_TEST_NEGATIVES
    if len(records) != expected_records:
        raise ValueError(
            f"Test user {user_id} has {len(records)} records; "
            f"expected={expected_records}"
        )

    labels = [str(record.get("Output", "")).strip() for record in records]
    label_counts = Counter(labels)
    if label_counts["1"] != 1 or label_counts["0"] != EXPECTED_TEST_NEGATIVES:
        raise ValueError(
            f"Test user {user_id} has labels {dict(label_counts)}; expected "
            f"one positive and {EXPECTED_TEST_NEGATIVES} negatives"
        )

    signatures = {history_signature(record) for record in records}
    if len(signatures) != 1:
        raise ValueError(
            f"Candidate records for test user {user_id} do not share one history"
        )
    return len(next(iter(signatures)))


def filter_out_users(records: Sequence[dict], excluded: set[str], source: Path) -> list[dict]:
    return [
        record
        for record in records
        if user_id_from_record(record, source) not in excluded
    ]


def select_cold_users(
    step1_seen_users: set[str],
    test_by_user: dict[str, list[dict]],
    step2_train_users: set[str],
    step2_valid_users: set[str],
) -> tuple[list[str], dict[str, int]]:
    history_lengths = {}
    invalid_candidate_users = 0
    for user_id, records in test_by_user.items():
        try:
            history_lengths[user_id] = validate_test_user_records(user_id, records)
        except ValueError:
            invalid_candidate_users += 1

    test_users = set(test_by_user)
    eligible = sorted(
        user_id
        for user_id, history_length in history_lengths.items()
        if history_length >= RECENT_HISTORY_LENGTH
        and user_id not in step1_seen_users
        and user_id in step2_train_users
        and user_id in step2_valid_users
    )
    if len(eligible) < NUM_COLD_USERS:
        raise ValueError(
            f"Only {len(eligible)} users satisfy all cold-user constraints, "
            f"but NUM_COLD_USERS={NUM_COLD_USERS}. Reduce NUM_COLD_USERS or "
            "revisit the Step-1 exposure files."
        )

    rng = random.Random(SELECTION_SEED)
    selected = sorted(rng.sample(eligible, NUM_COLD_USERS))
    diagnostics = {
        "num_reference_test_users": len(test_users),
        "num_step1_seen_test_users": len(test_users & step1_seen_users),
        "num_test_users_not_in_step2_train": len(test_users - step2_train_users),
        "num_test_users_not_in_step2_valid": len(test_users - step2_valid_users),
        "num_invalid_candidate_users": invalid_candidate_users,
        "num_users_with_sufficient_history": sum(
            length >= RECENT_HISTORY_LENGTH for length in history_lengths.values()
        ),
        "num_eligible_users": len(eligible),
        "num_selected_cold_users": len(selected),
        "selected_original_history_min": min(history_lengths[u] for u in selected),
        "selected_original_history_max": max(history_lengths[u] for u in selected),
        "selected_original_history_mean": sum(history_lengths[u] for u in selected)
        / len(selected),
    }
    return selected, diagnostics


def main() -> None:
    if NUM_COLD_USERS < 1:
        raise ValueError("NUM_COLD_USERS must be positive")
    if RECENT_HISTORY_LENGTH < 1:
        raise ValueError("RECENT_HISTORY_LENGTH must be positive")

    step1_seen_users, step1_file_counts = load_user_ids(STEP1_SEEN_USER_FILES)

    reference_train_path = (
        STEP2_PROMPT_ROOT / REFERENCE_STEP2_METHOD / "train_prompt.json"
    )
    reference_valid_path = (
        STEP2_PROMPT_ROOT / REFERENCE_STEP2_METHOD / "validation_prompt.json"
    )
    reference_train_records = read_json_or_jsonl(reference_train_path)
    reference_valid_records = read_json_or_jsonl(reference_valid_path)
    reference_test_records = read_json_or_jsonl(REFERENCE_TEST_PROMPT_PATH)

    step2_train_users = set(
        group_by_user(reference_train_records, reference_train_path)
    )
    step2_valid_users = set(
        group_by_user(reference_valid_records, reference_valid_path)
    )
    test_by_user = group_by_user(reference_test_records, REFERENCE_TEST_PROMPT_PATH)

    cold_users, selection_diagnostics = select_cold_users(
        step1_seen_users,
        test_by_user,
        step2_train_users,
        step2_valid_users,
    )
    cold_user_set = set(cold_users)

    # Build one shared cold test set from the original chronological histories.
    cold_test_records = []
    for user_id in cold_users:
        for record in test_by_user[user_id]:
            cold_test_records.append(
                truncate_record(record, RECENT_HISTORY_LENGTH)
            )

    expected_test_records = NUM_COLD_USERS * (1 + EXPECTED_TEST_NEGATIVES)
    if len(cold_test_records) != expected_test_records:
        raise AssertionError(
            f"Prepared {len(cold_test_records)} cold test records; "
            f"expected={expected_test_records}"
        )

    SHARED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    COLD_USER_IDS_PATH.write_text(
        json.dumps(cold_users, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shared_test_path = SHARED_OUTPUT_DIR / "test_prompt.json"
    write_json_array(shared_test_path, cold_test_records)

    method_summaries = {}
    processed_methods = []
    skipped_methods = []
    for method in METHODS:
        source_dir = STEP2_PROMPT_ROOT / method
        train_path = source_dir / "train_prompt.json"
        valid_path = source_dir / "validation_prompt.json"
        if not train_path.exists() or not valid_path.exists():
            skipped_methods.append(method)
            print(
                f"Skipping {method}: missing {train_path if not train_path.exists() else valid_path}"
            )
            continue

        train_records = read_json_or_jsonl(train_path)
        valid_records = read_json_or_jsonl(valid_path)
        filtered_train = filter_out_users(train_records, cold_user_set, train_path)
        filtered_valid = filter_out_users(valid_records, cold_user_set, valid_path)

        output_dir = source_dir / "cold_user"
        write_json_array(output_dir / "train_prompt.json", filtered_train)
        write_json_array(output_dir / "validation_prompt.json", filtered_valid)
        # Every method receives the same three-item cold-user test prompts.
        write_json_array(output_dir / "test_prompt.json", cold_test_records)

        remaining_train_users = set(
            group_by_user(filtered_train, output_dir / "train_prompt.json")
        )
        remaining_valid_users = set(
            group_by_user(filtered_valid, output_dir / "validation_prompt.json")
        )
        if remaining_train_users & cold_user_set:
            raise AssertionError(f"Cold users remain in {method} training data")
        if remaining_valid_users & cold_user_set:
            raise AssertionError(f"Cold users remain in {method} validation data")

        method_summaries[method] = {
            "source_train_records": len(train_records),
            "filtered_train_records": len(filtered_train),
            "removed_train_records": len(train_records) - len(filtered_train),
            "source_valid_records": len(valid_records),
            "filtered_valid_records": len(filtered_valid),
            "removed_valid_records": len(valid_records) - len(filtered_valid),
            "cold_test_records": len(cold_test_records),
            "output_dir": str(output_dir),
        }
        processed_methods.append(method)

    if not processed_methods:
        raise ValueError("No Step-2 methods were processed")

    summary = {
        "configuration": {
            "task": TASK,
            "dataset": DATASET,
            "num_cold_users": NUM_COLD_USERS,
            "selection_seed": SELECTION_SEED,
            "recent_history_length": RECENT_HISTORY_LENGTH,
            "expected_test_negatives": EXPECTED_TEST_NEGATIVES,
            "step1_reference_method": STEP1_REFERENCE_METHOD,
            "reference_test_method": REFERENCE_TEST_METHOD,
            "reference_step2_method": REFERENCE_STEP2_METHOD,
        },
        "step1_exposure": {
            "files": [str(path) for path in STEP1_SEEN_USER_FILES],
            "unique_users_per_file": step1_file_counts,
            "total_unique_seen_users": len(step1_seen_users),
        },
        "selection": selection_diagnostics,
        "selected_user_ids_path": str(COLD_USER_IDS_PATH),
        "shared_test_prompt_path": str(shared_test_path),
        "processed_methods": processed_methods,
        "skipped_methods": skipped_methods,
        "method_outputs": method_summaries,
        "next_steps": [
            "Retrain Step-2 using each method's cold_user/train_prompt.json and validation_prompt.json.",
            "Extract cold-user generalized representations from cold_user/test_prompt.json using the frozen Step-1 model.",
            "Evaluate the retrained Step-2 checkpoint on cold_user/test_prompt.json.",
        ],
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved cold-user IDs to: {COLD_USER_IDS_PATH}")
    print(f"Saved preparation summary to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
