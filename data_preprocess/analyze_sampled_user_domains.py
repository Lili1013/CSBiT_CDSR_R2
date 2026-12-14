"""Inspect domain composition in the sampled Step-1 prompt files.

Domain IDs describe item interactions rather than users.  This script reports
which domains occur in each selected user's sampled history, how many users
each domain covers, the domain combinations per user, and the domains of the
positive and negative candidate items.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path


# Modify these defaults directly when needed.
PREPARED_DIR = Path("/data/lwang9/CSBiT_CDSR_R2/datasets/general")
PROMPT_ROOT = PREPARED_DIR / "step1_prompts"
PROMPT_NAME = "train_prompt_sampled_20000_users.json"
OUTPUT_PATH = PREPARED_DIR / "sampled_user_domain_summary.json"

METHODS = [
    "original",
    "cluster",
    "cluster_top",
    "recency",
    "random",
    "popularity",
    "popularity_top",
]

HISTORY_CANDIDATE_SEPARATOR = re.compile(
    r"\.\s*Candidate item:\s*", flags=re.IGNORECASE
)
DOMAIN_PATTERN = re.compile(
    r"Domain ID:\s*([^,;.]+)", flags=re.IGNORECASE
)


def load_json_array(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return records


def parse_domains(input_text: str) -> tuple[list[str], str]:
    """Return history domain IDs and the candidate domain ID."""
    parts = HISTORY_CANDIDATE_SEPARATOR.split(str(input_text), maxsplit=1)
    if len(parts) != 2:
        raise ValueError(
            "Cannot locate '. Candidate item:' in prompt prefix: "
            f"{str(input_text)[:200]!r}"
        )

    history_text, candidate_text = parts
    history_domains = [
        match.strip() for match in DOMAIN_PATTERN.findall(history_text)
    ]
    candidate_domains = [
        match.strip() for match in DOMAIN_PATTERN.findall(candidate_text)
    ]
    if not history_domains:
        raise ValueError(
            "No history Domain ID was found in prompt prefix: "
            f"{str(input_text)[:200]!r}"
        )
    if len(candidate_domains) != 1:
        raise ValueError(
            "Expected exactly one candidate Domain ID, received "
            f"{candidate_domains}"
        )
    return history_domains, candidate_domains[0]


def sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return {
        key: int(counter[key])
        for key in sorted(counter, key=lambda value: (str(value)))
    }


def analyze_method(method: str) -> dict:
    path = PROMPT_ROOT / method / PROMPT_NAME
    records = load_json_array(path)

    positive_by_user: dict[str, dict] = {}
    negative_candidate_domains: Counter[str] = Counter()
    record_counts_by_user: Counter[str] = Counter()

    for index, record in enumerate(records):
        missing = {"user", "Input", "Output"} - set(record)
        if missing:
            raise ValueError(
                f"{path}: record {index} lacks fields {sorted(missing)}"
            )

        user_id = str(record["user"])
        label = str(record["Output"])
        history_domains, candidate_domain = parse_domains(record["Input"])
        record_counts_by_user[user_id] += 1

        if label == "1":
            if user_id in positive_by_user:
                raise ValueError(
                    f"{path}: user {user_id} has more than one positive record"
                )
            positive_by_user[user_id] = {
                "history_domains": history_domains,
                "positive_candidate_domain": candidate_domain,
            }
        elif label == "0":
            negative_candidate_domains[candidate_domain] += 1
        else:
            raise ValueError(
                f"{path}: record {index} has invalid label {label!r}"
            )

    users = set(record_counts_by_user)
    missing_positive = users - set(positive_by_user)
    if missing_positive:
        raise ValueError(
            f"{path}: users without a positive record: "
            f"{sorted(missing_positive)[:10]}"
        )

    history_interactions: Counter[str] = Counter()
    history_users: Counter[str] = Counter()
    domain_combinations: Counter[str] = Counter()
    positive_candidate_domains: Counter[str] = Counter()
    multi_domain_users = 0

    for information in positive_by_user.values():
        domains = information["history_domains"]
        unique_domains = sorted(set(domains))
        history_interactions.update(domains)
        history_users.update(unique_domains)
        domain_combinations[" | ".join(unique_domains)] += 1
        positive_candidate_domains[
            information["positive_candidate_domain"]
        ] += 1
        if len(unique_domains) > 1:
            multi_domain_users += 1

    num_users = len(users)
    return {
        "method": method,
        "prompt_file": str(path),
        "num_prompt_records": len(records),
        "num_users": num_users,
        "records_per_user": sorted_counter(Counter(record_counts_by_user.values())),
        "num_single_domain_history_users": num_users - multi_domain_users,
        "num_multi_domain_history_users": multi_domain_users,
        "multi_domain_history_user_ratio": (
            multi_domain_users / num_users if num_users else 0.0
        ),
        "history_interaction_counts_by_domain": sorted_counter(
            history_interactions
        ),
        "history_user_counts_by_domain": sorted_counter(history_users),
        "history_domain_combination_user_counts": sorted_counter(
            domain_combinations
        ),
        "positive_candidate_counts_by_domain": sorted_counter(
            positive_candidate_domains
        ),
        "negative_candidate_counts_by_domain": sorted_counter(
            negative_candidate_domains
        ),
    }


def main() -> None:
    summaries = [analyze_method(method) for method in METHODS]
    result = {
        "note": (
            "domain_id belongs to an item interaction, not directly to a user; "
            "a user may therefore be counted in multiple domains"
        ),
        "prompt_name": PROMPT_NAME,
        "methods": summaries,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    for summary in summaries:
        print(f"\n[{summary['method']}]")
        print(f"users: {summary['num_users']}")
        print(
            "multi-domain history users: "
            f"{summary['num_multi_domain_history_users']} "
            f"({summary['multi_domain_history_user_ratio']:.2%})"
        )
        print(
            "history users by domain: "
            f"{summary['history_user_counts_by_domain']}"
        )
        print(
            "history interactions by domain: "
            f"{summary['history_interaction_counts_by_domain']}"
        )
        print(
            "positive targets by domain: "
            f"{summary['positive_candidate_counts_by_domain']}"
        )

    print(f"\nSaved detailed domain summary to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
