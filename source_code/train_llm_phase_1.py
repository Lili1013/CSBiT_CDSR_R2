"""Train the Step-1 binary preference model with 8-bit LoRA."""

from __future__ import annotations

import json
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import random
from pathlib import Path

import numpy as np
import torch
import transformers
from datasets import concatenate_datasets, load_dataset
from loguru import logger
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback

from para_parser_general import parse


# Directly change these defaults when needed.
DEFAULT_METHOD = "cluster"
DATA_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/datasets")
SAVE_ROOT = Path("/data/lwang9/CSBiT_CDSR_R2/save_paras")


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def prompt_prefix(input_text):
    return (
        "### Instruction: Predict whether the user will buy the candidate item based on user preferences. Output 1 if the user likes the item, or 0 if they dislike it."
        f"### Input: {input_text}"
        "### Output:"
    )


def load_prompt_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {path}")
    dataset = load_dataset("json", data_files=str(path))["train"]
    required = {"user", "Input", "Output"}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return dataset


def sample_complete_users(dataset, requested_rows, seed):
    """Sample users instead of breaking positive/negative pairs."""
    if requested_rows < 0 or requested_rows >= len(dataset):
        return dataset

    user_indices = {}
    for index, user_id in enumerate(dataset["user"]):
        user_indices.setdefault(str(user_id), []).append(index)

    users = sorted(user_indices)
    random.Random(seed).shuffle(users)
    selected = []
    for user_id in users:
        indices = user_indices[user_id]
        if selected and len(selected) + len(indices) > requested_rows:
            continue
        selected.extend(indices)
        if len(selected) >= requested_rows:
            break
    if not selected:
        raise ValueError("Sample size is too small to retain one complete user")
    return dataset.select(sorted(selected))


def validate_binary_data(dataset, name):
    labels = [str(value) for value in dataset["Output"]]
    invalid = sorted(set(labels) - {"0", "1"})
    if invalid:
        raise ValueError(f"{name} has invalid labels: {invalid[:20]}")
    counts = {label: labels.count(label) for label in ("0", "1")}
    logger.info(f"{name}: rows={len(dataset)}, label_counts={counts}")
    if min(counts.values()) == 0:
        raise ValueError(f"{name} must contain both labels")


def load_data(train_paths, validation_paths, train_sample, val_sample, seed,validation_sampling_seed):
    train_sets = []
    for path in train_paths:
        data = load_prompt_file(path).shuffle(seed=seed)
        train_sets.append(sample_complete_users(data, train_sample, seed))

    validation_sets = []
    for path in validation_paths:
        data = load_prompt_file(path)
        validation_sets.append(sample_complete_users(data, val_sample, validation_sampling_seed))

    train_data = concatenate_datasets(train_sets)
    validation_data = concatenate_datasets(validation_sets)
    validate_binary_data(train_data, "training data")
    validate_binary_data(validation_data, "validation data")
    return train_data, validation_data


def build_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        if tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def build_tokenize_function(tokenizer, cutoff_len):
    def tokenize_record(record):
        output = str(record["Output"])
        if output not in {"0", "1"}:
            raise ValueError(f"Output must be 0 or 1, got {output!r}")

        prefix_ids = tokenizer(
            prompt_prefix(str(record["Input"])),
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
        answer_ids = tokenizer(
            output,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        if not answer_ids:
            raise ValueError(f"No token produced for label {output}")

        suffix_ids = list(answer_ids)
        if tokenizer.eos_token_id is not None:
            suffix_ids.append(tokenizer.eos_token_id)
        if len(suffix_ids) >= cutoff_len:
            raise ValueError("cutoff_len cannot accommodate the answer")

        prefix_budget = cutoff_len - len(suffix_ids)
        if len(prefix_ids) > prefix_budget:
            if (
                tokenizer.bos_token_id is not None
                and prefix_ids[0] == tokenizer.bos_token_id
                and prefix_budget > 1
            ):
                prefix_ids = [prefix_ids[0]] + prefix_ids[-(prefix_budget - 1):]
            else:
                prefix_ids = prefix_ids[-prefix_budget:]

        input_ids = prefix_ids + suffix_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            # Only Output and EOS contribute to training loss.
            "labels": [-100] * len(prefix_ids) + suffix_ids,
        }

    return tokenize_record


def label_token_ids(tokenizer):
    result = []
    for label in ("0", "1"):
        ids = tokenizer(label, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"No token produced for label {label}")
        logger.info(f"Label {label!r} token IDs: {ids}")
        result.append(int(ids[0]))
    if result[0] == result[1]:
        raise ValueError("Labels 0 and 1 have the same first token")
    return result


def build_metrics(zero_id, one_id):
    two_ids = torch.tensor([zero_id, one_id])

    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        first_label_positions = labels.ne(-100).long().argmax(dim=1)
        rows = torch.arange(labels.size(0), device=labels.device)
        # Causal logits at p-1 predict label token at p.
        predict_positions = torch.clamp(first_label_positions - 1, min=0)
        next_token_logits = logits[rows, predict_positions]
        return next_token_logits.index_select(-1, two_ids.to(logits.device))

    def compute_metrics(eval_prediction):
        predictions, labels = eval_prediction
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)
        first_positions = (labels != -100).argmax(axis=1)
        true_ids = labels[np.arange(labels.shape[0]), first_positions]
        if not np.all(np.isin(true_ids, [zero_id, one_id])):
            raise ValueError("Unexpected first supervised token in validation labels")
        true_classes = (true_ids == one_id).astype(np.int64)
        predicted_classes = predictions.argmax(axis=-1)
        return {"accuracy": float((predicted_classes == true_classes).mean())}

    return preprocess_logits_for_metrics, compute_metrics


def train(
    base_model,
    train_paths,
    validation_paths,
    output_dir,
    train_sample,
    validation_sample,
    args,
):
    set_all_seeds(args.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1
    denominator = args.micro_batch_size * world_size
    if args.batch_size < denominator or args.batch_size % denominator != 0:
        raise ValueError(
            "batch_size must be divisible by micro_batch_size * WORLD_SIZE"
        )
    accumulation_steps = args.batch_size // denominator
    device_map = {"": int(os.environ.get("LOCAL_RANK", "0"))} if ddp else "auto"

    tokenizer = build_tokenizer(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=args.lora_target_modules,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    trainer_resume = None
    resume_path = getattr(args, "resume_from_checkpoint", None)
    if resume_path:
        resume_path = Path(resume_path)
        if (resume_path / "trainer_state.json").exists():
            trainer_resume = str(resume_path)
        else:
            adapter_path = resume_path / "adapter_model.safetensors"
            if not adapter_path.exists():
                raise FileNotFoundError(f"No checkpoint found in {resume_path}")
            result = set_peft_model_state_dict(model, load_file(adapter_path))
            logger.info(f"Loaded adapter-only checkpoint: {result}")

    model.print_trainable_parameters()
    train_data, validation_data = load_data(
        train_paths,
        validation_paths,
        train_sample,
        validation_sample,
        args.seed,
        args.validation_sampling_seed
    )
    tokenize_record = build_tokenize_function(tokenizer, args.cutoff_len)
    train_data = train_data.map(
        tokenize_record,
        remove_columns=train_data.column_names,
        desc="Tokenizing training data",
    )
    validation_data = validation_data.map(
        tokenize_record,
        remove_columns=validation_data.column_names,
        desc="Tokenizing validation data",
    )

    zero_id, one_id = label_token_ids(tokenizer)
    preprocess_logits, compute_metrics = build_metrics(zero_id, one_id)

    training_args = transformers.TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=20,
        fp16=True,
        optim="adamw_torch",
        logging_steps=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        group_by_length=args.group_by_length,
        ddp_find_unused_parameters=False if ddp else None,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
            return_tensors="pt",
        ),
        preprocess_logits_for_metrics=preprocess_logits,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
    trainer.train(resume_from_checkpoint=trainer_resume)
    metrics = trainer.evaluate()
    logger.info(f"Best validation metrics: {metrics}")

    best_dir = output_dir / "best_adapter"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    (output_dir / "final_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def fine_tune_item_pred_rank_cand_general(
    sample, train_n_samples, valid_n_samples, args
):
    method = getattr(args, "method", DEFAULT_METHOD)
    prompt_dir = DATA_ROOT / args.task / "step1_prompts" / method
    train_path = prompt_dir / "train_prompt_sampled_20000_users.json"
    validation_path = prompt_dir / "validation_prompt.json"

    train_sample = train_n_samples if sample else -1
    run_name = f"best_model_train_{train_n_samples}" if sample else "best_model"
    output_dir = SAVE_ROOT / args.task / method / f"seed_{args.seed}"/run_name
    logger.info(
        f"method={method}, train={train_path}, "
        f"validation={validation_path}, output={output_dir}"
    )
    train(
        base_model=args.base_model_path,
        train_paths=[train_path],
        validation_paths=[validation_path],
        output_dir=output_dir,
        train_sample=train_sample,
        validation_sample=valid_n_samples,
        args=args,
    )


if __name__ == "__main__":
    args = parse()
    fine_tune_item_pred_rank_cand_general(
        sample=False,
        train_n_samples=10000,
        valid_n_samples=1000,
        args=args,
    )
