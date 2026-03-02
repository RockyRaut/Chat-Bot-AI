"""
GN AI — Train a causal LM on cleaned conversation pairs.
Run from project root: python scripts/train.py
Uses config/default.yaml (and env for paths).
"""
import os
import yaml
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

CHAT_TEMPLATE = "Human: {context}\nAssistant: {reply}"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    processed_dir = PROJECT_ROOT / data_cfg["processed_dir"]
    train_file = processed_dir / data_cfg["train_file"]
    val_file = processed_dir / data_cfg["val_file"]
    if not train_file.exists():
        raise FileNotFoundError(
            f"Train file not found: {train_file}. Run scripts/clean_data.py first."
        )

    model_name = os.environ.get("MODEL_NAME") or model_cfg["name"]
    max_length = model_cfg["max_length"]
    output_dir = Path(os.environ.get("MODEL_SAVE_DIR", train_cfg["output_dir"]))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_example(example):
        text = CHAT_TEMPLATE.format(
            context=example["context"],
            reply=example["reply"],
        )
        return {"text": text}

    data_files = {"train": str(train_file)}
    if val_file.exists():
        data_files["validation"] = str(val_file)
    dataset_dict = load_dataset("json", data_files=data_files)
    train_ds = dataset_dict["train"]
    val_ds = dataset_dict.get("validation")

    train_ds = train_ds.map(format_example, remove_columns=train_ds.column_names)

    def tokenize(examples):
        out = tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )
        out["labels"] = [[x if x != tokenizer.pad_token_id else -100 for x in seq] for seq in out["input_ids"]]
        return out

    tokenized = train_ds.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )
    if val_ds is not None:
        val_ds = val_ds.map(format_example, remove_columns=val_ds.column_names)
        tokenized_val = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    else:
        tokenized_val = None

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 8),
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
        logging_steps=train_cfg.get("logging_steps", 50),
        eval_strategy="steps" if tokenized_val else "no",
        eval_steps=train_cfg.get("eval_steps", 500),
        save_steps=train_cfg.get("save_steps", 500),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        load_best_model_at_end=bool(tokenized_val),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Model and tokenizer saved to {output_dir}")


if __name__ == "__main__":
    main()
