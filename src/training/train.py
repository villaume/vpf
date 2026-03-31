"""
Fine-tune a small LLM on värmepumpsforum data using LoRA + MPS (Apple Silicon).

Inspired by github.com/francisbrero/llm-fine-tuning.
Uses TinyLlama 1.1B as base model — fits easily in 32GB with LoRA adapters.

Usage:
    uv run python -m src.training.train
"""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

# Config
MODEL_PATH = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_PATH = "./data/processed/conversations.jsonl"
OUTPUT_DIR = "./models/varmepump-adapter"
MAX_LENGTH = 512

# LoRA config — small rank keeps memory low
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05


def load_dataset_from_jsonl(path: str) -> Dataset:
    """Load JSONL dataset."""
    data = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            data.append({"text": item["text"]})
    return Dataset.from_list(data)


def tokenize(examples, tokenizer):
    """Tokenize with truncation."""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )


def main():
    # Detect device
    if torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon MPS acceleration")
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        print("Warning: No GPU detected, training will be slow")

    print(f"Device: {device}")

    # Load tokenizer and model
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,  # MPS needs float32
        trust_remote_code=True,
        device_map={"": device},
    )

    # Apply LoRA
    print("Applying LoRA adapters...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load and tokenize data
    print("Loading dataset...")
    dataset = load_dataset_from_jsonl(DATA_PATH)
    print(f"Dataset size: {len(dataset)} examples")

    # Split 90/10
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = split["train"].map(
        lambda x: tokenize(x, tokenizer), batched=True, remove_columns=["text"]
    )
    eval_ds = split["test"].map(
        lambda x: tokenize(x, tokenizer), batched=True, remove_columns=["text"]
    )

    # Training args — conservative for 32GB M2
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,  # effective batch = 16
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=10,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=False,  # MPS doesn't support fp16 training
        bf16=False,
        dataloader_pin_memory=False,  # required for MPS
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting training...")
    trainer.train()

    # Save adapter
    print(f"Saving adapter to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")


if __name__ == "__main__":
    main()
