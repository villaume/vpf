"""
Fine-tune Gemma 4 E4B on värmepumpsforum data using QLoRA + MPS (Apple Silicon).

Uses Gemma 4 E4B — a small MoE model with strong multilingual (Swedish) support.
QLoRA (4-bit) keeps memory under ~10GB.

Usage:
    uv run python -m src.training.train
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4


# Monkey-patch Gemma4ClippableLinear so PEFT recognizes it as nn.Linear
class _PatchedClippableLinear(nn.Linear):
    def __init__(self, config, in_features, out_features):
        nn.Linear.__init__(self, in_features, out_features, bias=False)
        self.use_clipped_linears = getattr(config, "use_clipped_linears", False)
        if self.use_clipped_linears:
            self.register_buffer("input_min", torch.tensor(-float("inf")))
            self.register_buffer("input_max", torch.tensor(float("inf")))
            self.register_buffer("output_min", torch.tensor(-float("inf")))
            self.register_buffer("output_max", torch.tensor(float("inf")))

    def forward(self, x):
        if self.use_clipped_linears:
            x = torch.clamp(x, self.input_min, self.input_max)
        out = nn.Linear.forward(self, x)
        if self.use_clipped_linears:
            out = torch.clamp(out, self.output_min, self.output_max)
        return out


modeling_gemma4.Gemma4ClippableLinear = _PatchedClippableLinear

from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model, TaskType  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

# Config
MODEL_ID = "google/gemma-4-E4B-it"
DATA_PATH = "./data/processed/conversations.jsonl"
OUTPUT_DIR = "./models/varmepump-gemma4-adapter"
MAX_LENGTH = 512

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


@dataclass
class GemmaCollator:
    """Custom data collator that adds mm_token_type_ids (required by Gemma 4)."""

    tokenizer: object

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "token_type_ids": [],
            "mm_token_type_ids": [],
            "labels": [],
        }
        for f in features:
            seq_len = len(f["input_ids"])
            pad_len = max_len - seq_len
            batch["input_ids"].append(f["input_ids"] + [pad_id] * pad_len)
            batch["attention_mask"].append([1] * seq_len + [0] * pad_len)
            batch["token_type_ids"].append([0] * max_len)
            batch["mm_token_type_ids"].append([0] * max_len)
            batch["labels"].append(f["input_ids"] + [-100] * pad_len)

        return {k: torch.tensor(v) for k, v in batch.items()}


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

    # Load tokenizer
    print(f"Loading model {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # QLoRA: 4-bit quantization (only works on CUDA; fall back to float32 on MPS)
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        # MPS: load in float32 (no bitsandbytes support)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            device_map={"": device},
        )

    # Apply LoRA — exclude vision/audio towers (text-only fine-tuning)
    print("Applying LoRA adapters...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        exclude_modules=["vision_tower", "multi_modal_projector", "audio_tower"],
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

    # Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=10,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=False,
        bf16=(device == "cuda"),
        dataloader_pin_memory=False,
        remove_unused_columns=False,  # keep mm_token_type_ids
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=GemmaCollator(tokenizer),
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
