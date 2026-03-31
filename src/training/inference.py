"""
Run inference with the fine-tuned LoRA adapter.

Usage:
    uv run python src/training/inference.py "Vilken värmepump passar för ett 150kvm hus?"
"""

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "./models/varmepump-adapter"


def generate(prompt: str, max_new_tokens: int = 300) -> str:
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        device_map={"": device},
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    formatted = f"### Fråga\n{prompt}\n\n### Svar\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Return only the generated answer part
    if "### Svar\n" in result:
        return result.split("### Svar\n", 1)[1]
    return result


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Vilken värmepump passar för ett hus på 150 kvm?"
    print(f"Fråga: {question}\n")
    answer = generate(question)
    print(f"Svar: {answer}")
