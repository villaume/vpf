"""
Run inference with the Gemma 4 fine-tuned LoRA adapter.

Usage:
    uv run python src/training/inference.py "Vilken värmepump passar för ett 150kvm hus?"
"""

import sys

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4


# Same monkey-patch as training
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

from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL_ID = "google/gemma-4-E4B-it"
ADAPTER_PATH = "./models/varmepump-gemma4-adapter"


def load_model():
    """Load the base model + LoRA adapter once, to reuse across prompts."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,  # bf16 inference: ~half the memory of fp32, fits 32GB, faster
        device_map={"": device},
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer


def generate(prompt: str, model=None, tokenizer=None, max_new_tokens: int = 300) -> str:
    if model is None or tokenizer is None:
        model, tokenizer = load_model()
    device = next(model.parameters()).device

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
            # stop before the model fabricates a new thread turn / question block
            stop_strings=["### Fråga", "### Svar"],
            tokenizer=tokenizer,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Svar\n" in result:
        return result.split("### Svar\n", 1)[1]
    return result


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Vilken värmepump passar för ett hus på 150 kvm?"
    print(f"Fråga: {question}\n")
    answer = generate(question)
    print(f"Svar: {answer}")
