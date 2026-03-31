"""
Merge LoRA adapter into base model and export to GGUF for Ollama.

Usage:
    uv run python src/serving/export_gguf.py

Requires llama.cpp's convert script. Install:
    git clone https://github.com/ggerganov/llama.cpp
    cd llama.cpp && make
"""

import subprocess
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "./models/varmepump-adapter"
MERGED_PATH = "./models/varmepump-merged"
GGUF_PATH = "./models/varmepump.gguf"


def merge_and_export():
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print("Loading adapter...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    print("Merging adapter into base model...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {MERGED_PATH}...")
    Path(MERGED_PATH).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MERGED_PATH)
    tokenizer.save_pretrained(MERGED_PATH)

    print("\nMerged model saved. To convert to GGUF and use with Ollama:")
    print(f"""
    # 1. Convert to GGUF (requires llama.cpp):
    python llama.cpp/convert_hf_to_gguf.py {MERGED_PATH} --outfile {GGUF_PATH} --outtype q4_0

    # 2. Create Ollama model:
    ollama create varmepump -f src/serving/Modelfile

    # 3. Run it:
    ollama run varmepump "Vilken värmepump passar för ett 150kvm hus?"
    """)


if __name__ == "__main__":
    merge_and_export()
