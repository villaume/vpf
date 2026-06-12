"""Run the QLoRA fine-tune on a Modal GPU — unchanged training code, real CUDA.

`train.py` already has a working CUDA path (4-bit nf4 QLoRA via bitsandbytes);
it just can't run on Apple Silicon (MPS falls back to float32 and a multimodal
Gemma 4 won't fit in 32 GB). This is a lift-and-shift: mount the existing
`train.py` + data onto an A100 and run it as-is. The trained adapter lands on a
Modal Volume and is pulled back to ./models/.

Setup (one-time):
    uv pip install modal                       # or: pipx install modal
    modal token new                            # authenticate
    modal secret create huggingface HF_TOKEN=hf_...   # token w/ Gemma access

Run:
    modal run src/training/modal_train.py
Then fetch the adapter locally:
    modal volume get vpf-adapter varmepump-gemma4-adapter ./models/
"""

import modal

REPO = "https://github.com/huggingface/transformers.git"
TRANSFORMERS_COMMIT = "e524671628a524f0a330e2a7b448178219ad92e5"  # first release w/ gemma4

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # needed to pip-install transformers from a git commit
    .pip_install(
        "torch>=2.5",
        f"transformers @ git+{REPO}@{TRANSFORMERS_COMMIT}",
        "peft>=0.18.1",
        "datasets>=4.0",
        "accelerate>=1.0",
        "bitsandbytes>=0.45",  # 4-bit QLoRA — CUDA only, hence Modal
        "huggingface-hub>=0.27",
        "sentencepiece",
    )
    # Mount the unchanged training code + the local corpus (git-ignored).
    .add_local_dir("src", "/root/vpf/src")
    .add_local_file(
        "data/processed/conversations.jsonl",
        "/root/vpf/data/processed/conversations.jsonl",
    )
)

app = modal.App("vpf-train", image=image)

# Persist HF downloads between runs, and hold the trained adapter.
hf_cache = modal.Volume.from_name("vpf-hf-cache", create_if_missing=True)
adapter_vol = modal.Volume.from_name("vpf-adapter", create_if_missing=True)


@app.function(
    gpu="A100-80GB",
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/vpf/models": adapter_vol},
)
def train():
    import os
    import sys

    os.chdir("/root/vpf")
    sys.path.insert(0, "/root/vpf/src")

    # train.py detects CUDA automatically and saves to ./models/varmepump-gemma4-adapter,
    # which is the mounted Volume — so the adapter persists after the container exits.
    from training import train as train_module

    train_module.main()
    adapter_vol.commit()
    print("Adapter committed to the 'vpf-adapter' volume.")


@app.function(
    gpu="A100-40GB",
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/vpf/models": adapter_vol},
)
def examples() -> str:
    """Run the curated questions on the GPU (adapter from the Volume) and return
    README-ready markdown — no local download, no 32 GB squeeze."""
    import os
    import sys

    os.chdir("/root/vpf")  # so inference.ADAPTER_PATH "./models/..." hits the Volume
    sys.path.insert(0, "/root/vpf/src")
    from training.examples import build_markdown
    from training.inference import load_model

    model, tokenizer = load_model()
    return build_markdown(model, tokenizer)


@app.local_entrypoint()
def main():
    # spawn = fire-and-forget: the job runs fully server-side, so a dropped or
    # killed client (laptop sleep, Ctrl-C, closing the terminal) can't cancel it.
    # Pair with `modal run --detach` so the app persists after this returns.
    call = train.spawn()
    print(
        f"Training launched server-side (call {call.object_id}).\n"
        "It runs independently of this terminal — safe to close the laptop.\n"
        "Watch it on modal.com; when it's done, pull the adapter with:\n"
        "  modal volume get vpf-adapter varmepump-gemma4-adapter ./models/"
    )


@app.local_entrypoint()
def run_examples():
    # Verify on Modal: modal run src/training/modal_train.py::run_examples
    print(examples.remote())
