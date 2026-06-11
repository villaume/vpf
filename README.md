# vpf — a Swedish heat-pump expert, fine-tuned

An end-to-end pipeline that turns a Swedish heat-pump forum into a small,
domain-specialised LLM you can run locally: **scrape → process → QLoRA
fine-tune → quantise → serve**. The result answers questions about
värmepumpar, uppvärmning, VVS and energisystem — in Swedish.

Built on Apple Silicon (no CUDA needed): QLoRA keeps a Gemma 4 fine-tune
under ~10 GB, and the final model serves through Ollama as a GGUF.

## Why

Heat pumps are one of the largest controllable loads in a Nordic home, and the
practical knowledge about sizing, installation and running them lives in forum
threads, not manuals. This project distils that procedural knowledge into a
model that gives concrete, Swedish-language advice — a domain expert small
enough to run on a laptop.

## Pipeline

```
varmepumpsforum.com
        │  src/scraper/scrape.py   — crawl boards → topics → posts (2s rate-limit, resumable)
        ▼
   data/raw/*.json
        │  src/processor/process.py — thread → {"### Fråga …\n### Svar …"} instruction pairs
        ▼                            (filter short/noisy posts, cap context length)
 data/processed/conversations.jsonl  — 14,364 Q&A conversations, ~20 forum boards
        │  src/training/train.py    — QLoRA (4-bit) fine-tune of Gemma 4 E4B on MPS
        ▼
  models/…-adapter                   — LoRA adapter
        │  src/serving/export_gguf.py
        ▼
   models/varmepump.gguf             — served via Ollama (src/serving/Modelfile)
```

## Stack

| Stage | Tooling |
|-------|---------|
| scrape | `requests` + `beautifulsoup4`, rate-limited & resumable |
| fine-tune | `google/gemma-4-E4B-it`, QLoRA 4-bit via `peft`, Apple Silicon (MPS) |
| serve | GGUF + Ollama, Swedish system prompt |

Gemma 4 E4B is a small MoE with strong Swedish support; the 4-bit QLoRA setup
fits comfortably in ~10 GB of unified memory. `train.py` monkey-patches
`Gemma4ClippableLinear` so PEFT recognises it as a LoRA-targetable `nn.Linear`.

> **Note:** Gemma 4 (`gemma4` architecture) is new enough that it isn't in a
> tagged `transformers` release yet — `pyproject.toml` pins `transformers` to a
> `main` commit that includes it, so `uv sync` builds transformers from git.

## Usage

```bash
uv sync

# 1. scrape the forum into data/raw/ (respectful: 2s/request, resumable)
uv run python -m src.scraper.scrape

# 2. build instruction pairs -> data/processed/conversations.jsonl
uv run python -m src.processor.process

# 3. QLoRA fine-tune Gemma 4 E4B (Apple Silicon)
uv run python -m src.training.train

# 4. try it
uv run python src/training/inference.py "Vilken värmepump passar för ett 150 kvm hus?"

# 5. export to GGUF + serve via Ollama
uv run python -m src.serving.export_gguf
ollama create varmepump -f src/serving/Modelfile
ollama run varmepump
```

## Training on Modal (cloud GPU)

QLoRA's 4-bit path needs bitsandbytes, which is CUDA-only — so the fine-tune
can't run on Apple Silicon (MPS falls back to float32, and a multimodal Gemma 4
won't fit in 32 GB). `src/training/modal_train.py` lifts the **unchanged**
`train.py` onto a [Modal](https://modal.com) A100 and runs it there; the trained
adapter lands on a Modal Volume and is pulled back to `models/`.

```bash
uv pip install modal
modal token new
modal secret create huggingface HF_TOKEN=hf_...   # token with Gemma access
modal run src/training/modal_train.py             # ~30–90 min on an A100-80GB
modal volume get vpf-adapter varmepump-gemma4-adapter ./models/
```

Nothing in `train.py` changes between laptop and cloud — Modal just supplies the
CUDA box, so the same code that falls back to float32 on MPS takes its real
4-bit QLoRA branch on the A100.

## Examples

Real Swedish Q&A from the fine-tuned model:

> **Fråga:** Vilken värmepump passar för ett 150 kvm hus?
>
> **Svar:** _<!-- paste real inference.py / `ollama run` output here -->_

<!-- Answers are left for real model runs rather than fabricated. Once the
     adapter is trained, run inference.py and paste a few representative
     question/answer pairs here. -->

## Data & ethics

The training data is **not redistributed** in this repository:

- The scraped forum content (`data/`) and any exported model weights are
  git-ignored. The forum posts are other people's writing and contain
  usernames and personal details, so they are not published here — you
  regenerate the corpus yourself by running the scraper.
- The scraper is deliberately polite: a 2-second delay between requests, a
  descriptive `User-Agent`, and resumable runs so a re-crawl doesn't re-hit
  pages it already has.
- Treat the resulting model as a personal/research artifact. A model
  fine-tuned on forum text can memorise and reproduce passages from it, so
  redistributing trained weights raises the same content/privacy questions as
  redistributing the data — don't.

In short: the **code** is the shareable artifact here; the data and weights stay
local. Respect varmepumpsforum.com's terms when you run the scraper.

## License

Code: MIT (see `LICENSE`). The forum data is not covered by this license and is
not included.
