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

## Example

> **Fråga:** Vilken värmepump passar för ett 150 kvm hus?
>
> **Svar:** _<!-- paste a real transcript from `ollama run varmepump` here -->_

<!-- The answer above is intentionally left for a real model run rather than
     fabricated. Generate it locally and paste it in. -->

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
