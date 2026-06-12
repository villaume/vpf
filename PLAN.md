# vpf — status & roadmap

## Where this is (honest)

The full pipeline works end to end: scrape värmepumpsforum → process to
instruction data → QLoRA fine-tune Gemma 4 E4B on a Modal A100 → serve
(GGUF/Ollama, or inference back on Modal). Both training and inference run on
Modal; local bf16 inference works on Apple Silicon but is heavy.

The fine-tune went through three rounds:

- **v1** learned real Swedish heat-pump expertise (sizing in kW, COP vs
  framledningstemperatur, defrost diagnostics) but *role-played a forum thread* —
  usernames, `---` separators, quoted replies, English drift. Cause: the data
  pipeline concatenated multiple posts (with author prefixes) into each answer.
- **v2** trained on single-voice data (`process.py` now takes one clean answer per
  thread, no usernames, quotes stripped). The forum role-play disappeared and it
  stayed in Swedish — but the "longest post = answer" heuristic sometimes surfaced
  the asker's own question instead of an answer.
- **v3** added answer-selection (skip question-shaped posts) + sign-off stripping +
  an inference stop-sequence. Some answers are now genuinely expert (COP/SCOP
  reasoning, dimensioning); others are still experience-shares rather than crisp
  advice.

**The ceiling (the real finding):** fine-tuning on *raw forum posts* produces a
model that speaks in the forum's voice — experiential, hedged, occasionally
anecdotal. That is faithful to the data, not a training bug, and more epochs or
better post-selection won't escape it. Getting a crisp *advisor* requires changing
the **data**, not the training — see "Next version" below.

## Known limitations
- Captures the forum's *voice* well; answers aren't always crisp, direct advice.
- **No quantitative eval** — quality is judged by reading answers, not a metric. Honest gap.
- "Best answer = longest declarative post" is still a heuristic; it improves on
  longest-overall but doesn't guarantee the *best* answer.
- Can't train on a 32 GB Mac (float32 MPS won't fit); Modal is the compute path.

## Next version: distill threads into clean Q&A

The way past the forum-voice ceiling is to change what we fine-tune on. Instead of
raw posts, **rewrite each thread into one clean question→answer pair** with a strong
model, then fine-tune on *that*:

1. For each thread, prompt a capable model (e.g. a cloud tier) to extract the actual
   advice and emit a single, direct answer — dropping persona, sign-offs, and
   digressions.
2. Grade/filter the distilled pairs: keep only threads that contain a real answer;
   discard pure chatter.
3. Fine-tune Gemma 4 on the distilled Q&A.

This is the same teacher→student distillation idea as the
[localmaxxing](https://github.com/villaume/localmaxxing) project, applied to a domain
corpus: the raw fine-tune captures the *voice*; distillation captures the *answers*.
It fixes the v3-style misfires at the source rather than patching them downstream.

## Other near-term steps
- **A small honest eval**: 15–20 held-out questions scored (LLM-judge or manual
  1–5) so quality is a number, not a vibe.
- **Ground the advisor in real data**: pair answers with the user's own consumption
  (heat demand, COP curves) so sizing/recommendations are specific, not generic —
  the vendor-neutral-advisor direction (see README).

## Stretch
- **Larger Gemma 4 (26B MoE) on Modal** — a bigger GPU for a stronger model;
  cheaper and simpler than wrestling it onto a Mac.
- **Serve via vLLM or SGLang on Modal** once they support the `gemma4`
  architecture (until then, GGUF via Ollama/llama.cpp is the only path).
- **Run a large Gemma 4 locally** — the original experiments below (Ollama
  Q4/Q3 of the 26B MoE, SSD weight-streaming). Exploratory, lowest priority.

## Appendix: experiments for running a larger Gemma 4 locally

Original notes for this file — running Gemma 4 26B/31B on a 24 GB Mac via
quantisation and SSD weight-streaming. Kept for reference.

Hardware constraints:
- 24GB unified memory (~19-21GB usable)
- Apple Silicon SSD (~7GB/s sequential read)
- Metal GPU (shared memory bandwidth with CPU)

---

## Experiment 1: Baseline — Ollama Q4 Gemma 4 26B MoE

**Time: ~15 min**

The 26B-A4B MoE model only activates 3.8B parameters per token. At Q4_K_M quantization the full weights are ~17GB. This should barely fit in 24GB.

### Steps

1. Pull the quantized model:
   ```bash
   ollama pull gemma4:26b-it-q4_K_M
   ```

2. Run with full GPU offload:
   ```bash
   OLLAMA_NUM_GPU=99 ollama run gemma4:26b-it-q4_K_M "Vilken värmepump passar för ett hus på 150 kvm?"
   ```

3. Measure baseline metrics:
   - Tokens per second (shown in ollama output with `--verbose`)
   - Memory usage: `sudo powermetrics --samplers gpu_power -i 1000 -n 5`
   - Swap usage: `sysctl vm.swapusage`
   - Quality: ask 5 standard värmepump questions, save answers

4. Try Q3_K_M for comparison (~14GB, more headroom):
   ```bash
   ollama pull gemma4:26b-it-q3_K_M
   ```

### Success criteria
- Runs without heavy swapping
- >3 tokens/sec
- Coherent Swedish responses about heat pumps

### Record
| Quant | Model size | RAM used | tok/s | Swap | Quality (1-5) |
|-------|-----------|----------|-------|------|----------------|
| Q4_K_M | | | | | |
| Q3_K_M | | | | | |

---

## Experiment 2: mlx-flash — SSD Weight Streaming

**Time: ~30 min**

Stream model weights from SSD on demand instead of loading everything into RAM. Based on Apple's "LLM in a Flash" paper. The key insight: Apple Silicon's NVMe SSD can read fast enough to stream expert layers (~3.9MB each) in under 1ms.

### Steps

1. Install mlx-flash:
   ```bash
   pip install mlx-flash
   ```

2. Download the MLX-format Gemma 4 26B (or convert from HF):
   ```bash
   # Check if mlx-community has a pre-converted version
   huggingface-cli download mlx-community/gemma-4-26B-A4B-it-4bit
   ```

3. Run with SSD streaming — only keep active layers in RAM:
   ```bash
   # Consult mlx-flash docs for exact CLI
   mlx-flash serve --model mlx-community/gemma-4-26B-A4B-it-4bit --max-ram 8G
   ```

4. Test with the same 5 värmepump questions from Experiment 1.

5. Measure:
   - RAM usage (should be dramatically lower, ~6-9GB)
   - tok/s (may be slower due to SSD round-trips)
   - SSD read bandwidth: `iostat -d 1`

6. **Stretch:** Try Gemma 4 31B dense with streaming. This model is ~20GB at Q4 but with streaming only a fraction needs to be resident.

### Key questions
- What's the latency penalty vs. fully-in-RAM Experiment 1?
- How does macOS handle the SSD pressure — does it conflict with swap?
- Is there a sweet spot for `--max-ram` that balances speed vs. headroom?

### Record
| Model | max-ram | Disk size | RAM used | tok/s | Quality (1-5) |
|-------|---------|-----------|----------|-------|----------------|
| 26B MoE Q4 | 8G | | | | |
| 26B MoE Q4 | 12G | | | | |
| 31B dense Q4 | 8G | | | | |

---

## Experiment 3: SwiftLM — Zero-Copy MoE Streaming

**Time: ~30-45 min**

SwiftLM takes a different approach: zero-copy transfer from NVMe directly to Metal GPU command buffer, bypassing unified memory for the inactive experts. This avoids macOS Watchdog kernel panics that can happen with large models.

### Steps

1. Clone and build:
   ```bash
   git clone https://github.com/SharpAI/SwiftLM
   cd SwiftLM
   # Follow build instructions (Swift project, may need Xcode)
   ```

2. Download/convert model for SwiftLM format.

3. Start the server:
   ```bash
   # SwiftLM exposes an OpenAI-compatible API
   ./swiftlm serve --model gemma-4-26B-A4B-it --turbo-quant
   ```

4. Test via API:
   ```bash
   curl http://localhost:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "gemma4-26b", "messages": [{"role": "user", "content": "Vilken värmepump passar för 150kvm?"}]}'
   ```

5. Compare RAM, tok/s, and quality against Experiments 1 and 2.

6. **Bonus:** Enable TurboQuant KV cache compression (3-bit KV cache). This should allow much longer context windows — relevant for stuffing forum threads as RAG context.

### Key questions
- Does zero-copy actually prevent the swap storms seen in Experiment 1?
- How does TurboQuant KV cache affect output quality?
- Can we run 256K context with compressed KV cache on 24GB?

---

## Experiment 4: Layer-Variable Quantization ("Layer LOD")

**Time: ~1-2 hours**

The game-engine-inspired idea: not all layers contribute equally. Middle transformer layers can tolerate aggressive quantization (Q2) while early layers (embedding, first few attention blocks) and late layers (final attention + LM head) need higher fidelity (Q5/Q6).

This is the most novel experiment and where you could contribute original findings.

### Steps

1. Build llama.cpp from source (need latest Gemma 4 support):
   ```bash
   git clone https://github.com/ggml-org/llama.cpp
   cd llama.cpp && cmake -B build && cmake --build build
   ```

2. Generate an importance matrix by running a calibration dataset through the model. Use your värmepump forum data as the calibration set (domain-specific importance!):
   ```bash
   ./build/bin/llama-imatrix \
     -m gemma-4-26B-A4B.gguf \
     -f data/processed/conversations.jsonl \
     -o imatrix-vpf.dat
   ```

3. Quantize with the importance matrix:
   ```bash
   # Standard uniform quantization
   ./build/bin/llama-quantize gemma-4-26B-A4B-f16.gguf gemma-4-26B-Q3_K_M.gguf Q3_K_M

   # With importance matrix (layer-aware)
   ./build/bin/llama-quantize --imatrix imatrix-vpf.dat \
     gemma-4-26B-A4B-f16.gguf gemma-4-26B-IQ3_M.gguf IQ3_M
   ```

4. Compare IQ (importance-aware) quants against uniform quants:
   - IQ2_M (~10GB) vs Q3_K_M (~14GB) vs Q4_K_M (~17GB)
   - Measure perplexity on held-out värmepump data
   - Measure tok/s and RAM usage

5. **Advanced:** Manually create a mixed-quant GGUF:
   - Layers 0-3: Q6_K (high fidelity input processing)
   - Layers 4-25: IQ2_M (aggressive compression)
   - Layers 26-31: Q5_K (high fidelity output)
   - This requires editing the quantization script or using `gguf-py` to build a custom tensor map

### Key questions
- How much quality do you lose going from Q4 to IQ2 with importance matrix?
- Does domain-specific calibration (värmepump data) actually help vs. generic calibration?
- What's the smallest quantization that still gives usable Swedish heat pump answers?

### Record
| Quant | Calibration | Model size | RAM | tok/s | Perplexity | Quality (1-5) |
|-------|-------------|-----------|-----|-------|------------|----------------|
| Q4_K_M | none | | | | | |
| Q3_K_M | none | | | | | |
| IQ3_M | generic | | | | | |
| IQ3_M | värmepump | | | | | |
| IQ2_M | värmepump | | | | | |

---

## Experiment 5: RAG vs. Fine-Tune Showdown

**Time: ~1 hour**

With a larger model running locally, compare two strategies using the same värmepump forum data:

### A. Fine-tuned E4B (what you already have)
- Your LoRA-adapted Gemma 4 E4B from the training pipeline
- Small model, baked-in knowledge, fast inference

### B. RAG with 26B (no fine-tuning)
- Embed all forum posts with a local embedding model
- Retrieve top-k relevant threads for each question
- Stuff them into Gemma 4 26B's 256K context window

### Steps

1. Set up a simple embedding + retrieval pipeline:
   ```bash
   pip install chromadb sentence-transformers
   ```

2. Index forum data:
   ```python
   # Embed all posts, store in ChromaDB
   # Query: retrieve top 10 most relevant threads
   # Stuff into prompt as context
   ```

3. Create a standard eval set: 20 questions about heat pumps with known good answers from the forum.

4. Run both approaches against the eval set. Rate each answer 1-5 for:
   - Relevance (does it answer the question?)
   - Accuracy (is the technical info correct?)
   - Fluency (natural Swedish?)

5. **Hybrid:** Fine-tune the 26B with LoRA using mlx-flash for memory, then add RAG on top. This is the "have your cake and eat it too" approach.

---

## Standard Eval Questions

Use these across all experiments for consistent comparison:

1. "Vilken värmepump passar för ett hus på 150 kvm?"
2. "Vad kostar det att installera bergvärme?"
3. "Luft-luft eller luft-vatten, vilken är bäst?"
4. "Hur ofta behöver man serva en värmepump?"
5. "Kan man installera värmepump själv?"
6. "Vilken COP bör man förvänta sig av en bergvärmepump?"
7. "Hur djupt behöver man borra för bergvärme?"
8. "Fungerar luftvärmepump bra i norra Sverige?"
9. "Nibe eller Thermia, vilken tillverkare är bäst?"
10. "Hur mycket el sparar man med värmepump jämfört med direktel?"

---

## Order of Operations

```
Experiment 1 (baseline)
    |
    +---> Experiment 2 (mlx-flash) --+
    |                                |
    +---> Experiment 3 (SwiftLM) ----+--> Compare streaming approaches
    |
    +---> Experiment 4 (Layer LOD) -----> Can combine with 2 or 3
    |
    +---> Experiment 5 (RAG vs fine-tune) --> Final showdown
```

Experiments 1-3 can be done in a single afternoon. Experiment 4 takes more tinkering. Experiment 5 ties everything together.
