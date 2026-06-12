"""Run a curated set of Swedish heat-pump questions through the fine-tuned model
and print README-ready markdown — so the Examples section is a copy-paste away.

The questions span the model's intended competence: sizing, troubleshooting,
price-aware operation (load shifting), and efficiency (COP/SCOP).

Usage (after the adapter is trained and pulled into ./models/):
    uv run python -m src.training.examples            # print markdown to stdout
    uv run python -m src.training.examples > out.md   # or capture to a file
"""

from .inference import generate, load_model

QUESTIONS = [
    # sizing
    "Vilken värmepump passar för ett hus på 150 kvm i Mellansverige?",
    # troubleshooting
    "Min luft/vattenvärmepump isar igen på vintern och tappar effekt — vad kan jag göra?",
    # price-aware operation / load shifting (the Tibber-relevant one)
    "Lönar det sig att höja inomhustemperaturen när elen är billig och sänka när den är dyr?",
    # efficiency / COP
    "Vad är en bra SCOP för en bergvärmepump, och hur påverkar framledningstemperaturen verkningsgraden?",
]


def build_markdown(model, tokenizer) -> str:
    """Run every question and return a README-ready '## Examples' block."""
    out = ["## Examples", "", "Real Swedish Q&A from the fine-tuned model:", ""]
    for q in QUESTIONS:
        answer = generate(q, model, tokenizer, max_new_tokens=450).strip()
        lines = answer.splitlines() or [""]
        out.append(f"> **Fråga:** {q}")
        out.append(">")
        out.append(f"> **Svar:** {lines[0]}")
        out += [f"> {line}" for line in lines[1:]]  # keep multi-line answers quoted
        out.append("")
    return "\n".join(out)


def main() -> None:
    model, tokenizer = load_model()
    print(build_markdown(model, tokenizer))


if __name__ == "__main__":
    main()
