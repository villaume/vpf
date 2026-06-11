"""Run a curated set of Swedish heat-pump questions through the fine-tuned model
and print README-ready markdown — so the Examples section is a copy-paste away.

The questions span the model's intended competence: sizing, troubleshooting,
price-aware operation (load shifting), and efficiency (COP/SCOP).

Usage (after the adapter is trained and pulled into ./models/):
    uv run python -m src.training.examples            # print markdown to stdout
    uv run python -m src.training.examples > out.md   # or capture to a file
"""

from training.inference import generate, load_model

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


def main() -> None:
    model, tokenizer = load_model()
    print("## Examples\n")
    print("Real Swedish Q&A from the fine-tuned model:\n")
    for q in QUESTIONS:
        answer = generate(q, model, tokenizer).strip()
        lines = answer.splitlines() or [""]
        print(f"> **Fråga:** {q}")
        print(">")
        print(f"> **Svar:** {lines[0]}")
        for line in lines[1:]:  # keep multi-line answers inside the blockquote
            print(f"> {line}")
        print()


if __name__ == "__main__":
    main()
