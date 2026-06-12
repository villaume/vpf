"""
Convert scraped forum topics into instruction-tuning JSONL format.

Strategy:
- Thread title = question/prompt
- First post = additional context
- Subsequent quality posts = answer
- Filter out very short posts, off-topic noise
- Output: JSONL with {"text": "<prompt>\n<response>"} format for causal LM training
"""

import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

MIN_ANSWER_LENGTH = 50  # chars, skip very short replies
MIN_POSTS = 2  # need at least a question + answer
MAX_CONTEXT_POSTS = 5  # limit conversation length for training


def clean_text(text: str) -> str:
    """Clean forum post text."""
    # Strip SMF quote blocks: "Citat från: <user> skrivet <date>:" + the quoted
    # lines that follow. Without these the model stops learning to quote others.
    text = re.sub(
        r"Citat från:.*?skrivet.*?\n(?:.*\n)*?(?=\n|$)", "", text, flags=re.IGNORECASE
    )
    text = re.sub(r"^Citat från:.*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    # Remove excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    # Remove common forum artifacts
    text = re.sub(r"Citera$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^Gilla\s*\d*$", "", text, flags=re.MULTILINE)
    # Strip sign-offs so the model doesn't learn to sign its answers
    # ("mvh Stefan", "Mv Jöns", "//JonasB", "/Mathias"). The slash forms require a
    # capitalised name to avoid eating "luft/vatten", "start/stopp", "kr/kWh".
    text = re.sub(r"(?im)^[ \t]*(?:m\.?v\.?h\.?|mvh|hälsningar?|hälsn|vänligen)\b.*$", "", text)
    text = re.sub(r"(?im)\bm\.?v\.?h\.?[ \t]+[\wåäöÅÄÖ]+[ \t]*$", "", text)
    text = re.sub(r"(?m)\bMv[ \t]+[A-ZÅÄÖ][\wåäö]*[ \t]*$", "", text)
    text = re.sub(r"(?m)(?:^|[ \t])/{1,2}[A-ZÅÄÖ][\wåäö]*[ \t]*$", "", text)
    return text.strip()


# Help-seeking phrases that mark a post as a question rather than an answer.
QUESTION_CUES = (
    "vad tror ni", "vad tror du", "någon som vet", "nån som vet", "någon som har",
    "rekommenderar ni", "rekommendera", "någon idé", "nån idé", "några idéer",
    "är dessa optimala", "kan någon", "vad ska jag", "vad gör jag", "vad anser",
    "vad säger ni", "tips eller", "förslag eller", "hjälp mig", "tacksam för",
)


def _looks_like_question(text: str) -> bool:
    """True if a post reads as a question/help-request rather than an answer."""
    t = text.lower()
    if any(cue in t for cue in QUESTION_CUES):
        return True
    sentences = max(text.count(".") + text.count("!") + text.count("?"), 1)
    return text.count("?") / sentences > 0.4  # mostly questions


def topic_to_conversation(topic: dict) -> dict | None:
    """Convert a topic into a conversation training example."""
    posts = topic.get("posts", [])
    title = topic.get("title", "").strip()

    if len(posts) < MIN_POSTS or not title:
        return None

    # First post is the question
    question_post = clean_text(posts[0]["text"])
    if len(question_post) < 20:
        return None

    # Pick a SINGLE clean answer (no usernames, no thread structure) so the model
    # learns to answer as one expert rather than to role-play a forum thread.
    # Prefer *declarative* replies: skip posts that are themselves questions /
    # help-requests, since the longest post in a thread is often the asker
    # rambling, not the answer. Among real answers, take the most substantial.
    candidates = [
        clean_text(post["text"])
        for post in posts[1:]
        if len(clean_text(post["text"])) >= MIN_ANSWER_LENGTH
    ]
    if not candidates:
        return None
    answers = [c for c in candidates if not _looks_like_question(c)]
    answer = max(answers or candidates, key=len)

    # Format as instruction-following conversation
    prompt = f"Fråga: {title}\n\n{question_post}"
    response = answer

    return {
        "text": f"### Fråga\n{prompt}\n\n### Svar\n{response}",
        "topic_id": topic["topic_id"],
    }


def topic_to_qa_pairs(topic: dict) -> list[dict]:
    """Convert a topic into multiple Q&A pairs (one per answer)."""
    posts = topic.get("posts", [])
    title = topic.get("title", "").strip()

    if len(posts) < MIN_POSTS or not title:
        return []

    question_post = clean_text(posts[0]["text"])
    if len(question_post) < 20:
        return []

    pairs = []
    for post in posts[1:]:
        cleaned = clean_text(post["text"])
        if len(cleaned) >= MIN_ANSWER_LENGTH:
            pairs.append({
                "instruction": f"{title}\n\n{question_post}",
                "output": cleaned,
                "topic_id": topic["topic_id"],
            })

    return pairs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    topic_files = list(RAW_DIR.glob("topic_*.json"))
    print(f"Found {len(topic_files)} topic files")

    # Generate both formats
    conversations = []
    qa_pairs = []

    for tf in topic_files:
        topic = json.loads(tf.read_text())

        conv = topic_to_conversation(topic)
        if conv:
            conversations.append(conv)

        pairs = topic_to_qa_pairs(topic)
        qa_pairs.extend(pairs)

    # Write conversation format (for causal LM fine-tuning)
    conv_file = OUT_DIR / "conversations.jsonl"
    with open(conv_file, "w") as f:
        for c in conversations:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Write Q&A pairs format (for instruction tuning)
    qa_file = OUT_DIR / "qa_pairs.jsonl"
    with open(qa_file, "w") as f:
        for qa in qa_pairs:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    print(f"Generated {len(conversations)} conversations -> {conv_file}")
    print(f"Generated {len(qa_pairs)} Q&A pairs -> {qa_file}")

    # Stats
    if conversations:
        avg_len = sum(len(c["text"]) for c in conversations) / len(conversations)
        print(f"Avg conversation length: {avg_len:.0f} chars")
    if qa_pairs:
        avg_q = sum(len(q["instruction"]) for q in qa_pairs) / len(qa_pairs)
        avg_a = sum(len(q["output"]) for q in qa_pairs) / len(qa_pairs)
        print(f"Avg Q length: {avg_q:.0f} chars, Avg A length: {avg_a:.0f} chars")


if __name__ == "__main__":
    main()
