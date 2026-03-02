"""
GN AI — Data cleaning: load Discord exports, drop bots & deleted users, normalize text, output JSONL.
Run from project root: python scripts/clean_data.py
"""
import json
import re
import os
from pathlib import Path
from datetime import datetime

# Default paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VAL_RATIO = 0.05
MIN_CONTENT_LENGTH = 1


def should_drop(message: dict) -> bool:
    """Drop bot chats and deleted users."""
    if message.get("authorIsBot"):
        return True
    if message.get("authorUsername") == "Deleted User":
        return True
    return False


def normalize_content(text: str) -> str:
    """Replace Discord user/role mentions and custom emojis with placeholders."""
    if not text or not text.strip():
        return ""
    # User mention: <@123456789>
    text = re.sub(r"<@!?\d+>", "@user", text)
    # Role mention: <@&123456789>
    text = re.sub(r"<@&\d+>", "@role", text)
    # Custom emoji: <:name:123456789> or <a:name:123456789>
    text = re.sub(r"<a?:(.+?):\d+>", r":\1:", text)
    return text.strip()


def load_all_messages(exports_dir: Path) -> list[dict]:
    """Load messages from all JSON files, filter and normalize, return sorted by timestamp."""
    all_messages = []
    for date_dir in sorted(exports_dir.iterdir(), key=lambda p: p.name):
        if not date_dir.is_dir():
            continue
        for json_path in date_dir.glob("*.json"):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"Skip {json_path}: {e}")
                continue
            messages = data.get("messages") or []
            for m in messages:
                if should_drop(m):
                    continue
                content = (m.get("content") or "").strip()
                content = normalize_content(content)
                if len(content) < MIN_CONTENT_LENGTH:
                    continue
                ts = m.get("timestamp") or ""
                all_messages.append({"timestamp": ts, "content": content, "authorId": m.get("authorId")})
    # Sort by timestamp
    all_messages.sort(key=lambda x: x["timestamp"])
    return all_messages


def build_pairs(messages: list[dict]) -> list[dict]:
    """Build (context, reply) pairs from consecutive messages."""
    pairs = []
    for i in range(1, len(messages)):
        prev = messages[i - 1]["content"]
        curr = messages[i]["content"]
        pairs.append({"context": prev, "reply": curr})
    return pairs


def main():
    exports_dir = Path(os.environ.get("DATA_EXPORTS_DIR", EXPORTS_DIR))
    if not exports_dir.is_absolute():
        exports_dir = PROJECT_ROOT / exports_dir
    if not exports_dir.exists():
        print(f"Exports dir not found: {exports_dir}")
        return
    processed_dir = Path(os.environ.get("DATA_PROCESSED_DIR", PROCESSED_DIR))
    if not processed_dir.is_absolute():
        processed_dir = PROJECT_ROOT / processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning messages...")
    messages = load_all_messages(exports_dir)
    print(f"Kept {len(messages)} messages.")
    pairs = build_pairs(messages)
    print(f"Built {len(pairs)} context-reply pairs.")

    n = len(pairs)
    val_size = max(1, int(n * VAL_RATIO))
    train_pairs = pairs[: n - val_size]
    val_pairs = pairs[-val_size:]

    train_path = processed_dir / "train.jsonl"
    val_path = processed_dir / "val.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for p in train_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for p in val_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train_pairs)} train -> {train_path}")
    print(f"Wrote {len(val_pairs)} val   -> {val_path}")


if __name__ == "__main__":
    main()
