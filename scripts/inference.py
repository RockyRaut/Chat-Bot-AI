"""
GN AI — Interactive chat using the trained model.
Run from project root: python scripts/inference.py
Set MODEL_NAME or use config for path to fine-tuned model.
"""
import os
import yaml
from pathlib import Path

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

CHAT_PREFIX = "Human: "
ASSISTANT_PREFIX = "Assistant: "


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    model_name = os.environ.get("MODEL_NAME") or config["model"]["name"]
    inf_cfg = config.get("inference", {})
    max_new_tokens = inf_cfg.get("max_new_tokens", 128)
    temperature = inf_cfg.get("temperature", 0.8)
    do_sample = inf_cfg.get("do_sample", True)
    max_length = config["model"].get("max_length", 256)

    if not Path(model_name).exists() and not model_name.startswith(("http", "hf_")):
        model_path = PROJECT_ROOT / model_name
        if model_path.exists():
            model_name = str(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    history = []
    print("GN AI — Nepali Chatbot. Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Bye!")
            break

        history.append(f"{CHAT_PREFIX}{user_input}\n{ASSISTANT_PREFIX}")
        context = "".join(history[-6:])  # last 3 turns

        inputs = tokenizer(
            context,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        with torch.no_grad():
            out = model.generate(
                **inputs.to(model.device),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
            )
        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        reply = reply.split("\n")[0].strip()  # first line only
        history.append(reply + "\n")
        print(f"GN AI: {reply}\n")


if __name__ == "__main__":
    main()
