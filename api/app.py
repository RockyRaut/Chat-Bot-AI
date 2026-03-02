"""
GN AI — FastAPI chat backend.
Run: uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
"""
import os
import yaml
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

CHAT_PREFIX = "Human: "
ASSISTANT_PREFIX = "Assistant: "

app = FastAPI(title="GN AI", description="Nepali Chatbot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_tokenizer = None


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model():
    global _model, _tokenizer
    if _model is None:
        config = load_config()
        model_name = os.environ.get("MODEL_NAME") or config["model"]["name"]
        if not model_name.startswith(("http", "hf_")) and not Path(model_name).is_absolute():
            model_path = PROJECT_ROOT / model_name
            if model_path.exists():
                model_name = str(model_path)
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForCausalLM.from_pretrained(model_name)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        _model.eval()
    return _model, _tokenizer


class ChatRequest(BaseModel):
    message: str
    history: list[str] | None = None  # optional previous messages for context


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def root():
    return {"name": "GN AI", "status": "ok", "endpoints": ["/chat", "/health"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="message is required")
    model, tokenizer = get_model()
    config = load_config()
    inf_cfg = config.get("inference", {})
    max_new_tokens = inf_cfg.get("max_new_tokens", 128)
    temperature = inf_cfg.get("temperature", 0.8)
    do_sample = inf_cfg.get("do_sample", True)
    max_length = config["model"].get("max_length", 256)

    history = list(req.history or [])[-10:]
    history.append(f"{CHAT_PREFIX}{req.message.strip()}\n{ASSISTANT_PREFIX}")
    context = "".join(history)

    inputs = tokenizer(
        context,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    device = next(model.parameters()).device
    with torch.no_grad():
        out = model.generate(
            **inputs.to(device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    reply = reply.split("\n")[0].strip()
    return ChatResponse(reply=reply)
