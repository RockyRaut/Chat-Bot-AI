# GN AI — Nepali Chatbot

Nepali conversational AI trained on GlobalNepali Discord chat exports (ramailo-kurakani). Supports data cleaning, training, inference, and a simple chat API + UI.

## Project structure

```
GN AI/
├── colab_train_gn_ai.ipynb  # Train in Google Colab (GPU)
├── config/                  # Training and app config
├── scripts/                 # Data cleaning, training, inference
├── api/                     # FastAPI chat backend
├── web/                     # Simple chat UI
├── data/
│   ├── exports/             # Raw Discord JSON exports (input)
│   └── processed/           # Cleaned JSONL for training (output)
├── models/                  # Saved fine-tuned models (gitignored)
├── requirements.txt
└── .env.example
```

## Setup

1. **Python 3.10+** recommended.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment:** Copy `.env.example` to `.env` and set paths/options if needed.

## Usage

**Windows:** You can use the batch files from the project root: `run_clean.bat`, `run_train.bat`, `run_chat.bat`, `run_api.bat`.

### 1. Clean data (drop bots & deleted users, normalize text)

From project root:

```bash
python scripts/clean_data.py
```

- Reads all JSON files under `data/exports/`.
- Drops bot messages and "Deleted User" messages.
- Normalizes Discord mentions and custom emojis.
- Builds conversation pairs and writes `data/processed/train.jsonl` and `data/processed/val.jsonl`.

### 2. Train (local or Colab)

**Local:**  
```bash
python scripts/train.py
```
Uses `config/default.yaml`. Edit it to set `model_name`, `batch_size`, `max_length`, etc. Output goes to `models/` (or path in config).

**Google Colab (GPU):**  
1. Open `colab_train_gn_ai.ipynb` in Colab (upload it or open from Drive).  
2. **Runtime → Change runtime type → GPU** (e.g. T4).  
3. Run all cells: install deps, mount Drive (or upload a zip of `data/exports`), clean data, then train.  
4. Model is saved to Google Drive or downloaded as a zip.

### 3. Run inference (CLI chat)

```bash
python scripts/inference.py
```

Loads the trained model and runs an interactive chat loop in the terminal.

### 4. Run chat API

```bash
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

Then open `web/index.html` in a browser (or point it at `http://localhost:8000` if you serve the API with static files).

### 5. Chat UI

Open `web/index.html` in a browser. Set the API URL to `http://localhost:8000` if the API is running locally.

## Data format

- **Raw exports:** Each JSON has `exportInfo` and `messages[]`. Each message has `content`, `authorId`, `authorUsername`, `authorIsBot`, `timestamp`, etc.
- **Processed:** JSONL with one object per line: `{"context": "previous message", "reply": "next message"}` for training.

## License

Use and adapt as needed for your project.
