# KnowledgeFlow AI
RAG question answering over your documents, with LoRA fine-tuning and a tool-using agent.

## Architecture
Streamlit UI → FastAPI → (retriever → LLM + LoRA adapter) and agent → tools

| Path | Purpose |
|---|---|
| `backend/main.py` | API routes and validation |
| `backend/rag.py` | loading, chunking, embeddings / TF-IDF search |
| `backend/llm.py` | local inference, prompt, adapter loading |
| `backend/agent.py` | planner and controlled tools |
| `frontend/app.py` | Streamlit interface |
| `training/` | dataset builder and LoRA training |
| `data/` | sample document, `train.jsonl`, `eval.jsonl` |

## Setup (Python 3.11 or 3.12, about 8 GB RAM, internet for first model download)
Run every command from the project folder.

Windows PowerShell:

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Linux / macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

If activation is blocked on Windows: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Run
On Windows, see `START_HERE.txt` for one-command scripts. `python -m training.evaluate` compares base and LoRA.

1. Fine-tune (downloads the model; slow on CPU, faster on a GPU):
   `python -m training.train_lora`
   This creates `models/lora_adapter/` with `metrics.json`. The app works without it, using the base model.
2. Terminal 1: `uvicorn backend.main:app`
3. Terminal 2 (activate the venv again): `streamlit run frontend/app.py`
4. Open http://localhost:8501. API docs: http://localhost:8000/docs

Restart the API after training so it loads the adapter.

**Quick demo without the LLM:** set `LLM_BACKEND=extractive` and `RETRIEVER=tfidf` before starting the API. It quotes the best passage; it is not an LLM, so do not present it as one.
PowerShell: `$env:LLM_BACKEND="extractive"; $env:RETRIEVER="tfidf"`
Bash: `export LLM_BACKEND=extractive RETRIEVER=tfidf`

Settings are listed in `.env.example` (set them as environment variables; the file is not loaded automatically).

## Deployment
`docker compose up --build` then open http://localhost:8501. To train inside Docker: `docker compose run --rm api python -m training.train_lora`, then `docker compose restart api`.
Ports are bound to localhost because there is no login. Add authentication before exposing it publicly.

## API
`GET /health`, `GET|POST /documents`, `DELETE /documents/{name}`, `POST /ask`, `POST /agent` (body `{"text": "..."}`).

## Tests
`pytest` runs offline using TF-IDF and extractive mode. It tests chunking, uploads, validation, retrieval, the agent and the calculator. It does not measure LLM answer quality.

## The five CCP requirements
1. **Pretrained LLM:** `Qwen/Qwen2.5-0.5B-Instruct`. Small enough for CPU inference, instruction-tuned, Apache 2.0 licence. Trade-off: weaker than larger models.
2. **RAG on a custom dataset:** documents are split into 120-word chunks (30 overlap), embedded with `all-MiniLM-L6-v2`, ranked by cosine similarity, and the top 3 are given to the LLM. Sources are shown to the user.
3. **LoRA fine-tuning:** `training/train_lora.py` trains rank-8 adapters on `q_proj` and `v_proj`. The data teaches short cited answers and refusing when the context lacks the answer. Facts come from your documents at run time, not from training.
4. **Deployment:** FastAPI + Streamlit, Dockerfile and Compose.
5. **Agentic AI:** the LLM proposes a plan of up to 3 steps from four tools (search, calculate, list, summarize). The plan is validated; invalid output falls back to keyword rules. The UI shows which planner ran and each step.

## Evaluating your model (for the report)
Record `eval_loss_before` and `eval_loss_after` from `metrics.json`. Also ask the same 10 questions with and without the adapter (rename the adapter folder) and compare correctness, citations and refusals by hand.

## Limitations
The training set is small (40 train, 20 eval), so expect only a change in answer style. Summaries cover the first 3 chunks. No scanned PDFs, no user accounts. The small model may choose poor plans or answer wrongly, so check the sources.

## Troubleshooting
- "Cannot reach the API": start terminal 1.
- "Model unavailable": read the API terminal; check internet and memory.
- Poor retrieval for short questions: ask a fuller question.
