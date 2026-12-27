"""FastAPI backend. Run: uvicorn backend.main:app"""
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from . import config
from .agent import run_agent
from .llm import LLM
from .rag import KnowledgeBase

app = FastAPI(title="KnowledgeFlow AI", version="1.0")
log = logging.getLogger("knowledgeflow")


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be blank.")
        return value.strip()


@lru_cache
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


@lru_cache
def get_llm() -> LLM:
    return LLM()


def model_error(exc: Exception) -> HTTPException:
    log.exception("Model failure")
    return HTTPException(503, f"Model unavailable ({type(exc).__name__}). Check the API log, "
                              "your internet connection (first download) and free memory.")


@app.get("/health")
def health(llm: LLM = Depends(get_llm)):
    return {"status": "ok", "backend": llm.backend, "model": config.MODEL_NAME,
            "retriever": config.RETRIEVER, "adapter_loaded": llm.adapter_loaded}


@app.get("/documents")
def documents(kb: KnowledgeBase = Depends(get_kb)):
    return {"documents": kb.list_documents()}


@app.post("/documents", status_code=201)
def upload(file: UploadFile = File(...), kb: KnowledgeBase = Depends(get_kb)):
    data = file.file.read(config.MAX_FILE_BYTES + 1)
    try:
        return {"name": kb.add(file.filename or "", data)}
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.delete("/documents/{name}")
def delete(name: str, kb: KnowledgeBase = Depends(get_kb)):
    try:
        kb.delete(name)
    except KeyError:
        raise HTTPException(404, "Document not found.")
    return {"deleted": name}


@app.post("/ask")
def ask(query: Query, kb: KnowledgeBase = Depends(get_kb), llm: LLM = Depends(get_llm)):
    try:
        hits = kb.search(query.text)
        return {"answer": llm.answer(query.text, hits), "sources": hits}
    except Exception as exc:
        raise model_error(exc)


@app.post("/agent")
def agent(query: Query, kb: KnowledgeBase = Depends(get_kb), llm: LLM = Depends(get_llm)):
    try:
        return run_agent(query.text, kb, llm)
    except Exception as exc:
        raise model_error(exc)
