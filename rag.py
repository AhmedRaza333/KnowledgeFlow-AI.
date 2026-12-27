"""Document loading, chunking and retrieval."""
import io
import re
import threading
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

ALLOWED = {".txt", ".md", ".pdf"}


def extract_text(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise ValueError("Only .txt, .md and .pdf files are supported.")
    if not data or len(data) > config.MAX_FILE_BYTES:
        raise ValueError("File must be non-empty and at most 5 MB.")
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        else:
            text = data.decode("utf-8-sig")
    except Exception as exc:
        raise ValueError("Could not read the file. Is it a valid PDF or UTF-8 text?") from exc
    if not text.strip():
        raise ValueError("No text found (scanned PDFs are not supported).")
    return text


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


class Embedder:
    """Sentence embeddings: mean of the token vectors, normalised."""

    def __init__(self, name: str):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def encode(self, texts: list[str]):
        import torch
        vectors = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer(texts[start:start + 16], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt")
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1))
        return torch.cat(vectors).numpy()


class KnowledgeBase:
    def __init__(self, folder: Path = config.DOCS_DIR, retriever: str = config.RETRIEVER):
        if retriever not in ("embeddings", "tfidf"):
            raise ValueError("RETRIEVER must be 'embeddings' or 'tfidf'.")
        self.folder, self.retriever = Path(folder), retriever
        self.folder.mkdir(parents=True, exist_ok=True)
        self.embedder = None
        self.lock = threading.RLock()  # keeps chunks and index in step
        self.chunks: list[dict] = []
        self.rebuild()

    def rebuild(self):
        with self.lock:
            chunks = []
            for path in sorted(self.folder.iterdir()):
                if path.suffix.lower() in ALLOWED:
                    text = extract_text(path.name, path.read_bytes())
                    chunks += [{"source": path.name, "chunk": i + 1, "text": c}
                               for i, c in enumerate(chunk_text(text))]
            texts = [c["text"] for c in chunks]
            if chunks and self.retriever == "tfidf":
                self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
                self.matrix = self.vectorizer.fit_transform(texts)
            elif chunks:
                self.embedder = self.embedder or Embedder(config.EMBED_MODEL)
                self.matrix = self.embedder.encode(texts)
            self.chunks = chunks  # published only after the index is ready

    def add(self, filename: str, data: bytes) -> str:
        name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename.replace("\\", "/")).name)[-100:]
        name = name.lstrip(".")
        extract_text(name, data)  # validate before saving
        with self.lock:
            if (self.folder / name).exists():
                raise ValueError("A file with this name already exists. Delete it first.")
            (self.folder / name).write_bytes(data)
            self.rebuild()
        return name

    def delete(self, name: str):
        with self.lock:
            if name not in self.list_documents():
                raise KeyError(name)
            (self.folder / name).unlink()
            self.rebuild()

    def list_documents(self) -> list[str]:
        return sorted({c["source"] for c in self.chunks})

    def search(self, query: str, k: int = 3) -> list[dict]:
        with self.lock:
            return self._search(query, k)

    def _search(self, query: str, k: int) -> list[dict]:
        if not self.chunks:
            return []
        if self.retriever == "tfidf":
            scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
            threshold = 0.05
        else:
            scores = self.matrix @ self.embedder.encode([query])[0]
            threshold = 0.25
        best = scores.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)}
                for i in best if scores[i] >= threshold]
