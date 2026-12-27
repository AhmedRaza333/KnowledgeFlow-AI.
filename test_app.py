import pytest
from fastapi.testclient import TestClient

from backend.agent import calculate, rule_plan
from backend.llm import LLM
from backend.main import app, get_kb, get_llm
from backend.rag import KnowledgeBase, chunk_text


@pytest.fixture
def client(tmp_path):
    kb, llm = KnowledgeBase(tmp_path, "tfidf"), LLM("extractive")
    app.dependency_overrides = {get_kb: lambda: kb, get_llm: lambda: llm}
    yield TestClient(app)
    app.dependency_overrides = {}


def upload(client, name="lib.txt", data=b"The library opens at 8 am."):
    return client.post("/documents", files={"file": (name, data)})


def test_chunks_overlap_and_keep_last_word():
    chunks = chunk_text(" ".join(map(str, range(250))))
    assert len(chunks) == 3 and chunks[-1].endswith("249")
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]


def test_upload_ask_delete(client):
    assert upload(client).status_code == 201
    body = client.post("/ask", json={"text": "When does the library open?"}).json()
    assert "8 am" in body["answer"] and body["sources"][0]["source"] == "lib.txt"
    assert client.delete("/documents/lib.txt").status_code == 200
    assert client.delete("/documents/lib.txt").status_code == 404


def test_unrelated_question(client):
    upload(client)
    body = client.post("/ask", json={"text": "quantum physics"}).json()
    assert body["sources"] == [] and "don't know" in body["answer"]


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.txt", b""), ("a.pdf", b"bad"),
                                       ("a.txt", b"x" * (5 * 1024 * 1024 + 1))])
def test_bad_uploads(client, name, data):
    assert upload(client, name, data).status_code == 400


def test_path_is_stripped(client):
    assert upload(client, "../../evil.txt").json()["name"] == "evil.txt"


def test_blank_question(client):
    assert client.post("/ask", json={"text": "   "}).status_code == 422


def test_calculator_is_safe():
    assert calculate("(2+3)*4") == 20
    for bad in ("__import__('os')", "9**9**9", "1/0"):
        with pytest.raises(ValueError):
            calculate(bad)


def test_agent_multi_step(client):
    upload(client)
    body = client.post("/agent", json={"text": "list documents then calculate 20 * 3 then "
                                               "when does the library open"}).json()
    assert [s["tool"] for s in body["steps"]] == ["list", "calculate", "search"]
    assert "60" in body["steps"][1]["output"]


def test_summarize_plan():
    assert rule_plan("summarize lib.txt", ["lib.txt"])[0]["tool"] == "summarize"


def test_duplicate_upload_is_rejected(client):
    upload(client)
    assert upload(client).status_code == 400


def test_agent_citations_keep_counting(client):
    upload(client)
    body = client.post("/agent", json={"text": "library opens then library opens"}).json()
    assert "[2]" in body["steps"][1]["output"]


def test_dataset_and_scoring():
    from training.evaluate import is_correct
    from training.make_dataset import build
    rows = build([[f"fact {i}", f"q{i}", f"a{i}"] for i in range(5)])
    assert [r["answer"] for r in rows[::2]][:3] == ["a0 [1].", "a1 [2].", "a2 [3]."]
    assert is_correct("At 4 pm [2].", "At 4 pm [2].") and not is_correct("At 4 pm [2].", "At 4 pm [1].")
