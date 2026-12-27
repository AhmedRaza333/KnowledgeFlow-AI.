import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="KnowledgeFlow AI", layout="centered")


def call(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=600, **kwargs)
        if response.ok:
            return response.json()
        st.error(f"Request failed: {response.json().get('detail', response.status_code)}")
    except (requests.RequestException, ValueError):
        st.error(f"Cannot reach the API at {API}. Start the backend, then reload.")


def show_sources(sources):
    for i, s in enumerate(sources, 1):
        with st.expander(f"Source {i}: {s['source']}, part {s['chunk']} (score {s['score'] if 'score' in s else 'n/a'})"):
            st.text(s["text"])


st.title("KnowledgeFlow AI")
st.caption("Ask questions about your own documents and check where each answer came from.")

health = call("GET", "/health")
if not health:
    st.stop()

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Add a document (max 5 MB)", type=["txt", "md", "pdf"])
    if uploaded and st.button("Upload document", type="primary"):
        result = call("POST", "/documents", files={"file": (uploaded.name, uploaded.getvalue())})
        if result:
            st.success(f"Uploaded {result['name']}")
    names = (call("GET", "/documents") or {}).get("documents", [])
    for name in names:
        left, right = st.columns([4, 1])
        left.write(name)
        if right.button("✕", key=name, help=f"Delete {name}"):
            if call("DELETE", f"/documents/{name}"):
                st.rerun()
    if not names:
        st.info("Upload a document to get started.")
    st.divider()
    st.caption(f"Mode: {health['backend']}. Retrieval: {health['retriever']}. Model: {health['model']}")

ask_tab, agent_tab = st.tabs(["Ask", "Agent"])
with ask_tab:
    question = st.text_input("Question", max_chars=1000, placeholder="When is the library open?")
    if st.button("Get answer", type="primary"):
        if not question.strip():
            st.warning("Type a question first.")
        else:
            with st.spinner("Searching and answering…"):
                result = call("POST", "/ask", json={"text": question})
            if result:
                st.write(result["answer"])
                show_sources(result["sources"])
with agent_tab:
    task = st.text_area("Task (join steps with “then”)", max_chars=1000,
                        placeholder="list documents then calculate 1500 * 4")
    if st.button("Run agent", type="primary"):
        if not task.strip():
            st.warning("Describe a task first.")
        else:
            with st.spinner("Working…"):
                result = call("POST", "/agent", json={"text": task})
            if result:
                st.caption(f"Planned by: {result['planner']}")
                for n, step in enumerate(result["steps"], 1):
                    st.markdown(f"**Step {n}: {step['tool']}**")
                    st.write(step["output"])
                show_sources(result["sources"])
