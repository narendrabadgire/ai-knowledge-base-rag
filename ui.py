import json
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Knowledge Base", page_icon="📚", layout="wide")
st.title("AI Knowledge Base & Q&A")
st.caption("Hybrid RAG (ChromaDB + BM25 + Cross-Encoder) with streaming citations and analytics.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def relevance_label(score: float) -> str:
    if score >= 2.0:
        return "🟢 High"
    if score >= 0.0:
        return "🟡 Medium"
    return "🟠 Low"


with st.sidebar:
    st.header("📄 Knowledge Base")
    uploaded_file = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "md"])
    if uploaded_file and st.button("Ingest Document", use_container_width=True):
        with st.spinner("Reading, chunking, and indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            res = requests.post(f"{API_URL}/ingest", files=files)
            if res.ok:
                data = res.json()
                st.success(f"Indexed {data['chunks_added']} chunks from {data['filename']}")
                st.rerun()
            else:
                st.error(res.text)

    st.subheader("Indexed Documents")
    try:
        docs_res = requests.get(f"{API_URL}/documents", timeout=5)
        docs = docs_res.json().get("documents", []) if docs_res.ok else []
    except Exception:
        docs = []

    if not docs:
        st.caption("No documents indexed yet.")
    else:
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"`{d['filename']}` ({d['chunks']} chunks)")
            if col2.button("🗑️", key=f"del_{d['filename']}", help=f"Delete {d['filename']}"):
                requests.delete(f"{API_URL}/documents/{d['filename']}")
                st.rerun()

    st.divider()
    doc_options = ["All Documents"] + [d["filename"] for d in docs]
    selected_doc = st.selectbox("Ask questions about:", doc_options)
    source_filter = None if selected_doc == "All Documents" else selected_doc
    top_k = st.slider("Sources to retrieve (Top-K)", min_value=2, max_value=10, value=5)
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📊 Live Analytics")
    try:
        stats = requests.get(f"{API_URL}/stats", timeout=5).json()
        c1, c2 = st.columns(2)
        c1.metric("Queries", stats["total_queries"])
        c2.metric("Avg Latency", f"{stats['avg_latency_ms']} ms")
        st.metric("Satisfaction", f"{stats['satisfaction_pct']}%")
    except Exception:
        st.caption("Stats unavailable.")

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("rewritten_query"):
            st.caption(f"🔍 Interpreted as: *{msg['rewritten_query']}*")
        st.markdown(msg["content"])
        if msg.get("latency_ms"):
            st.caption(f"⏱️ {msg['latency_ms']} ms")
        if msg.get("citations"):
            with st.expander(f"🔎 View {len(msg['citations'])} Sources"):
                for c in msg["citations"]:
                    badge = relevance_label(c["score"])
                    st.markdown(f"**{c['source']} — Page {c['page']}** ({badge} | score: `{c['score']}`)")
                    st.caption(c["snippet"])
        if msg["role"] == "assistant" and msg.get("query_id"):
            fb1, fb2, _ = st.columns([1, 1, 8])
            if fb1.button("👍", key=f"up_{idx}"):
                requests.post(f"{API_URL}/feedback", json={"query_id": msg["query_id"], "feedback": 1})
                st.toast("Feedback saved!")
            if fb2.button("👎", key=f"down_{idx}"):
                requests.post(f"{API_URL}/feedback", json={"query_id": msg["query_id"], "feedback": -1})
                st.toast("Feedback saved!")

if question := st.chat_input("Ask a question about your documents..."):
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        meta_holder = {"citations": [], "rewritten_query": None, "query_id": None, "latency_ms": None}
        meta_box = st.empty()

        def token_generator():
            with requests.post(
                f"{API_URL}/query/stream",
                json={"question": question, "top_k": top_k, "history": history_payload,"source_filter": source_filter},
                stream=True,
            ) as res:
                for raw_line in res.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data: "):
                        continue
                    event = json.loads(raw_line[6:])
                    if event["type"] == "meta":
                        meta_holder["citations"] = event.get("citations", [])
                        meta_holder["rewritten_query"] = event.get("rewritten_query")
                        if meta_holder["rewritten_query"]:
                            meta_box.caption(f"🔍 Interpreted as: *{meta_holder['rewritten_query']}*")
                    elif event["type"] == "token":
                        yield event["text"]
                    elif event["type"] == "done":
                        meta_holder["query_id"] = event.get("query_id")
                        meta_holder["latency_ms"] = event.get("latency_ms")

        full_answer = st.write_stream(token_generator())

        if meta_holder["latency_ms"]:
            st.caption(f"⏱️ {meta_holder['latency_ms']} ms")
        if meta_holder["citations"]:
            with st.expander(f"🔎 View {len(meta_holder['citations'])} Sources"):
                for c in meta_holder["citations"]:
                    badge = relevance_label(c["score"])
                    st.markdown(f"**{c['source']} — Page {c['page']}** ({badge} | score: `{c['score']}`)")
                    st.caption(c["snippet"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "citations": meta_holder["citations"],
            "rewritten_query": meta_holder["rewritten_query"],
            "query_id": meta_holder["query_id"],
            "latency_ms": meta_holder["latency_ms"],
        })
        st.rerun()