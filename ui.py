import json
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="N-AI | Knowledge Base", page_icon="✦", layout="wide")

# Gemini-inspired styling + custom N-AI logo (italic N)
st.markdown(
    """
    <style>
    .n-ai-logo {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-bottom: 0.2rem;
    }
    .n-ai-italic {
        font-style: italic;
        font-family: Georgia, serif;
        background: linear-gradient(135deg, #4285f4, #9b72cb, #d96570);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-right: 2px;
    }
    .n-ai-hero {
        text-align: center;
        padding: 4rem 1rem 2rem 1rem;
    }
    .n-ai-hero h1 {
        font-size: 2.6rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .n-ai-hero p {
        color: #9aa0a6;
        font-size: 1.05rem;
    }
    </style>
    <div class="n-ai-logo">
        <span>✦</span><span class="n-ai-italic">N</span><span>-AI</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def relevance_label(score: float) -> str:
    if score >= 2.0:
        return "🟢 High"
    if score >= 0.0:
        return "🟡 Medium"
    return "🟠 Low"


def ingest_uploaded_files(files_list):
    results = []
    for f in files_list:
        files = {"file": (f.name, f.getvalue())}
        res = requests.post(f"{API_URL}/ingest", files=files)
        if res.ok:
            data = res.json()
            results.append(f"📎 **{data['filename']}** ({data['chunks_added']} chunks)")
        else:
            st.error(f"Failed to index {f.name}: {res.text}")
    return results


# Compact sidebar for document management, filtering, and analytics
with st.sidebar:
    st.markdown("### 🗂️ Knowledge Base")
    try:
        docs_res = requests.get(f"{API_URL}/documents", timeout=5)
        docs = docs_res.json().get("documents", []) if docs_res.ok else []
    except Exception:
        docs = []

    if not docs:
        st.caption("No documents indexed yet. Click **+** in the search bar to upload!")
    else:
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"`{d['filename']}` ({d['chunks']})")
            if col2.button("🗑️", key=f"del_{d['filename']}", help=f"Delete {d['filename']}"):
                requests.delete(f"{API_URL}/documents/{d['filename']}")
                st.rerun()

    st.divider()
    doc_options = ["All Documents"] + [d["filename"] for d in docs]
    selected_doc = st.selectbox("Scope search to:", doc_options)
    source_filter = None if selected_doc == "All Documents" else selected_doc

    top_k = st.slider("Sources to retrieve (Top-K)", min_value=2, max_value=10, value=5)
    if st.button("✨ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("### 📊 Live Analytics")
    try:
        stats = requests.get(f"{API_URL}/stats", timeout=5).json()
        c1, c2 = st.columns(2)
        c1.metric("Queries", stats["total_queries"])
        c2.metric("Latency", f"{stats['avg_latency_ms']} ms")
        st.metric("Satisfaction", f"{stats['satisfaction_pct']}%")
    except Exception:
        st.caption("Stats unavailable.")

# Centered Gemini-style welcome screen when chat is empty
if not st.session_state.messages:
    st.markdown(
        """
        <div class="n-ai-hero">
            <h1>Hello, I'm <span class="n-ai-italic">N</span>-AI</h1>
            <p>Click <b>+</b> in the search bar below to upload PDF, DOCX, TXT, or Markdown files and ask anything.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render chat history
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "✦"):
        if msg.get("attached"):
            st.caption(" • ".join(msg["attached"]))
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
            fb1, fb2, _ = st.columns([1, 1, 10])
            if fb1.button("👍", key=f"up_{idx}"):
                requests.post(f"{API_URL}/feedback", json={"query_id": msg["query_id"], "feedback": 1})
                st.toast("Feedback saved!")
            if fb2.button("👎", key=f"down_{idx}"):
                requests.post(f"{API_URL}/feedback", json={"query_id": msg["query_id"], "feedback": -1})
                st.toast("Feedback saved!")

# Gemini-style search bar with built-in '+' file upload
prompt = st.chat_input(
    "Ask N-AI anything... (click + to upload documents)",
    accept_file="multiple",
    file_type=["pdf", "docx", "txt", "md"],
)

if prompt:
    user_text = (prompt.text or "").strip()
    attached_files = prompt.files or []
    attached_notes = []

    if attached_files:
        with st.spinner("Indexing attached document(s)..."):
            attached_notes = ingest_uploaded_files(attached_files)

    # If user only uploaded a file without typing a question
    if not user_text and attached_notes:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Indexed successfully! Ask me anything about {', '.join(f.name for f in attached_files)}.",
            "attached": attached_notes,
        })
        st.rerun()

    if user_text:
        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-6:]
        ]
        st.session_state.messages.append({
            "role": "user",
            "content": user_text,
            "attached": attached_notes,
        })
        with st.chat_message("user", avatar="👤"):
            if attached_notes:
                st.caption(" • ".join(attached_notes))
            st.markdown(user_text)

        with st.chat_message("assistant", avatar="✦"):
            meta_holder = {"citations": [], "rewritten_query": None, "query_id": None, "latency_ms": None}
            meta_box = st.empty()

            def token_generator():
                with requests.post(
                    f"{API_URL}/query/stream",
                    json={
                        "question": user_text,
                        "top_k": top_k,
                        "history": history_payload,
                        "source_filter": source_filter,
                    },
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