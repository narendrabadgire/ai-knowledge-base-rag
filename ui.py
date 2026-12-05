import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Knowledge Base", page_icon="📚", layout="wide")
st.title("📚 N-AI ")
st.caption("Ask questions grounded in your uploaded PDFs with verified page citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []


def relevance_label(score: float) -> str:
    if score >= 2.0:
        return "🟢 High"
    if score >= 0.0:
        return "🟡 Medium"
    return "🟠 Low"


with st.sidebar:
    st.header("📄 Knowledge Base")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file and st.button("Ingest PDF", use_container_width=True):
        with st.spinner("Reading, chunking, and indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            res = requests.post(f"{API_URL}/ingest", files=files)
            if res.ok:
                data = res.json()
                st.success(f"Indexed {data['chunks_added']} chunks from {data['filename']}")
                if data["filename"] not in st.session_state.uploaded_docs:
                    st.session_state.uploaded_docs.append(data["filename"])
            else:
                st.error(res.text)

    if st.session_state.uploaded_docs:
        st.markdown("**Indexed this session:**")
        for doc in st.session_state.uploaded_docs:
            st.markdown(f"- `{doc}`")

    st.divider()
    top_k = st.slider("Sources to retrieve (Top-K)", min_value=2, max_value=10, value=5)
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"🔎 View {len(msg['citations'])} Sources"):
                for c in msg["citations"]:
                    badge = relevance_label(c["score"])
                    st.markdown(f"**{c['source']} — Page {c['page']}** ({badge} | score: `{c['score']}`)")
                    st.caption(c["snippet"])

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching & reranking..."):
            res = requests.post(f"{API_URL}/query", json={"question": question, "top_k": top_k})
            if res.ok:
                data = res.json()
                st.markdown(data["answer"])
                if data["citations"]:
                    with st.expander(f"🔎 View {len(data['citations'])} Sources"):
                        for c in data["citations"]:
                            badge = relevance_label(c["score"])
                            st.markdown(f"**{c['source']} — Page {c['page']}** ({badge} | score: `{c['score']}`)")
                            st.caption(c["snippet"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "citations": data["citations"],
                })
            else:
                st.error(res.text)