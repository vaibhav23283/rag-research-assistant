import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.extractor import extract_from_multiple_pdfs
from utils.chunker   import chunk_pages
from utils.embedder  import embed_chunks, embed_query
from utils.retriever import build_index, load_index, search
from utils.generator import generate_answer

st.set_page_config(
    page_title="Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Document Research Assistant")
st.caption("Upload PDFs, then ask questions across all documents.")

# Initialize session state
if 'ready' not in st.session_state:
    st.session_state['ready'] = False

# ── Sidebar: Upload ──
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("⚙️ Process Documents"):
        with st.spinner("Processing PDFs..."):

            # Save uploaded files to disk
            os.makedirs("data/uploads", exist_ok=True)
            paths = []
            for f in uploaded_files:
                path = f"data/uploads/{f.name}"
                with open(path, 'wb') as out:
                    out.write(f.read())
                paths.append(path)

            # Run ingestion pipeline
            pages        = extract_from_multiple_pdfs(paths)
            chunks       = chunk_pages(pages)
            embs, chunks = embed_chunks(chunks)
            build_index(embs, chunks)

            st.session_state['ready'] = True
            st.success(f"✅ Processed {len(uploaded_files)} doc(s), {len(chunks)} chunks!")

    if st.session_state['ready']:
        st.info("✅ Documents ready. Ask a question!")

# ── Main: Q&A ──
if st.session_state['ready']:
    st.markdown("### 💬 Ask a Question")
    query = st.text_input("Type your question here:")

    if query:
        with st.spinner("Searching and generating answer..."):
            index, chunks = load_index()
            q_vec         = embed_query(query)
            results       = search(index, q_vec, chunks, top_k=5)
            answer        = generate_answer(query, results)

        st.markdown("### 📝 Answer")
        st.write(answer)

        with st.expander("📄 View source chunks used"):
            for i, r in enumerate(results, 1):
                st.markdown(f"**Source {i}: {r['source']} — Page {r['page_num']}** (score: {r['score']:.3f})")
                st.text(r['chunk_text'][:300] + '...')
                st.divider()
else:
    st.info("👈 Upload PDFs in the sidebar to get started.")