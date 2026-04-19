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

# ── Initialize session state ──
if 'ready' not in st.session_state:
    st.session_state['ready'] = False

if 'messages' not in st.session_state:
    st.session_state['messages'] = []  # stores {role, content}

if 'sources' not in st.session_state:
    st.session_state['sources'] = []   # stores source chunks per answer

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
            os.makedirs("data/uploads", exist_ok=True)
            paths = []
            for f in uploaded_files:
                path = f"data/uploads/{f.name}"
                with open(path, 'wb') as out:
                    out.write(f.read())
                paths.append(path)

            pages        = extract_from_multiple_pdfs(paths)
            chunks       = chunk_pages(pages)
            embs, chunks = embed_chunks(chunks)
            build_index(embs, chunks)

            st.session_state['ready']    = True
            st.session_state['messages'] = []  # reset chat on new upload
            st.session_state['sources']  = []
            st.success(f"✅ Processed {len(uploaded_files)} doc(s), {len(chunks)} chunks!")

    if st.session_state['ready']:
        st.info("✅ Documents ready. Ask a question!")

    # Clear chat button
    if st.session_state['messages']:
        if st.button("🗑️ Clear Chat"):
            st.session_state['messages'] = []
            st.session_state['sources']  = []
            st.rerun()

# ── Main: Chat UI ──
if st.session_state['ready']:

    # Display full chat history
    for i, msg in enumerate(st.session_state['messages']):
        with st.chat_message(msg['role']):
            st.write(msg['content'])

            # Show sources only under assistant messages
            if msg['role'] == 'assistant' and i // 2 < len(st.session_state['sources']):
                source_index = i // 2
                with st.expander("📄 View sources"):
                    for j, r in enumerate(st.session_state['sources'][source_index], 1):
                        st.markdown(f"**Source {j}: {r['source']} — Page {r['page_num']}** (score: {r['score']:.3f})")
                        st.text(r['chunk_text'][:300] + '...')
                        st.divider()

    # Chat input at the bottom
    query = st.chat_input("Ask a question about your documents...")

    if query:
        # Add user message to history
        st.session_state['messages'].append({
            'role':    'user',
            'content': query
        })

        # Display user message immediately
        with st.chat_message('user'):
            st.write(query)

        # Generate answer
        with st.chat_message('assistant'):
            with st.spinner("Thinking..."):
                index, chunks = load_index()
                q_vec         = embed_query(query)
                results       = search(index, q_vec, chunks, top_k=5)
                answer        = generate_answer(query, results)

            st.write(answer)

            with st.expander("📄 View sources"):
                for j, r in enumerate(results, 1):
                    st.markdown(f"**Source {j}: {r['source']} — Page {r['page_num']}** (score: {r['score']:.3f})")
                    st.text(r['chunk_text'][:300] + '...')
                    st.divider()

        # Add assistant message to history
        st.session_state['messages'].append({
            'role':    'assistant',
            'content': answer
        })

        # Store sources for this answer
        st.session_state['sources'].append(results)

else:
    st.info("👈 Upload PDFs in the sidebar to get started.")