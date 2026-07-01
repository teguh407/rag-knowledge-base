#!/usr/bin/env python3
"""
📚 RAG Knowledge Base — Streamlit App
Upload documents → AI answers questions from your knowledge base
"""

import streamlit as st
import os
from pathlib import Path

from rag.loader import DocumentLoader
from rag.splitter import TextSplitter
from rag.vectorstore import VectorStore
from rag.chain import RAGChain

# ═══════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════

st.set_page_config(
    page_title="📚 RAG Knowledge Base",
    page_icon="📚",
    layout="wide"
)

# ═══════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .source-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════
# INIT SESSION STATE
# ═══════════════════════════════════════

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = VectorStore()
if 'rag_chain' not in st.session_state:
    st.session_state.rag_chain = RAGChain(st.session_state.vector_store)
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# ═══════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════

with st.sidebar:
    st.markdown("### 📚 Knowledge Base")
    
    # Stats
    stats = st.session_state.vector_store.get_stats()
    st.metric("Documents", stats['total_documents'])
    
    st.markdown("---")
    
    # Upload documents
    st.markdown("### 📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drag & drop files",
        type=['txt', 'md', 'pdf', 'docx'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("📥 Process Files", type="primary"):
            with st.spinner("Processing..."):
                loader = DocumentLoader()
                splitter = TextSplitter()
                
                all_chunks = []
                for file in uploaded_files:
                    # Save to temp
                    temp_path = f"/tmp/{file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(file.getvalue())
                    
                    # Load and split
                    doc = loader.load(temp_path)
                    chunks = splitter.split(doc)
                    all_chunks.extend(chunks)
                    
                    # Cleanup
                    os.remove(temp_path)
                
                # Generate embeddings and store
                if all_chunks:
                    embeddings = st.session_state.rag_chain.embeddings.embed_documents(
                        [c['content'] for c in all_chunks]
                    )
                    st.session_state.vector_store.add_documents(all_chunks, embeddings)
                    
                    st.success(f"✅ Processed {len(uploaded_files)} files ({len(all_chunks)} chunks)")
                    st.rerun()
    
    st.markdown("---")
    
    # Sample documents
    st.markdown("### 📄 Sample Documents")
    if st.button("Load LangChain Docs"):
        with st.spinner("Loading..."):
            # Create sample content
            sample_docs = [
                {
                    'content': """LangChain adalah framework Python untuk membangun aplikasi berbasis LLM.

Komponen Utama:
1. Models - Integrasi dengan OpenAI, Anthropic, dll
2. Prompts - Template untuk berinteraksi dengan LLM
3. Chains - Menghubungkan beberapa komponen
4. Agents - AI yang bisa decide sendiri mau pakai tool apa
5. Memory - Menyimpan percakapan sebelumnya

Contoh penggunaan:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
response = llm.invoke("Apa itu AI?")
```""",
                    'metadata': {'source': 'langchain-intro.md', 'type': 'markdown'}
                },
                {
                    'content': """LangGraph adalah library untuk membangun aplikasi AI dengan state machines.

Fitur utama:
1. State Management - Mengelola state antar agents
2. Conditional Edges - Routing berdasarkan kondisi
3. Human-in-the-loop - Integrasi dengan manusia
4. Streaming - Stream output secara real-time

Contoh:
```python
from langgraph.graph import StateGraph, END

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_fn)
workflow.add_edge("agent", END)
graph = workflow.compile()
```""",
                    'metadata': {'source': 'langgraph-guide.md', 'type': 'markdown'}
                }
            ]
            
            splitter = TextSplitter()
            chunks = splitter.split_documents(sample_docs)
            embeddings = st.session_state.rag_chain.embeddings.embed_documents(
                [c['content'] for c in chunks]
            )
            st.session_state.vector_store.add_documents(chunks, embeddings)
            
            st.success("✅ Loaded 2 sample documents")
            st.rerun()

# ═══════════════════════════════════════
# MAIN CONTENT
# ═══════════════════════════════════════

st.markdown('<p class="main-header">📚 RAG Knowledge Base</p>', unsafe_allow_html=True)
st.markdown("Upload documents → AI answers questions from your knowledge base")

# Chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        
        if 'sources' in msg:
            with st.expander(f"📎 Sources ({len(msg['sources'])})"):
                for src in msg['sources']:
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>{src['citation']}</strong><br>
                        <small>Score: {src['score']:.2f}</small><br>
                        {src['content_preview']}...
                    </div>
                    """, unsafe_allow_html=True)

# Chat input
if question := st.chat_input("Tanya tentang dokumen Anda..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    
    st.session_state.chat_history.append({'role': 'user', 'content': question})
    
    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Mencari di knowledge base..."):
            result = st.session_state.rag_chain.query(question)
            
            st.markdown(result['answer'])
            
            if result['sources']:
                with st.expander(f"📎 Sources ({len(result['sources'])})"):
                    for src in result['sources']:
                        st.markdown(f"""
                        <div class="source-card">
                            <strong>{src['citation']}</strong><br>
                            <small>Score: {src['score']:.2f}</small><br>
                            {src['content_preview']}...
                        </div>
                        """, unsafe_allow_html=True)
    
    st.session_state.chat_history.append({
        'role': 'assistant',
        'content': result['answer'],
        'sources': result['sources']
    })
