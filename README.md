# 📚 RAG Knowledge Base

> Upload documents → AI answers questions from your knowledge base

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green?logo=chain)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20DB-purple)

## 🎯 What It Does

```
User: "Apa itu LangChain?"
→ System searches your uploaded documents
→ Finds relevant chunks
→ AI generates answer WITH citations from your docs
```

## 🏗️ Architecture

```
┌─────────────────────────────────────────┐
│              USER INTERFACE              │
│            (Streamlit / Gradio)          │
├─────────────────────────────────────────┤
│                                          │
│  ┌──────────┐    ┌──────────────────┐   │
│  │ Document │───▶│ Text Splitter    │   │
│  │ Upload   │    │ (RecursiveChar)  │   │
│  └──────────┘    └────────┬─────────┘   │
│                           │              │
│                           ▼              │
│                    ┌──────────────┐      │
│                    │ Embeddings   │      │
│                    │ (OpenAI)     │      │
│                    └──────┬───────┘      │
│                           │              │
│                           ▼              │
│                    ┌──────────────┐      │
│                    │ ChromaDB     │      │
│                    │ (Vector DB)  │      │
│                    └──────┬───────┘      │
│                           │              │
│  Query ───────────────────┤              │
│                           ▼              │
│                    ┌──────────────┐      │
│                    │ Retriever    │      │
│                    │ (Top-K)      │      │
│                    └──────┬───────┘      │
│                           │              │
│                           ▼              │
│                    ┌──────────────┐      │
│                    │ LLM (GPT-4o) │      │
│                    │ + Citations  │      │
│                    └──────────────┘      │
│                                          │
└─────────────────────────────────────────┘
```

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/teguh407/rag-knowledge-base.git
cd rag-knowledge-base

# Install
pip install -r requirements.txt

# Set API key
export OPENAI_API_KEY="sk-..."

# Run
streamlit run app.py
```

## 📁 Project Structure

```
rag-knowledge-base/
├── app.py                 # Streamlit UI
├── rag/
│   ├── __init__.py
│   ├── loader.py          # Document loaders (PDF, TXT, MD)
│   ├── splitter.py        # Text chunking
│   ├── embeddings.py      # Embedding generation
│   ├── vectorstore.py     # ChromaDB operations
│   └── chain.py           # RAG chain
├── requirements.txt
├── Dockerfile
└── README.md
```

## 💡 Features

- ✅ Multi-format support (PDF, TXT, Markdown, DOCX)
- ✅ Smart text chunking with overlap
- ✅ Vector similarity search
- ✅ Citation tracking (which doc, which page)
- ✅ Chat history
- ✅ Document management (add/delete)
- ✅ Streamlit UI

## 🎓 What I Learned

1. RAG pipeline architecture
2. Vector database operations
3. Chunking strategies
4. Embedding models
5. Citation extraction
