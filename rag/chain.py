"""RAG Knowledge Base — RAG Chain"""

from typing import List, Dict, Any, Optional
import logging
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """Kamu adalah AI assistant yang menjawab pertaya berdasarkan dokumen yang diberikan.

Rules:
1. HANYA jawab berdasarkan informasi di dokumen yang diberikan
2. Jika informasi tidak ada di dokumen, bilang "Saya tidak menemukan informasi ini di dokumen yang tersedia"
3. Sertakan SITASI dari dokumen: [1], [2], dst
4. Jawab dalam bahasa Indonesia yang jelas dan terstruktur
5. Format jawaban dengan Markdown untuk keterbacaan

Context dari dokumen:
{context}
"""


class RAGChain:
    """RAG pipeline: Query → Retrieve → Generate."""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.2)
        self.parser = StrOutputParser()
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}")
        ])
        
        self.chain = self.prompt | self.llm | self.parser
    
    def query(self, question: str, n_results: int = 5) -> Dict[str, Any]:
        """Answer a question using RAG."""
        logger.info(f"Query: {question}")
        
        # Step 1: Embed the query
        query_embedding = self.embeddings.embed_query(question)
        
        # Step 2: Search vector store
        results = self.vector_store.search(query_embedding, n_results=n_results)
        
        if not results:
            return {
                'answer': 'Tidak ada dokumen yang relevan ditemukan.',
                'sources': [],
                'context': ''
            }
        
        # Step 3: Build context with citations
        context_parts = []
        sources = []
        for i, result in enumerate(results):
            meta = result['metadata']
            source = meta.get('source', 'Unknown')
            page = meta.get('page', '')
            chunk_idx = meta.get('chunk_index', '')
            
            citation = f"[{i+1}] {source}"
            if page:
                citation += f" (halaman {page})"
            
            context_parts.append(f"--- Dokumen {i+1} ({source}) ---\n{result['content']}")
            sources.append({
                'citation': citation,
                'source': source,
                'score': result['score'],
                'content_preview': result['content'][:200]
            })
        
        context = "\n\n".join(context_parts)
        
        # Step 4: Generate answer
        answer = self.chain.invoke({
            'context': context,
            'question': question
        })
        
        logger.info(f"Generated answer ({len(answer)} chars) from {len(sources)} sources")
        
        return {
            'answer': answer,
            'sources': sources,
            'context': context
        }
    
    def query_streaming(self, question: str, n_results: int = 5):
        """Stream answer token by token."""
        query_embedding = self.embeddings.embed_query(question)
        results = self.vector_store.search(query_embedding, n_results=n_results)
        
        if not results:
            yield 'Tidak ada dokumen yang relevan ditemukan.'
            return
        
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(f"--- Dokumen {i+1} ---\n{result['content']}")
        
        context = "\n\n".join(context_parts)
        
        # Stream from LLM
        prompt_messages = self.prompt.invoke({
            'context': context,
            'question': question
        })
        
        for chunk in self.llm.stream(prompt_messages):
            if chunk.content:
                yield chunk.content
