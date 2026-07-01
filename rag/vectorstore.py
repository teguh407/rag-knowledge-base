"""RAG Knowledge Base — Vector Store (ChromaDB)"""

from typing import List, Dict, Any, Optional
import logging
import os

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB vector store operations."""
    
    def __init__(self, collection_name: str = "knowledge_base", persist_dir: str = "./chroma_db"):
        import chromadb
        from chromadb.config import Settings
        
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False
        ))
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Vector store initialized: {collection_name}")
    
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents with embeddings to vector store."""
        if not chunks:
            return
        
        ids = [f"doc_{i}_{hash(chunk['content'][:50])}" for i, chunk in enumerate(chunks)]
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        # Batch add (ChromaDB has limit)
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_embs = embeddings[i:i+batch_size]
            
            self.collection.add(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_metas,
                embeddings=batch_embs
            )
        
        logger.info(f"Added {len(chunks)} documents to vector store")
    
    def search(self, query_embedding: List[float], n_results: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        search_results = []
        if results and results['documents']:
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            ):
                search_results.append({
                    'content': doc,
                    'metadata': meta,
                    'score': 1 - dist  # Convert distance to similarity
                })
        
        return search_results
    
    def delete_document(self, source: str):
        """Delete all chunks from a specific source."""
        # Get all IDs for this source
        all_data = self.collection.get()
        ids_to_delete = [
            id for id, meta in zip(all_data['ids'], all_data['metadatas'])
            if meta.get('source') == source
        ]
        
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
            logger.info(f"Deleted {len(ids_to_delete)} chunks from {source}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        count = self.collection.count()
        return {
            'total_documents': count,
            'collection_name': self.collection.name
        }
