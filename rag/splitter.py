"""RAG Knowledge Base — Text Splitter"""

from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class TextSplitter:
    """Split documents into chunks for embedding."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split document into chunks."""
        content = document['content']
        metadata = document['metadata']
        
        # Split by paragraphs first, then by sentences
        chunks = self._split_text(content)
        
        # Create chunk objects with metadata
        result = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():  # Skip empty chunks
                result.append({
                    'content': chunk.strip(),
                    'metadata': {
                        **metadata,
                        'chunk_index': i,
                        'chunk_total': len(chunks)
                    }
                })
        
        logger.info(f"Split into {len(result)} chunks")
        return result
    
    def _split_text(self, text: str) -> List[str]:
        """Split text with overlap."""
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + self.chunk_size
            
            # Try to split at paragraph boundary
            if end < text_len:
                # Look for paragraph break
                para_break = text.rfind('\n\n', start, end)
                if para_break > start + self.chunk_size // 2:
                    end = para_break + 2
                else:
                    # Look for sentence boundary
                    for sep in ['. ', '! ', '? ', '\n']:
                        sent_break = text.rfind(sep, start, end)
                        if sent_break > start + self.chunk_size // 2:
                            end = sent_break + len(sep)
                            break
            
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start with overlap
            start = end - self.chunk_overlap
            if start >= text_len:
                break
        
        return chunks
    
    def split_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Split multiple documents."""
        all_chunks = []
        for doc in documents:
            chunks = self.split(doc)
            all_chunks.extend(chunks)
        
        logger.info(f"Total chunks: {len(all_chunks)} from {len(documents)} documents")
        return all_chunks
