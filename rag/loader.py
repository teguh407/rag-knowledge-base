"""RAG Knowledge Base — Document Loader"""

from typing import List, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load documents from various formats."""
    
    def load(self, file_path: str) -> Dict[str, Any]:
        """Load a document and return metadata + content."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        loaders = {
            '.txt': self._load_text,
            '.md': self._load_markdown,
            '.pdf': self._load_pdf,
            '.docx': self._load_docx,
        }
        
        loader = loaders.get(suffix)
        if not loader:
            raise ValueError(f"Unsupported format: {suffix}")
        
        return loader(file_path)
    
    def _load_text(self, file_path: str) -> Dict[str, Any]:
        """Load plain text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return {
            'content': content,
            'metadata': {
                'source': file_path,
                'type': 'text',
                'pages': 1
            }
        }
    
    def _load_markdown(self, file_path: str) -> Dict[str, Any]:
        """Load markdown file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return {
            'content': content,
            'metadata': {
                'source': file_path,
                'type': 'markdown',
                'pages': 1
            }
        }
    
    def _load_pdf(self, file_path: str) -> Dict[str, Any]:
        """Load PDF file."""
        try:
            import pymupdf  # PyMuPDF
            
            doc = pymupdf.open(file_path)
            content = ""
            for page in doc:
                content += page.get_text()
            
            return {
                'content': content,
                'metadata': {
                    'source': file_path,
                    'type': 'pdf',
                    'pages': len(doc)
                }
            }
        except ImportError:
            raise ImportError("Install pymupdf: pip install pymupdf")
    
    def _load_docx(self, file_path: str) -> Dict[str, Any]:
        """Load DOCX file."""
        try:
            from docx import Document
            
            doc = Document(file_path)
            content = "\n".join([para.text for para in doc.paragraphs])
            
            return {
                'content': content,
                'metadata': {
                    'source': file_path,
                    'type': 'docx',
                    'pages': 1
                }
            }
        except ImportError:
            raise ImportError("Install python-docx: pip install python-docx")
    
    def load_directory(self, dir_path: str) -> List[Dict[str, Any]]:
        """Load all supported documents from a directory."""
        path = Path(dir_path)
        supported = {'.txt', '.md', '.pdf', '.docx'}
        
        documents = []
        for file_path in path.rglob('*'):
            if file_path.suffix.lower() in supported:
                try:
                    doc = self.load(str(file_path))
                    documents.append(doc)
                    logger.info(f"Loaded: {file_path.name}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")
        
        return documents
