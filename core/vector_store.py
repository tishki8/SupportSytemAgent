"""
Vector store module using FAISS for efficient similarity search.
Stores ticket embeddings and metadata for fast retrieval of similar past tickets.
"""

import numpy as np
import faiss
import pickle
import os
from typing import List, Dict, Tuple, Optional
import logging

class TicketVectorStore:
    """
    FAISS-based vector store for support ticket embeddings and metadata.
    Uses cosine similarity for finding similar past tickets.
    """
    
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize the vector store.
        
        Args:
            embedding_dim: Dimension of embeddings (384 for all-MiniLM-L6-v2)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = []  # List of ticket metadata
        self.logger = logging.getLogger(__name__)
    
    def create_index(self):
        """Create a new FAISS index for cosine similarity."""
        # For cosine similarity, we use IndexFlatIP with normalized vectors
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.logger.info(f"Created FAISS index with dimension {self.embedding_dim}")
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings and their metadata to the index.
        
        Args:
            embeddings: Normalized embedding vectors (n_samples, embedding_dim)
            metadata: List of dictionaries containing ticket information
        """
        if self.index is None:
            self.create_index()
        
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        # Add to FAISS index
        self.index.add(embeddings.astype(np.float32))
        
        # Store metadata
        self.metadata.extend(metadata)
        
        self.logger.info(f"Added {len(embeddings)} embeddings to index")
    
    def add_single_ticket(self, text: str, metadata: dict):
        """
        Add a single ticket to the FAISS index dynamically.
        Uses the same text normalization and structuring as index building.
        
        Args:
            text: Structured text to embed
            metadata: Ticket metadata dictionary
        """
        if self.index is None:
            self.create_index()
        
        try:
            # Generate embedding for the single ticket
            from .embeddings import embed_text
            embedding = embed_text(text)
            
            # Reshape for FAISS (expects 2D array)
            embedding_2d = embedding.reshape(1, -1)
            
            # Add to FAISS index
            self.index.add(embedding_2d.astype(np.float32))
            
            # Store metadata
            self.metadata.append(metadata)
            
            self.logger.info(f"Added single ticket to index: {metadata.get('ticket_id', 'unknown')}")
            
        except Exception as e:
            self.logger.error(f"Failed to add single ticket: {e}")
            raise
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """
        Search for most similar tickets.
        
        Args:
            query_embedding: Normalized query embedding vector
            top_k: Number of similar tickets to return
            
        Returns:
            List of (metadata, similarity_score) tuples
        """
        if self.index is None:
            raise RuntimeError("Index is empty. Add embeddings first.")
        
        # Ensure query embedding is properly shaped and normalized
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize query embedding for cosine similarity
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        # Search FAISS index
        similarities, indices = self.index.search(
            query_embedding.astype(np.float32), 
            min(top_k, len(self.metadata))
        )
        
        # Collect results
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx >= 0:  # Valid index
                metadata = self.metadata[idx].copy()
                results.append((metadata, float(similarity)))
        
        return results
    
    def get_index_size(self) -> int:
        """Get the current number of vectors in the FAISS index."""
        return len(self.metadata) if self.metadata else 0
    
    def _build_structured_text(self, category: str, issue: str, resolution: str = "") -> str:
        """Build structured text for embedding."""
        from core.data_loader import get_data_loader
        data_loader = get_data_loader()
        return data_loader.create_structured_text(category, issue, resolution)
    
    def ensure_index_initialized(self):
        """
        Ensure FAISS index is populated before search.
        Bootstraps from past tickets and approved feedback if empty.
        """
        if self.index is None or self.index.ntotal == 0:
            print("[INFO] FAISS index empty. Bootstrapping...")
            
            # Load past tickets
            from core.data_loader import load_tickets
            try:
                from pathlib import Path
                project_root = Path(__file__).parent.parent
                csv_path = project_root / "data" / "past_tickets.csv"
                
                if csv_path.exists():
                    past_tickets = load_tickets(str(csv_path))
                    
                    for ticket in past_tickets:
                        text = self._build_structured_text(
                            category=ticket["category"],
                            issue=ticket["subject"] + " " + ticket["description"],
                            resolution=ticket.get("resolution", "")
                        )
                        self.add_single_ticket(text, metadata=ticket)
            except Exception as e:
                print(f"[WARNING] Failed to load past tickets: {e}")
            
            # Load approved feedback
            try:
                from core.feedback_db import load_approved_feedback
                feedback_items = load_approved_feedback()
                
                for item in feedback_items:
                    text = self._build_structured_text(
                        category=item["category"],
                        issue=item["ticket_text"],
                        resolution=item["resolution"]
                    )
                    self.add_single_ticket(text, metadata=item)
            except Exception as e:
                print(f"[WARNING] Failed to load approved feedback: {e}")
            
            print(f"[INFO] FAISS bootstrapped with {self.index.ntotal} vectors.")
    
    def save_index(self, index_path: str, metadata_path: str):
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata pickle file
        """
        if self.index is None:
            raise RuntimeError("No index to save")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        self.logger.info(f"Saved index to {index_path} and metadata to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str):
        """
        Load FAISS index and metadata from disk.
        
        Args:
            index_path: Path to load FAISS index
            metadata_path: Path to load metadata pickle file
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self.logger.info(f"Loaded index with {len(self.metadata)} tickets")
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            "total_tickets": len(self.metadata),
            "embedding_dimension": self.embedding_dim,
            "index_created": self.index is not None
        }

# Global instance for easy access
_vector_store = None

def get_vector_store() -> TicketVectorStore:
    """Get or create the global vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = TicketVectorStore()
    return _vector_store

def search_similar_tickets(query_text: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
    """
    Convenience function to search similar tickets by text.
    
    Args:
        query_text: Query text to search for
        top_k: Number of similar tickets to return
        
    Returns:
        List of (metadata, similarity_score) tuples
    """
    from .embeddings import embed_text
    
    # Generate embedding for query text
    query_embedding = embed_text(query_text)
    
    # Search in vector store
    vector_store = get_vector_store()
    return vector_store.search_similar(query_embedding, top_k)
