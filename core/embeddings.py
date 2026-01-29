"""
Embeddings module for generating text embeddings using sentence-transformers.
Uses CPU-friendly small models for efficient local processing.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
import logging
from typing import List, Union

class EmbeddingGenerator:
    """
    Wrapper class for sentence-transformers to generate text embeddings.
    Optimized for CPU usage with small, efficient models.
    """
    
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformers model.
                       all-MiniLM-L6-v2 is small (22MB) and fast.
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
        self.logger = logging.getLogger(__name__)
    
    def load_model(self):
        """Load the sentence-transformers model."""
        try:
            self.logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device='cpu')
            self.logger.info("Embedding model loaded successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load embedding model: {e}")
            return False
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text string.
        
        Args:
            text: Input text to embed
            
        Returns:
            numpy array of shape (embedding_dim,)
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            self.logger.error(f"Failed to generate embedding: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True, batch_size=32)
            return embeddings
        except Exception as e:
            self.logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalize embeddings to unit vectors for cosine similarity.
        
        Args:
            embeddings: Input embeddings to normalize
            
        Returns:
            Normalized embeddings
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        return embeddings / norms
    
    def unload_model(self):
        """Unload model from memory."""
        if self.model:
            del self.model
            self.model = None
        self.logger.info("Embedding model unloaded from memory")

# Global instance for easy access
_embedding_generator = None

def get_embedding_generator() -> EmbeddingGenerator:
    """Get or create the global embedding generator instance."""
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    return _embedding_generator

def embed_text(text: str) -> np.ndarray:
    """
    Convenience function to embed a single text string.
    
    Args:
        text: Input text to embed
        
    Returns:
        Normalized embedding vector
    """
    generator = get_embedding_generator()
    if not generator.model:
        generator.load_model()
    
    embedding = generator.embed_text(text)
    return generator.normalize_embeddings(embedding.reshape(1, -1))[0]

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Convenience function to embed multiple texts.
    
    Args:
        texts: List of input texts to embed
        
    Returns:
        Normalized embeddings matrix
    """
    generator = get_embedding_generator()
    if not generator.model:
        generator.load_model()
    
    embeddings = generator.embed_texts(texts)
    return generator.normalize_embeddings(embeddings)
