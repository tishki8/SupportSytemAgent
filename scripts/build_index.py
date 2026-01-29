#!/usr/bin/env python3
"""
Script to build FAISS index from past support tickets.
This is a one-time script that loads CSV data, generates embeddings,
and saves the FAISS index for fast similarity search.
"""

import sys
import os
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.data_loader import load_tickets
from core.embeddings import get_embedding_generator
from core.vector_store import get_vector_store

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def build_vector_index():
    """Build and save the vector index from CSV data."""
    print("Building SmartSupport Vector Index")
    print("=" * 50)
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Paths
    csv_path = project_root / "data" / "past_tickets.csv"
    index_path = project_root / "data" / "ticket_index.faiss"
    metadata_path = project_root / "data" / "ticket_metadata.pkl"
    
    try:
        # Step 1: Load tickets from CSV
        print(f"\n📂 Loading tickets from {csv_path}")
        tickets = load_tickets(str(csv_path))
        print(f"✅ Loaded {len(tickets)} tickets")
        
        # Step 2: Initialize embedding generator
        print("\n🧠 Loading embedding model...")
        embedding_gen = get_embedding_generator()
        if not embedding_gen.load_model():
            print("❌ Failed to load embedding model")
            return False
        print("✅ Embedding model loaded")
        
        # Step 3: Generate embeddings for all tickets
        print(f"\n🔢 Generating embeddings for {len(tickets)} tickets...")
        
        # Use structured text for better similarity matching
        ticket_texts = [ticket['structured_text'] for ticket in tickets]
        embeddings = embedding_gen.embed_texts(ticket_texts)
        print(f"✅ Generated embeddings with shape: {embeddings.shape}")
        
        # Step 4: Build FAISS index
        print("\n📚 Building FAISS index...")
        vector_store = get_vector_store()
        
        # Add embeddings with metadata
        vector_store.add_embeddings(embeddings, tickets)
        print("✅ FAISS index built successfully")
        
        # Step 5: Save index and metadata
        print(f"\n💾 Saving index to {index_path}")
        vector_store.save_index(str(index_path), str(metadata_path))
        print("✅ Index and metadata saved")
        
        # Print statistics
        stats = vector_store.get_stats()
        print(f"\n📊 Index Statistics:")
        print(f"   Total tickets: {stats['total_tickets']}")
        print(f"   Embedding dimension: {stats['embedding_dimension']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to build index: {e}")
        print(f"❌ Error: {e}")
        return False
    
    finally:
        # Cleanup
        if 'embedding_gen' in locals():
            embedding_gen.unload_model()
            print("\n🧹 Embedding model unloaded from memory")

def validate_index():
    """Validate the built index with sample queries."""
    print("\n" + "=" * 50)
    print("Validating Vector Index")
    print("=" * 50)
    
    try:
        # Load the saved index
        project_root = Path(__file__).parent.parent
        index_path = project_root / "data" / "ticket_index.faiss"
        metadata_path = project_root / "data" / "ticket_metadata.pkl"
        
        vector_store = get_vector_store()
        vector_store.load_index(str(index_path), str(metadata_path))
        
        # Sample queries for testing
        sample_queries = [
            "I can't log into my account",
            "My credit card was charged twice", 
            "The system crashes when I export reports",
            "I want to upgrade my subscription",
            "Need to change my profile information"
        ]
        
        print("\n🔍 Testing similarity search with sample queries:")
        
        for i, query in enumerate(sample_queries, 1):
            print(f"\n--- Query {i}: '{query}' ---")
            
            # Load embedding model for query
            from core.embeddings import get_embedding_generator
            embedding_gen = get_embedding_generator()
            embedding_gen.load_model()
            
            # Generate query embedding
            from core.embeddings import embed_text
            query_embedding = embed_text(query)
            
            # Search similar tickets
            results = vector_store.search_similar(query_embedding, top_k=3)
            
            for j, (metadata, similarity) in enumerate(results, 1):
                print(f"  {j}. Similarity: {similarity:.3f}")
                print(f"     Category: {metadata['category']}")
                print(f"     Subject: {metadata['subject']}")
                print(f"     Resolution: {metadata['resolution'][:100]}...")
                print()
            
            # Unload model to save memory
            embedding_gen.unload_model()
        
        print("✅ Index validation completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        return False

def main():
    """Main function to build and validate the index."""
    print("SmartSupport - Index Builder")
    print("This script builds the FAISS vector index from past tickets.")
    print()
    
    # Build the index
    if not build_vector_index():
        print("\n❌ Index building failed!")
        return False
    
    # Validate the index
    if not validate_index():
        print("\n❌ Index validation failed!")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 SUCCESS: Vector index built and validated!")
    print("You can now use the retrieval system for SmartSupport.")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
