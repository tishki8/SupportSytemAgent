"""
Response Agent for SmartSupport.
Responsible for finding similar past tickets and drafting responses.
Uses FAISS retrieval and TinyLlama for response rewriting.
"""

import logging
from typing import Dict, List, Optional, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.tinyllama_client import TinyLlamaClient
from core.vector_store import get_vector_store, search_similar_tickets

class ResponseAgent:
    """
    Agent 2: Response Agent
    - Retrieves similar past tickets using FAISS
    - Decides on action (auto-reply, draft review, manual)
    - Drafts responses using TinyLlama rewriting
    """
    
    def __init__(self):
        """Initialize the Response Agent with TinyLlama client."""
        self.llm_client = TinyLlamaClient()
        self.logger = logging.getLogger(__name__)
        self.model_loaded = False
        self.vector_store = None
    
    def load_model(self):
        """Load TinyLlama model for response rewriting."""
        if not self.model_loaded:
            success = self.llm_client.load_model()
            if success:
                self.model_loaded = True
                self.logger.info("ResponseAgent: TinyLlama model loaded")
            else:
                raise RuntimeError("Failed to load TinyLlama model")
        return self.model_loaded
    
    def load_vector_store(self):
        """Load FAISS vector store with past tickets and approved feedback."""
        if self.vector_store is None:
            try:
                from pathlib import Path
                project_root = Path(__file__).parent.parent
                index_path = project_root / "data" / "ticket_index.faiss"
                metadata_path = project_root / "data" / "ticket_metadata.pkl"
                
                self.vector_store = get_vector_store()
                self.vector_store.load_index(str(index_path), str(metadata_path))
                self.logger.info("ResponseAgent: Vector store loaded")
                
                # Load approved feedback and add to vector store
                self._load_feedback_into_vector_store()
                
            except Exception as e:
                self.logger.error(f"Failed to load vector store: {e}")
                raise RuntimeError("Vector store not available. Run build_index.py first.")
    
    def _load_feedback_into_vector_store(self):
        """Load approved feedback from SQLite and add to vector store."""
        try:
            from core.feedback_db import load_approved_feedback
            from core.data_loader import get_data_loader
            
            # Load approved feedback
            approved_feedback = load_approved_feedback()
            
            if not approved_feedback:
                self.logger.info("No approved feedback found to load")
                return
            
            # Get data loader for text processing
            data_loader = get_data_loader()
            
            # Add each approved feedback to vector store
            for feedback_item in approved_feedback:
                # Create structured text for embedding
                structured_text = data_loader.create_structured_text(
                    category=feedback_item['category'],
                    issue_text=feedback_item['description'],
                    resolution=feedback_item['resolution']
                )
                
                # Add to vector store
                self.vector_store.add_single_ticket(structured_text, feedback_item)
            
            self.logger.info(f"Loaded {len(approved_feedback)} approved feedback items into vector store")
            
        except Exception as e:
            self.logger.warning(f"Failed to load feedback into vector store: {e}")
            # Don't raise - this is optional functionality
    
    def find_similar_tickets(self, text: str, predicted_category: str, top_k: int = 3) -> List[Dict]:
        """
        Find similar past tickets using FAISS search with structured text.
        Returns top K solutions ranked by similarity + outcome.
        
        Args:
            text: Current ticket text
            predicted_category: Category from triage agent
            top_k: Number of similar tickets to retrieve
            
        Returns:
            List of solution dictionaries with ranking scores
        """
        if self.vector_store is None:
            self.load_vector_store()
        
        # Check if FAISS index is empty and return graceful response
        if self.vector_store.index.ntotal == 0:
            return []
        
        # Create structured query text for better similarity matching
        from core.data_loader import get_data_loader
        data_loader = get_data_loader()
        structured_query = data_loader.create_structured_text(
            category=predicted_category,
            issue_text=text
        )
        
        # Use the convenience function for search with structured query
        results = search_similar_tickets(structured_query, top_k)
        
        # Rank solutions by similarity + outcome bonus
        ranked_solutions = []
        for metadata, similarity_score in results:
            # Get outcome from metadata if available
            outcome = metadata.get('outcome', 'unknown')
            
            # Calculate ranking score
            score = similarity_score
            if outcome == 'success':
                score += 0.2
            elif outcome == 'failed':
                score -= 0.2
            
            ranked_solutions.append({
                'metadata': metadata,
                'similarity_score': similarity_score,
                'outcome': outcome,
                'ranking_score': score,
                'resolution_text': metadata.get('resolution', metadata.get('resolution_text', ''))
            })
        
        # Sort by ranking score (highest first)
        ranked_solutions.sort(key=lambda x: x['ranking_score'], reverse=True)
        
        self.logger.info(f"Found {len(ranked_solutions)} ranked solutions for query")
        return ranked_solutions
    
    def decide_action(self, similarity_score: float, resolved_successfully: bool) -> str:
        """
        Decide what action to take based on similarity and resolution success.
        
        Args:
            similarity_score: Cosine similarity score (0-1)
            resolved_successfully: Whether the similar ticket was resolved successfully
            
        Returns:
            Action string: "auto_reply", "draft_for_review", or "manual"
        """
        # More realistic calibrated thresholds
        if similarity_score < 0.4:
            return "manual"
        elif similarity_score < 0.65:
            return "draft_for_review"
        else:
            return "auto_reply"
    
    def draft_response(self, ticket_text: str, past_resolution: str) -> str:
        """
        Draft a response by rewriting past resolution for current context.
        
        Args:
            ticket_text: Current ticket text
            past_resolution: Resolution from similar past ticket
            
        Returns:
            Drafted response as professional support email
        """
        if not self.model_loaded:
            self.load_model()
        
        # Use TinyLlama to rewrite the past resolution
        # Keep prompt short and focused on rewriting, not generating new content
        rewritten = self.llm_client.rewrite_response(past_resolution, ticket_text)
        
        # Format as a professional email if not already formatted
        if not rewritten.startswith(("Hello", "Hi", "Dear")):
            response = f"""Hello,

Thank you for reaching out to our support team.

{rewritten}

If you have any further questions or if the issue persists, please don't hesitate to contact us again.

Best regards,
SmartSupport Team"""
        else:
            response = rewritten
        
        return response
    
    def process_ticket(self, text: str, predicted_category: str) -> Dict[str, Optional[object]]:
        """
        Process a ticket through the response agent pipeline.
        
        Args:
            text: Current ticket text
            predicted_category: Category from triage agent
            
        Returns:
            Dictionary with action, confidence, draft, and explainability info
        """
        try:
            # Step 1: Find similar past tickets using structured text
            ranked_solutions = self.find_similar_tickets(text, predicted_category, top_k=3)
            
            if not ranked_solutions:
                # No similar tickets found or index empty
                return {
                    "action": "manual",
                    "confidence": 0.0,
                    "draft": None,
                    "top_match": None,
                    "similarity": 0.0,
                    "reason": "No prior knowledge available",
                    "all_solutions": []
                }
            
            # Step 2: Get the best ranked solution
            best_solution = ranked_solutions[0]
            best_score = best_solution['ranking_score']
            similarity_score = best_solution['similarity_score']
            resolution_text = best_solution['resolution_text']
            outcome = best_solution['outcome']
            
            # Step 3: Decide on action using calibrated thresholds
            action = self.decide_action(best_score, outcome == 'success')
            
            # Step 4: Draft response if needed
            draft = None
            if action != "manual":
                draft = self.draft_response(text, resolution_text)
            
            return {
                "action": action,
                "confidence": best_score,
                "draft": draft,
                "top_match": resolution_text,
                "similarity": similarity_score,
                "reason": f"Based on similar {outcome} ticket",
                "all_solutions": ranked_solutions
            }
            
        except Exception as e:
            self.logger.error(f"Error processing ticket: {e}")
            # Fallback to manual handling
            return {
                "action": "manual",
                "confidence": 0.0,
                "draft": None,
                "top_match": None,
                "similarity": 0.0,
                "reason": "Processing error occurred",
                "all_solutions": []
            }
    
    def unload_model(self):
        """Unload TinyLlama model from memory."""
        if self.model_loaded:
            self.llm_client.unload_model()
            self.model_loaded = False
            self.logger.info("ResponseAgent: Model unloaded")

# Global instance for easy access
_response_agent = None

def get_response_agent() -> ResponseAgent:
    """Get or create the global response agent instance."""
    global _response_agent
    if _response_agent is None:
        _response_agent = ResponseAgent()
    return _response_agent

def process_ticket_response(text: str, predicted_category: str) -> Dict[str, Optional[object]]:
    """
    Convenience function to process a ticket through response agent.
    
    Args:
        text: Current ticket text
        predicted_category: Category from triage agent
        
    Returns:
        Dictionary with action, confidence, draft, and explainability info
    """
    agent = get_response_agent()
    return agent.process_ticket(text, predicted_category)
