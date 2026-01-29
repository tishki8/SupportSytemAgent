"""
Triage Agent for SmartSupport.
Responsible for ticket classification, urgency detection, and routing.
Uses TinyLlama for text classification and rule-based logic for routing.
"""

import logging
from typing import Dict
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.tinyllama_client import TinyLlamaClient
from core.rules import has_urgency_keywords, route_to_team_member

class TriageAgent:
    """
    Agent 1: Triage Agent
    - Classifies tickets into categories
    - Detects urgency levels
    - Routes tickets to appropriate team members
    """
    
    def __init__(self):
        """Initialize the Triage Agent with TinyLlama client."""
        self.llm_client = TinyLlamaClient()
        self.categories = ["Billing", "Technical", "Sales", "Account", "General"]
        self.logger = logging.getLogger(__name__)
        self.model_loaded = False
    
    def load_model(self):
        """Load TinyLlama model for classification."""
        if not self.model_loaded:
            success = self.llm_client.load_model()
            if success:
                self.model_loaded = True
                self.logger.info("TriageAgent: TinyLlama model loaded")
            else:
                raise RuntimeError("Failed to load TinyLlama model")
        return self.model_loaded
    
    def classify_category(self, text: str) -> str:
        """
        Classify ticket text into a category using TinyLlama.
        
        Args:
            text: Raw ticket text
            
        Returns:
            Category string (Billing, Technical, Sales, Account, General)
        """
        if not self.model_loaded:
            self.load_model()
        
        # Use TinyLlama for classification with deterministic prompt
        category = self.llm_client.classify_text(text, self.categories)
        
        # Validate category is in allowed list
        if category not in self.categories:
            self.logger.warning(f"Invalid category '{category}', defaulting to General")
            return "General"
        
        return category
    
    def detect_urgency(self, text: str) -> str:
        """
        Detect urgency level using keyword rules + TinyLlama confirmation.
        
        Args:
            text: Raw ticket text
            
        Returns:
            Urgency level (High or Low)
        """
        # Step 1: Check for urgency keywords (rule-based)
        has_keywords = has_urgency_keywords(text)
        
        # Step 2: Use TinyLlama for confirmation if keywords found
        if has_keywords:
            if not self.model_loaded:
                self.load_model()
            
            # Use TinyLlama's built-in urgency detection
            llm_urgency = self.llm_client.detect_urgency(text)
            
            # Trust LLM confirmation for keyword matches
            if llm_urgency == "High":
                return "High"
        
        # Step 3: If no keywords or LLM says low urgency, return Low
        return "Low"
    
    def route_ticket(self, category: str, urgency: str) -> str:
        """
        Route ticket to appropriate team member based on category and urgency.
        
        Args:
            category: Ticket category
            urgency: Urgency level
            
        Returns:
            Assigned team member name
        """
        # Use rule-based routing from core.rules
        assigned_to = route_to_team_member(category, urgency)
        
        self.logger.info(f"Routed {category} ticket ({urgency} urgency) to {assigned_to}")
        return assigned_to
    
    def process_ticket(self, text: str) -> Dict[str, str]:
        """
        Process a complete ticket through the triage pipeline.
        
        Args:
            text: Raw ticket text
            
        Returns:
            Dictionary with category, urgency, and assigned_to
        """
        try:
            # Step 1: Classify category
            category = self.classify_category(text)
            
            # Step 2: Detect urgency
            urgency = self.detect_urgency(text)
            
            # Step 3: Route to team member
            assigned_to = self.route_ticket(category, urgency)
            
            result = {
                "category": category,
                "urgency": urgency,
                "assigned_to": assigned_to
            }
            
            self.logger.info(f"Processed ticket: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing ticket: {e}")
            # Fallback to safe defaults
            return {
                "category": "General",
                "urgency": "Low", 
                "assigned_to": "bob"
            }
    
    def unload_model(self):
        """Unload TinyLlama model from memory."""
        if self.model_loaded:
            self.llm_client.unload_model()
            self.model_loaded = False
            self.logger.info("TriageAgent: Model unloaded")

# Global instance for easy access
_triage_agent = None

def get_triage_agent() -> TriageAgent:
    """Get or create the global triage agent instance."""
    global _triage_agent
    if _triage_agent is None:
        _triage_agent = TriageAgent()
    return _triage_agent

def process_ticket_triage(text: str) -> Dict[str, str]:
    """
    Convenience function to process a ticket through triage.
    
    Args:
        text: Raw ticket text
        
    Returns:
        Dictionary with category, urgency, and assigned_to
    """
    agent = get_triage_agent()
    return agent.process_ticket(text)
