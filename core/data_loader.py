"""
Data loader module for loading and processing support ticket data from CSV files.
Handles text cleaning, normalization, and structured data preparation.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Optional
import logging

class TicketDataLoader:
    """
    Data loader for support tickets from CSV files.
    Cleans and normalizes text data for embedding generation.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def normalize_text_for_embedding(self, text: str) -> str:
        """
        Normalize text for embedding generation (shared function for indexing and querying).
        
        Args:
            text: Raw text string
            
        Returns:
            Normalized text string
        """
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Collapse extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def create_structured_text(self, category: str, issue_text: str, resolution: str = "") -> str:
        """
        Create structured text format for embeddings.
        
        Args:
            category: Ticket category
            issue_text: Issue description
            resolution: Resolution text (for indexing only)
            
        Returns:
            Structured text string
        """
        normalized_category = self.normalize_text_for_embedding(category)
        normalized_issue = self.normalize_text_for_embedding(issue_text)
        
        if resolution:
            normalized_resolution = self.normalize_text_for_embedding(resolution)
            return f"Category: {normalized_category}. Issue: {normalized_issue}. Resolution: {normalized_resolution}"
        else:
            return f"Category: {normalized_category}. Issue: {normalized_issue}"
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text for embedding generation.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        return self.normalize_text_for_embedding(text)
    
    def load_tickets_from_csv(self, csv_path: str) -> List[Dict]:
        """
        Load support tickets from CSV file.
        
        Expected CSV columns:
        - ticket_id: Unique identifier
        - subject: Ticket subject line
        - description: Full ticket description
        - category: Ticket category (Billing, Technical, Sales, Account, General)
        - resolution: How the ticket was resolved
        - resolved_successfully: Boolean indicating successful resolution
        
        Args:
            csv_path: Path to the CSV file
            
        Returns:
            List of ticket dictionaries with cleaned text
        """
        try:
            self.logger.info(f"Loading tickets from {csv_path}")
            
            # Load CSV
            df = pd.read_csv(csv_path)
            
            # Validate required columns
            required_columns = ['ticket_id', 'subject', 'description', 'category', 'resolution', 'resolved_successfully']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Convert to list of dictionaries
            tickets = []
            for _, row in df.iterrows():
                # Combine subject and description for issue text
                issue_text = f"{row['subject']} {row['description']}"
                
                # Create structured text for embedding
                structured_text = self.create_structured_text(
                    category=str(row['category']),
                    issue_text=issue_text,
                    resolution=str(row['resolution'])
                )
                
                # Also keep cleaned combined text for display purposes
                cleaned_text = self.clean_text(issue_text)
                
                ticket = {
                    'ticket_id': str(row['ticket_id']),
                    'subject': str(row['subject']),
                    'description': str(row['description']),
                    'combined_text': cleaned_text,
                    'structured_text': structured_text,  # New field for embeddings
                    'category': str(row['category']),
                    'resolution': str(row['resolution']),
                    'resolved_successfully': bool(row['resolved_successfully'])
                }
                tickets.append(ticket)
            
            self.logger.info(f"Loaded {len(tickets)} tickets successfully")
            return tickets
            
        except Exception as e:
            self.logger.error(f"Failed to load tickets from CSV: {e}")
            raise
    
    def get_ticket_statistics(self, tickets: List[Dict]) -> Dict:
        """
        Generate statistics about the loaded tickets.
        
        Args:
            tickets: List of ticket dictionaries
            
        Returns:
            Dictionary with ticket statistics
        """
        if not tickets:
            return {"total_tickets": 0}
        
        df = pd.DataFrame(tickets)
        
        stats = {
            "total_tickets": len(tickets),
            "categories": df['category'].value_counts().to_dict(),
            "success_rate": df['resolved_successfully'].mean(),
            "avg_text_length": df['combined_text'].str.len().mean()
        }
        
        return stats
    
    def filter_tickets(self, tickets: List[Dict], category: Optional[str] = None, 
                      successful_only: bool = False) -> List[Dict]:
        """
        Filter tickets based on criteria.
        
        Args:
            tickets: List of ticket dictionaries
            category: Filter by specific category (optional)
            successful_only: Only include successfully resolved tickets
            
        Returns:
            Filtered list of tickets
        """
        filtered_tickets = tickets.copy()
        
        if category:
            filtered_tickets = [t for t in filtered_tickets if t['category'] == category]
        
        if successful_only:
            filtered_tickets = [t for t in filtered_tickets if t['resolved_successfully']]
        
        return filtered_tickets

# Global instance for easy access
_data_loader = None

def get_data_loader() -> TicketDataLoader:
    """Get or create the global data loader instance."""
    global _data_loader
    if _data_loader is None:
        _data_loader = TicketDataLoader()
    return _data_loader

def load_tickets(csv_path: str) -> List[Dict]:
    """
    Convenience function to load tickets from CSV.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        List of ticket dictionaries
    """
    loader = get_data_loader()
    return loader.load_tickets_from_csv(csv_path)
