"""
SQLite database for storing human feedback on ticket resolutions.
Enables persistent learning across system restarts.
"""

import sqlite3
import logging
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

class FeedbackDatabase:
    """
    SQLite database for managing ticket feedback and learning.
    Stores approved resolutions for future similarity matching.
    """
    
    def __init__(self, db_path: str = "feedback.db"):
        """
        Initialize the feedback database.
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
    
    def init_db(self):
        """Initialize the database and create tables if they don't exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Create ticket_feedback table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS ticket_feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        issue_text TEXT NOT NULL,
                        category TEXT NOT NULL,
                        resolution_text TEXT NOT NULL,
                        outcome TEXT NOT NULL CHECK (outcome IN ('success', 'failed')),
                        source TEXT NOT NULL CHECK (source IN ('manual', 'auto_correction', 'auto_confirmation')),
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                # Create index for faster queries
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_outcome ON ticket_feedback(outcome)
                ''')
                
                conn.commit()
                self.logger.info("Feedback database initialized successfully")
                
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {e}")
            raise
    
    def save_feedback(self, issue_text: str, category: str, resolution_text: str, outcome: str, source: str):
        """
        Save feedback for a ticket resolution.
        
        Args:
            issue_text: Original ticket text
            category: Ticket category
            resolution_text: Resolution text
            outcome: "success" or "failed"
            source: "manual", "auto_correction", or "auto_confirmation"
        """
        if outcome not in ['success', 'failed']:
            raise ValueError("Outcome must be 'success' or 'failed'")
        
        if source not in ['manual', 'auto_correction', 'auto_confirmation']:
            raise ValueError("Source must be 'manual', 'auto_correction', or 'auto_confirmation'")
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO ticket_feedback (issue_text, category, resolution_text, outcome, source)
                    VALUES (?, ?, ?, ?, ?)
                ''', (issue_text, category, resolution_text, outcome, source))
                
                conn.commit()
                self.logger.info(f"Saved feedback with outcome: {outcome}, source: {source}")
                
        except Exception as e:
            self.logger.error(f"Failed to save feedback: {e}")
            raise
    
    def load_approved_feedback(self) -> List[Dict]:
        """
        Load all successful feedback for learning.
        
        Returns:
            List of dictionaries with feedback data
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT issue_text, category, resolution_text, outcome, source, timestamp
                    FROM ticket_feedback
                    WHERE outcome = 'success'
                    ORDER BY timestamp DESC
                ''')
                
                rows = cursor.fetchall()
                
                feedback_list = []
                for row in rows:
                    feedback_list.append({
                        'description': row[0],  # issue_text -> description for compatibility
                        'category': row[1],
                        'resolution': row[2],  # resolution_text -> resolution for compatibility
                        'outcome': row[3],
                        'source': row[4],
                        'timestamp': row[5]
                    })
                
                self.logger.info(f"Loaded {len(feedback_list)} successful feedback items")
                return feedback_list
                
        except Exception as e:
            self.logger.error(f"Failed to load approved feedback: {e}")
            return []
    
    def get_feedback_stats(self) -> Dict:
        """
        Get statistics about feedback data.
        
        Returns:
            Dictionary with feedback statistics
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total,
                        SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) as success,
                        SUM(CASE WHEN outcome = 'failed' THEN 1 ELSE 0 END) as failed
                    FROM ticket_feedback
                """)
                
                result = cursor.fetchone()
                total = result[0] or 0
                success = result[1] or 0
                failed = result[2] or 0
                
                return {
                    'total_feedback': total,
                    'success_count': success,
                    'failed_count': failed,
                    'success_rate': success / total if total > 0 else 0.0
                }
                
        except Exception as e:
            self.logger.error(f"Failed to get feedback stats: {e}")
            return {
                'total_feedback': 0,
                'success_count': 0,
                'failed_count': 0,
                'success_rate': 0.0
            }
    
    def clear_all_feedback(self):
        """Clear all feedback from the database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM ticket_feedback")
                conn.commit()
                self.logger.info("All feedback cleared from database")
                
        except Exception as e:
            self.logger.error(f"Failed to clear feedback: {e}")
            raise

# Global instance for easy access
_feedback_db = None

def get_feedback_db() -> FeedbackDatabase:
    """Get or create the global feedback database instance."""
    global _feedback_db
    if _feedback_db is None:
        _feedback_db = FeedbackDatabase()
        _feedback_db.init_db()
    return _feedback_db

def init_feedback_database():
    """Initialize the feedback database."""
    db = get_feedback_db()
    return db.init_db()

def save_ticket_feedback(issue_text: str, category: str, resolution_text: str, outcome: str, source: str):
    """
    Convenience function to save ticket feedback.
    
    Args:
        issue_text: Original ticket text
        category: Ticket category
        resolution_text: Resolution text
        outcome: "success" or "failed"
        source: "manual", "auto_correction", or "auto_confirmation"
    """
    db = get_feedback_db()
    return db.save_feedback(issue_text, category, resolution_text, outcome, source)

def load_approved_feedback() -> List[Dict]:
    """
    Convenience function to load approved feedback.
    
    Returns:
        List of dictionaries with approved ticket data
    """
    db = get_feedback_db()
    return db.load_approved_feedback()
