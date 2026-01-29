"""
Business rules and routing logic for SmartSupport.
Defines team member mappings, senior staff, and routing rules.
"""

from typing import Dict, List, Set
from collections import defaultdict

# Category to team member mapping
CATEGORY_TEAM_MAPPING = {
    "Billing": ["alice", "bob"],
    "Technical": ["charlie", "diana", "eve"],
    "Sales": ["frank", "grace"],
    "Account": ["alice", "henry"],
    "General": ["bob", "diana"]
}

# Senior team members (for high urgency overrides)
SENIOR_TEAM_MEMBERS = {
    "bob", "charlie", "frank", "alice"
}

# Keywords that indicate high urgency
URGENCY_KEYWORDS = {
    "urgent", "asap", "immediately", "emergency", "critical",
    "cannot access", "can't access", "unable to access", "locked out",
    "system down", "not working", "broken", "crashed", "failed",
    "production", "live", "customers affected", "losing money",
    "deadline", "critical issue", "showstopper", "blocker"
}

class TeamWorkloadTracker:
    """
    Tracks ticket assignments per team member for workload balancing.
    Uses in-memory storage for simplicity.
    """
    
    def __init__(self):
        # Initialize ticket counts for all team members
        self.ticket_counts = defaultdict(int)
        self._initialize_all_members()
    
    def _initialize_all_members(self):
        """Initialize ticket count for all team members to zero."""
        all_members = set()
        for members in CATEGORY_TEAM_MAPPING.values():
            all_members.update(members)
        
        for member in all_members:
            self.ticket_counts[member] = 0
    
    def get_ticket_count(self, team_member: str) -> int:
        """Get current ticket count for a team member."""
        return self.ticket_counts.get(team_member, 0)
    
    def assign_ticket(self, team_member: str):
        """Increment ticket count for assigned team member."""
        self.ticket_counts[team_member] += 1
    
    def get_least_busy_member(self, team_members: List[str]) -> str:
        """
        Find the team member with the lowest ticket count.
        
        Args:
            team_members: List of eligible team members
            
        Returns:
            Team member with the lowest workload
        """
        if not team_members:
            raise ValueError("No team members provided")
        
        # Find member with minimum ticket count
        least_busy = min(team_members, key=lambda x: self.get_ticket_count(x))
        return least_busy
    
    def get_workload_summary(self) -> Dict[str, int]:
        """Get current workload for all team members."""
        return dict(self.ticket_counts)
    
    def reset_workload(self):
        """Reset all ticket counts to zero (for testing)."""
        self._initialize_all_members()

# Global workload tracker instance
_workload_tracker = TeamWorkloadTracker()

def get_workload_tracker() -> TeamWorkloadTracker:
    """Get the global workload tracker instance."""
    return _workload_tracker

def get_eligible_team_members(category: str) -> List[str]:
    """
    Get team members who can handle a specific category.
    
    Args:
        category: Ticket category
        
    Returns:
        List of eligible team members
    """
    return CATEGORY_TEAM_MAPPING.get(category, ["bob"])  # Default to bob for unknown categories

def is_senior_member(team_member: str) -> bool:
    """
    Check if a team member is senior staff.
    
    Args:
        team_member: Team member name
        
    Returns:
        True if senior member, False otherwise
    """
    return team_member in SENIOR_TEAM_MEMBERS

def has_urgency_keywords(text: str) -> bool:
    """
    Check if text contains urgency-indicating keywords.
    
    Args:
        text: Input text to analyze
        
    Returns:
        True if urgency keywords found, False otherwise
    """
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in URGENCY_KEYWORDS)

def route_to_team_member(category: str, urgency: str) -> str:
    """
    Route ticket to appropriate team member based on category and urgency.
    
    Args:
        category: Ticket category
        urgency: Urgency level (High/Low)
        
    Returns:
        Assigned team member name
    """
    tracker = get_workload_tracker()
    eligible_members = get_eligible_team_members(category)
    
    # Calculate routing score for each eligible member
    best_member = None
    best_score = -1
    
    for member in eligible_members:
        # Routing score formula
        workload_score = 1 / (tracker.get_ticket_count(member) + 1)  # Workload balancing
        seniority_bonus = 0.3 if is_senior_member(member) else 0.0    # Seniority preference
        category_match_bonus = 0.1  # All members get category match bonus
        
        # Urgency modifier - seniors get extra bonus for high urgency
        urgency_bonus = 0.2 if (urgency == "High" and is_senior_member(member)) else 0.0
        
        routing_score = workload_score + seniority_bonus + category_match_bonus + urgency_bonus
        
        # Add small randomness to make it feel more dynamic
        import random
        routing_score += random.uniform(0, 0.1)
        
        if routing_score > best_score:
            best_score = routing_score
            best_member = member
    
    # Increment ticket count for assigned member
    tracker.assign_ticket(best_member)
    
    return best_member
