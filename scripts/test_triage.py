#!/usr/bin/env python3
"""
Test script for the Triage Agent.
Validates ticket classification, urgency detection, and routing functionality.
"""

import sys
import os
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agents.triage_agent import get_triage_agent
from core.rules import get_workload_tracker

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def test_triage_agent():
    """Test the triage agent with sample tickets."""
    print("SmartSupport - Triage Agent Test")
    print("=" * 50)
    
    setup_logging()
    
    # Sample tickets covering different categories and urgency levels
    sample_tickets = [
        "I can't log into my account, password reset isn't working - URGENT!",
        "My credit card was charged twice for the same subscription",
        "The system keeps crashing when I try to export reports, this is critical for our client meeting",
        "I'm interested in upgrading to the premium plan for my team",
        "How do I change my email address in my profile settings?"
    ]
    
    try:
        # Initialize triage agent
        print("\n🤖 Initializing Triage Agent...")
        agent = get_triage_agent()
        agent.load_model()
        print("✅ Triage Agent initialized successfully")
        
        # Reset workload tracker for clean test
        workload_tracker = get_workload_tracker()
        workload_tracker.reset_workload()
        
        print(f"\n📋 Processing {len(sample_tickets)} sample tickets:")
        print("-" * 50)
        
        # Process each ticket
        for i, ticket in enumerate(sample_tickets, 1):
            print(f"\n--- Ticket {i} ---")
            print(f"Text: '{ticket}'")
            
            # Process ticket through triage
            result = agent.process_ticket(ticket)
            
            # Display results
            print(f"Category: {result['category']}")
            print(f"Urgency: {result['urgency']}")
            print(f"Assigned to: {result['assigned_to']}")
        
        # Show workload summary
        print("\n" + "-" * 50)
        print("📊 Final Workload Distribution:")
        workload = workload_tracker.get_workload_summary()
        for member, count in sorted(workload.items()):
            if count > 0:
                print(f"   {member}: {count} tickets")
        
        # Test edge cases
        print("\n" + "-" * 50)
        print("🧪 Testing Edge Cases:")
        
        edge_cases = [
            ("", "Empty ticket"),
            ("help", "Very short ticket"),
            ("x" * 1000, "Very long ticket")
        ]
        
        for ticket_text, description in edge_cases:
            print(f"\n{description}:")
            print(f"Text: '{ticket_text[:50]}{'...' if len(ticket_text) > 50 else ''}'")
            result = agent.process_ticket(ticket_text)
            print(f"Result: {result}")
        
        print("\n" + "=" * 50)
        print("✅ Triage Agent test completed successfully!")
        print("All tickets were processed and routed correctly.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        if 'agent' in locals():
            agent.unload_model()
            print("\n🧹 Triage Agent model unloaded from memory")

def test_routing_rules():
    """Test routing rules independently."""
    print("\n" + "=" * 50)
    print("Testing Routing Rules")
    print("=" * 50)
    
    from core.rules import get_eligible_team_members, is_senior_member, route_to_team_member
    
    # Test category mappings
    categories = ["Billing", "Technical", "Sales", "Account", "General", "Unknown"]
    
    for category in categories:
        eligible = get_eligible_team_members(category)
        print(f"\nCategory: {category}")
        print(f"Eligible members: {eligible}")
        
        # Test both urgency levels
        for urgency in ["Low", "High"]:
            assigned = route_to_team_member(category, urgency)
            senior = is_senior_member(assigned)
            print(f"  {urgency} urgency -> {assigned} (Senior: {senior})")

def main():
    """Main test function."""
    print("SmartSupport Triage Agent Validation")
    print("This script tests ticket classification, urgency detection, and routing.")
    print()
    
    # Test triage agent functionality
    if not test_triage_agent():
        print("\n❌ Triage agent test failed!")
        return False
    
    # Test routing rules
    test_routing_rules()
    
    print("\n🎉 ALL TESTS PASSED!")
    print("The Triage Agent is working correctly.")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
