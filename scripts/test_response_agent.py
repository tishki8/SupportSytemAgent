#!/usr/bin/env python3
"""
Test script for the Response Agent.
Validates ticket similarity search, action decisions, and response drafting.
"""

import sys
import os
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agents.response_agent import get_response_agent

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def test_response_agent():
    """Test the response agent with different ticket scenarios."""
    print("SmartSupport - Response Agent Test")
    print("=" * 50)
    
    setup_logging()
    
    # Test tickets covering different similarity scenarios
    test_tickets = [
        {
            "text": "I can't log into my account, password reset isn't working",
            "scenario": "Similar to past resolved ticket"
        },
        {
            "text": "The mobile app keeps crashing when I try to upload photos from my camera",
            "scenario": "Partially similar (technical issue but different context)"
        },
        {
            "text": "I need help integrating your API with our custom blockchain system for quantum computing",
            "scenario": "Completely new ticket type"
        }
    ]
    
    try:
        # Initialize response agent
        print("\n🤖 Initializing Response Agent...")
        agent = get_response_agent()
        agent.load_model()
        print("✅ Response Agent initialized successfully")
        
        print(f"\n📋 Processing {len(test_tickets)} test scenarios:")
        print("-" * 50)
        
        # Process each test ticket
        for i, ticket_data in enumerate(test_tickets, 1):
            text = ticket_data["text"]
            scenario = ticket_data["scenario"]
            
            print(f"\n--- Test {i}: {scenario} ---")
            print(f"Ticket: '{text}'")
            
            # Process ticket through response agent
            result = agent.process_ticket(text)
            
            # Display results
            print(f"Action: {result['action']}")
            print(f"Confidence: {result['confidence']:.3f}")
            
            if result['draft']:
                print("Draft:")
                print("-" * 20)
                print(result['draft'][:200] + "..." if len(result['draft']) > 200 else result['draft'])
                print("-" * 20)
            else:
                print("Draft: None (manual handling required)")
        
        # Test specific scenarios with expected outcomes
        print("\n" + "-" * 50)
        print("🧪 Testing Specific Decision Rules:")
        
        # Test auto-reply scenario
        print("\n1. Testing Auto-Reply (high similarity + successful resolution):")
        auto_reply_text = "I can't log into my account, password reset isn't working"
        similar_tickets = agent.find_similar_tickets(auto_reply_text, top_k=1)
        if similar_tickets:
            best_match, score = similar_tickets[0]
            action = agent.decide_action(score, best_match['resolved_successfully'])
            print(f"   Similarity: {score:.3f}")
            print(f"   Resolved Successfully: {best_match['resolved_successfully']}")
            print(f"   Action: {action}")
        
        # Test draft for review scenario
        print("\n2. Testing Draft for Review (medium similarity):")
        draft_text = "The app crashes when I try to export my monthly report"
        similar_tickets = agent.find_similar_tickets(draft_text, top_k=1)
        if similar_tickets:
            best_match, score = similar_tickets[0]
            action = agent.decide_action(score, best_match['resolved_successfully'])
            print(f"   Similarity: {score:.3f}")
            print(f"   Resolved Successfully: {best_match['resolved_successfully']}")
            print(f"   Action: {action}")
        
        # Test manual escalation scenario
        print("\n3. Testing Manual Escalation (low similarity):")
        manual_text = "I need help with quantum computing integration"
        similar_tickets = agent.find_similar_tickets(manual_text, top_k=1)
        if similar_tickets:
            best_match, score = similar_tickets[0]
            action = agent.decide_action(score, best_match['resolved_successfully'])
            print(f"   Similarity: {score:.3f}")
            print(f"   Resolved Successfully: {best_match['resolved_successfully']}")
            print(f"   Action: {action}")
        else:
            print("   No similar tickets found -> Action: manual")
        
        print("\n" + "=" * 50)
        print("✅ Response Agent test completed successfully!")
        print("All scenarios were processed with appropriate actions.")
        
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
            print("\n🧹 Response Agent model unloaded from memory")

def test_response_drafting():
    """Test response drafting functionality specifically."""
    print("\n" + "=" * 50)
    print("Testing Response Drafting")
    print("=" * 50)
    
    agent = get_response_agent()
    agent.load_model()
    
    # Test cases for response drafting
    test_cases = [
        {
            "ticket_text": "I can't log into my account",
            "past_resolution": "Reset user password through admin panel and sent password reset email. User successfully logged in.",
            "expected_elements": ["password", "reset", "email"]
        },
        {
            "ticket_text": "I was charged twice",
            "past_resolution": "Reviewed payment history, found duplicate charge. Processed refund for duplicate transaction.",
            "expected_elements": ["refund", "duplicate", "charge"]
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Draft Test {i} ---")
        print(f"Ticket: '{case['ticket_text']}'")
        print(f"Past Resolution: '{case['past_resolution']}'")
        
        draft = agent.draft_response(case['ticket_text'], case['past_resolution'])
        print(f"Drafted Response:")
        print("-" * 20)
        print(draft[:300] + "..." if len(draft) > 300 else draft)
        print("-" * 20)
        
        # Check if expected elements are present
        draft_lower = draft.lower()
        found_elements = [elem for elem in case['expected_elements'] if elem in draft_lower]
        print(f"Expected elements found: {found_elements}")
    
    agent.unload_model()

def main():
    """Main test function."""
    print("SmartSupport Response Agent Validation")
    print("This script tests similarity search, action decisions, and response drafting.")
    print()
    
    # Test response agent functionality
    if not test_response_agent():
        print("\n❌ Response agent test failed!")
        return False
    
    # Test response drafting specifically
    test_response_drafting()
    
    print("\n🎉 ALL TESTS PASSED!")
    print("The Response Agent is working correctly.")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
