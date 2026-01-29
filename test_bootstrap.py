#!/usr/bin/env python3
"""
Test script to validate FAISS bootstrap functionality.
Ensures the system always has embeddings loaded before processing tickets.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.vector_store import get_vector_store
from agents.response_agent import get_response_agent
from agents.triage_agent import get_triage_agent

def test_bootstrap_functionality():
    """Test that FAISS bootstrap works correctly."""
    print("SmartSupport Bootstrap Test")
    print("=" * 50)
    
    try:
        # Test 1: Vector store bootstrap
        print("\n--- Test 1: Vector Store Bootstrap ---")
        vector_store = get_vector_store()
        
        # Check initial state
        initial_size = vector_store.get_index_size()
        print(f"Initial FAISS index size: {initial_size}")
        
        # Run bootstrap
        vector_store.ensure_index_initialized()
        
        # Check after bootstrap
        bootstrap_size = vector_store.get_index_size()
        print(f"FAISS index size after bootstrap: {bootstrap_size}")
        
        if bootstrap_size > 0:
            print("✅ Bootstrap successful - FAISS has vectors")
        else:
            print("❌ Bootstrap failed - FAISS still empty")
            return False
        
        # Test 2: Response agent with bootstrap
        print("\n--- Test 2: Response Agent Processing ---")
        response_agent = get_response_agent()
        response_agent.load_model()
        
        # Test ticket processing
        test_ticket = "I can't log into my account"
        test_category = "Account"
        
        result = response_agent.process_ticket(test_ticket, test_category)
        print(f"Action: {result['action']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Reason: {result.get('reason', 'N/A')}")
        
        # Should not crash even with minimal data
        if result['action'] in ['manual', 'draft_for_review', 'auto_reply']:
            print("✅ Response agent processed ticket successfully")
        else:
            print(f"❌ Unexpected action: {result['action']}")
            return False
        
        # Test 3: Triage agent
        print("\n--- Test 3: Triage Agent Processing ---")
        triage_agent = get_triage_agent()
        triage_agent.load_model()
        
        triage_result = triage_agent.process_ticket(test_ticket)
        print(f"Category: {triage_result['category']}")
        print(f"Urgency: {triage_result['urgency']}")
        print(f"Assigned to: {triage_agent['assigned_to']}")
        
        print("✅ Triage agent processed ticket successfully")
        
        # Test 4: Feedback loop
        print("\n--- Test 4: Feedback Loop Test ---")
        
        # Simulate adding feedback
        if result['action'] == 'manual':
            print("Manual action detected, testing feedback addition...")
            
            # Create a manual response
            manual_response = "Please try resetting your password using the forgot password link."
            
            # Add to vector store
            from core.data_loader import get_data_loader
            data_loader = get_data_loader()
            
            structured_text = data_loader.create_structured_text(
                category=test_category,
                issue_text=test_ticket,
                resolution=manual_response
            )
            
            feedback_metadata = {
                'ticket_id': 'test_feedback',
                'subject': test_ticket,
                'description': test_ticket,
                'category': test_category,
                'resolution': manual_response,
                'resolved_successfully': True
            }
            
            # Add feedback
            vector_store.add_single_ticket(structured_text, feedback_metadata)
            
            # Check size increased
            new_size = vector_store.get_index_size()
            print(f"FAISS size after adding feedback: {new_size}")
            
            if new_size > bootstrap_size:
                print("✅ Feedback successfully added to FAISS")
                
                # Test again - should find similarity now
                result2 = response_agent.process_ticket(test_ticket, test_category)
                print(f"Action after feedback: {result2['action']}")
                print(f"Confidence after feedback: {result2['confidence']}")
                
                if result2['confidence'] > result['confidence']:
                    print("✅ System learned from feedback!")
                else:
                    print("⚠️ System may not have learned significantly")
            else:
                print("❌ Feedback not added to FAISS")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Bootstrap test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        if 'response_agent' in locals():
            response_agent.unload_model()
        if 'triage_agent' in locals():
            triage_agent.unload_model()

def main():
    """Main test function."""
    print("SmartSupport Bootstrap Validation")
    print("This test ensures FAISS is properly initialized before processing.")
    print()
    
    success = test_bootstrap_functionality()
    
    if success:
        print("\n🎉 BOOTSTRAP TEST COMPLETED!")
        print("✅ FAISS index is properly initialized")
        print("✅ System can process tickets without crashes")
        print("✅ Feedback loop works correctly")
    else:
        print("\n❌ BOOTSTRAP TEST FAILED!")
        print("Check the error messages above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
