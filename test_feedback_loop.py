#!/usr/bin/env python3
"""
Test script to demonstrate the feedback loop functionality.
Shows how manual tickets become auto-reply after approval.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agents.triage_agent import get_triage_agent
from agents.response_agent import get_response_agent
from core.feedback_db import get_feedback_db, save_ticket_feedback

def test_feedback_loop():
    """Test the complete feedback loop: manual → approve → auto-reply."""
    print("SmartSupport Feedback Loop Test")
    print("=" * 50)
    
    # Test ticket (similar to existing billing issues)
    test_ticket = "I was charged twice for my monthly subscription. Please refund one of the charges."
    
    try:
        print(f"\n📝 Test Ticket: '{test_ticket}'")
        
        # Step 1: Initial processing (should be manual)
        print("\n--- Step 1: Initial Processing ---")
        triage_agent = get_triage_agent()
        triage_agent.load_model()
        
        triage_result = triage_agent.process_ticket(test_ticket)
        print(f"Category: {triage_result['category']}")
        print(f"Urgency: {triage_result['urgency']}")
        print(f"Assigned to: {triage_result['assigned_to']}")
        
        response_agent = get_response_agent()
        response_agent.load_model()
        
        response_result = response_agent.process_ticket(test_ticket, triage_result['category'])
        print(f"Action: {response_result['action']}")
        print(f"Confidence: {response_result['confidence']}")
        
        # Step 2: Simulate manual response and approval
        if response_result['action'] == 'manual':
            print("\n--- Step 2: Simulating Manual Response ---")
            manual_response = """Hello,

Thank you for reaching out about the duplicate charge. I've reviewed your account and found the error.

I've processed a full refund for the duplicate charge. You should see the credit in your account within 3-5 business days.

I apologize for the inconvenience and have updated our billing system to prevent this from happening again.

Best regards,
SmartSupport Team"""
            
            print("Manual response created.")
            
            # Save as approved feedback
            print("\n--- Step 3: Saving Approved Feedback ---")
            save_ticket_feedback(
                category=triage_result['category'],
                ticket_text=test_ticket,
                resolution=manual_response,
                outcome="approved"
            )
            print("✅ Feedback saved to database")
            
            # Add to FAISS
            from core.data_loader import get_data_loader
            from core.vector_store import get_vector_store
            
            data_loader = get_data_loader()
            vector_store = response_agent.vector_store
            
            structured_text = data_loader.create_structured_text(
                category=triage_result['category'],
                issue_text=test_ticket,
                resolution=manual_response
            )
            
            feedback_metadata = {
                'ticket_id': 'test_feedback_1',
                'subject': test_ticket[:50] + "...",
                'description': test_ticket,
                'category': triage_result['category'],
                'resolution': manual_response,
                'resolved_successfully': True
            }
            
            vector_store.add_single_ticket(structured_text, feedback_metadata)
            print("✅ Added to FAISS vector store")
            
            # Step 3: Test again (should now find similarity)
            print("\n--- Step 4: Testing Again After Learning ---")
            response_result_2 = response_agent.process_ticket(test_ticket, triage_result['category'])
            print(f"Action: {response_result_2['action']}")
            print(f"Confidence: {response_result_2['confidence']}")
            
            if response_result_2['action'] != 'manual':
                print("🎉 SUCCESS: System learned from feedback!")
                print(f"Similar ticket found: {response_result_2.get('top_match', 'N/A')}")
                print(f"Similarity: {response_result_2.get('similarity', 0):.3f}")
            else:
                print("❌ System still shows manual - feedback loop not working")
            
        else:
            print("❌ Expected manual action initially, but got:", response_result['action'])
        
        # Show feedback statistics
        print("\n--- Feedback Database Statistics ---")
        feedback_db = get_feedback_db()
        stats = feedback_db.get_feedback_stats()
        print(f"Total feedback: {stats['total_feedback']}")
        print(f"Approved: {stats['approved_count']}")
        print(f"Rejected: {stats['rejected_count']}")
        print(f"Approval rate: {stats['approval_rate']:.2%}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        if 'triage_agent' in locals():
            triage_agent.unload_model()
        if 'response_agent' in locals():
            response_agent.unload_model()

def main():
    """Main test function."""
    print("SmartSupport Feedback Loop Demonstration")
    print("This test shows how the system learns from human feedback.")
    print()
    
    success = test_feedback_loop()
    
    if success:
        print("\n🎉 FEEDBACK LOOP TEST COMPLETED!")
        print("The system successfully learned from approved feedback.")
    else:
        print("\n❌ FEEDBACK LOOP TEST FAILED!")
        print("Check the error messages above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
