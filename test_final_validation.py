#!/usr/bin/env python3
"""
Final validation test for SmartSupport human-in-the-loop learning.
Tests the complete workflow: manual → approve → restart → auto-reply.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_validation_scenario():
    """Test the complete validation scenario."""
    print("SmartSupport Final Validation Test")
    print("=" * 50)
    
    try:
        # Step 1: Test initial state
        print("\n--- Step 1: Initial State Check ---")
        from core.vector_store import get_vector_store
        from core.feedback_db import get_feedback_db
        
        vector_store = get_vector_store()
        feedback_db = get_feedback_db()
        
        initial_faiss_count = vector_store.index.ntotal
        initial_feedback_stats = feedback_db.get_feedback_stats()
        
        print(f"Initial FAISS count: {initial_faiss_count}")
        print(f"Initial feedback count: {initial_feedback_stats['total_feedback']}")
        
        # Step 2: Process test ticket (should be manual)
        print("\n--- Step 2: Processing Test Ticket ---")
        test_ticket = "I was charged twice for my subscription"
        
        from agents.triage_agent import get_triage_agent
        from agents.response_agent import get_response_agent
        
        triage_agent = get_triage_agent()
        triage_agent.load_model()
        
        response_agent = get_response_agent()
        response_agent.load_model()
        
        triage_result = triage_agent.process_ticket(test_ticket)
        response_result = response_agent.process_ticket(test_ticket, triage_result['category'])
        
        print(f"Category: {triage_result['category']}")
        print(f"Action: {response_result['action']}")
        print(f"Confidence: {response_result['confidence']}")
        
        if response_result['action'] != 'manual':
            print("❌ Expected manual action initially")
            return False
        
        # Step 3: Simulate human approval and learning
        print("\n--- Step 3: Simulating Human Approval ---")
        manual_resolution = "I've reviewed your account and processed a full refund for the duplicate charge. You should see the credit within 3-5 business days."
        
        # Save feedback
        from core.feedback_db import save_ticket_feedback
        save_ticket_feedback(
            category=triage_result['category'],
            ticket_text=test_ticket,
            resolution=manual_resolution,
            outcome="approved"
        )
        
        # Add to FAISS
        structured_text = f"Category: {triage_result['category']}. Issue: {test_ticket}. Resolution: {manual_resolution}"
        vector_store.add_single_ticket(
            structured_text,
            metadata={
                "category": triage_result['category'],
                "source": "human_feedback",
                "ticket_text": test_ticket,
                "resolution": manual_resolution
            }
        )
        
        # Check counts increased
        after_faiss_count = vector_store.index.ntotal
        after_feedback_stats = feedback_db.get_feedback_stats()
        
        print(f"FAISS count after learning: {after_faiss_count}")
        print(f"Feedback count after learning: {after_feedback_stats['total_feedback']}")
        
        if after_faiss_count <= initial_faiss_count:
            print("❌ FAISS count did not increase")
            return False
        
        if after_feedback_stats['total_feedback'] <= initial_feedback_stats['total_feedback']:
            print("❌ Feedback count did not increase")
            return False
        
        print("✅ Learning successful - counts increased")
        
        # Step 4: Test persistence (simulate restart)
        print("\n--- Step 4: Testing Persistence (Simulated Restart) ---")
        
        # Clear current instances to simulate restart
        vector_store = None
        response_agent = None
        triage_agent = None
        
        # Reinitialize (simulates app restart)
        vector_store = get_vector_store()
        vector_store.ensure_index_initialized()
        
        response_agent = get_response_agent()
        response_agent.load_model()
        
        # Check persistence
        restart_faiss_count = vector_store.index.ntotal
        print(f"FAISS count after restart: {restart_faiss_count}")
        
        if restart_faiss_count != after_faiss_count:
            print("❌ FAISS count not persisted")
            return False
        
        print("✅ FAISS count persisted")
        
        # Step 5: Test same ticket again (should be auto-reply or draft)
        print("\n--- Step 5: Testing Same Ticket After Learning ---")
        
        triage_agent = get_triage_agent()
        triage_agent.load_model()
        
        triage_result_2 = triage_agent.process_ticket(test_ticket)
        response_result_2 = response_agent.process_ticket(test_ticket, triage_result_2['category'])
        
        print(f"Action after learning: {response_result_2['action']}")
        print(f"Confidence after learning: {response_result_2['confidence']}")
        
        # Should have higher confidence and better action
        if response_result_2['confidence'] <= response_result['confidence']:
            print("⚠️ Confidence did not improve significantly")
        else:
            print("✅ Confidence improved")
        
        if response_result_2['action'] == 'manual':
            print("❌ Still manual action - learning may not be working")
            return False
        else:
            print("✅ Action improved from manual")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Validation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        if 'triage_agent' in locals() and triage_agent:
            triage_agent.unload_model()
        if 'response_agent' in locals() and response_agent:
            response_agent.unload_model()

def main():
    """Main validation function."""
    print("SmartSupport Human-in-the-Loop Learning Validation")
    print("This test validates the complete learning workflow.")
    print()
    
    success = test_validation_scenario()
    
    if success:
        print("\n🎉 VALIDATION COMPLETED SUCCESSFULLY!")
        print("✅ Manual → Approve → Learn → Persist → Auto-reply workflow works")
        print("✅ Human-in-the-loop learning is functional")
        print("✅ Knowledge persists across restarts")
    else:
        print("\n❌ VALIDATION FAILED!")
        print("Check the error messages above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
