#!/usr/bin/env python3
"""
Test script for multi-solution learning with reject-and-refine feedback loop.
Validates the complete workflow: auto-reply → reject → refine → improve.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_multi_solution_workflow():
    """Test the complete multi-solution learning workflow."""
    print("SmartSupport Multi-Solution Learning Test")
    print("=" * 50)
    
    try:
        # Step 1: Initial state
        print("\n--- Step 1: Initial State ---")
        from core.vector_store import get_vector_store
        from core.feedback_db import get_feedback_db
        
        vector_store = get_vector_store()
        feedback_db = get_feedback_db()
        
        initial_faiss_count = vector_store.index.ntotal
        initial_feedback_stats = feedback_db.get_feedback_stats()
        
        print(f"Initial FAISS count: {initial_faiss_count}")
        print(f"Initial feedback count: {initial_feedback_stats['total_feedback']}")
        
        # Step 2: Add initial solution (Solution A)
        print("\n--- Step 2: Adding Initial Solution A ---")
        test_ticket = "password reset is not working"
        category = "Account"
        solution_a = "Please try resetting your password using the forgot password link on the login page."
        
        # Save initial solution
        from core.feedback_db import save_ticket_feedback
        save_ticket_feedback(
            issue_text=test_ticket,
            category=category,
            resolution_text=solution_a,
            outcome="success",
            source="manual"
        )
        
        # Add to FAISS
        structured_text_a = f"Category: {category}. Issue: {test_ticket}. Resolution: {solution_a}"
        vector_store.add_single_ticket(
            structured_text_a,
            metadata={
                "category": category,
                "source": "manual",
                "issue_text": test_ticket,
                "resolution_text": solution_a,
                "outcome": "success"
            }
        )
        
        after_solution_a = vector_store.index.ntotal
        print(f"FAISS count after Solution A: {after_solution_a}")
        
        # Step 3: Test auto-reply with Solution A
        print("\n--- Step 3: Testing Auto-Reply with Solution A ---")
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
        print(f"Top match: {response_result.get('top_match', 'N/A')}")
        
        if response_result['action'] != 'auto_reply':
            print("❌ Expected auto_reply with Solution A")
            return False
        
        if solution_a not in response_result.get('draft', ''):
            print("❌ Solution A not found in draft")
            return False
        
        print("✅ Auto-reply working with Solution A")
        
        # Step 4: Simulate rejection and refinement
        print("\n--- Step 4: Simulating Rejection and Refinement ---")
        
        # Mark Solution A as failed
        save_ticket_feedback(
            issue_text=test_ticket,
            category=category,
            resolution_text=solution_a,
            outcome="failed",
            source="auto_confirmation"
        )
        
        # Add Solution B (the actual fix)
        solution_b = "Technical team has manually resent the password reset link to your email. Please check your inbox and spam folder."
        
        save_ticket_feedback(
            issue_text=test_ticket,
            category=category,
            resolution_text=solution_b,
            outcome="success",
            source="auto_correction"
        )
        
        # Add Solution B to FAISS
        structured_text_b = f"Category: {category}. Issue: {test_ticket}. Resolution: {solution_b}"
        vector_store.add_single_ticket(
            structured_text_b,
            metadata={
                "category": category,
                "source": "auto_correction",
                "issue_text": test_ticket,
                "resolution_text": solution_b,
                "outcome": "success"
            }
        )
        
        after_solution_b = vector_store.index.ntotal
        print(f"FAISS count after Solution B: {after_solution_b}")
        
        # Step 5: Test improved ranking
        print("\n--- Step 5: Testing Improved Ranking ---")
        
        # Clear response agent cache to force re-initialization
        response_agent = None
        response_agent = get_response_agent()
        response_agent.load_model()
        
        response_result_2 = response_agent.process_ticket(test_ticket, triage_result['category'])
        
        print(f"Action after refinement: {response_result_2['action']}")
        print(f"Confidence after refinement: {response_result_2['confidence']}")
        print(f"Top match after refinement: {response_result_2.get('top_match', 'N/A')}")
        
        # Solution B should now be preferred
        if solution_b in response_result_2.get('draft', ''):
            print("✅ Solution B is now preferred")
        else:
            print("❌ Solution B not preferred after refinement")
            return False
        
        # Check all solutions returned
        all_solutions = response_result_2.get('all_solutions', [])
        print(f"Total solutions returned: {len(all_solutions)}")
        
        for i, sol in enumerate(all_solutions):
            print(f"Solution {i+1}: score={sol['ranking_score']:.3f}, outcome={sol['outcome']}")
        
        # Step 6: Verify persistence
        print("\n--- Step 6: Verifying Persistence ---")
        final_feedback_stats = feedback_db.get_feedback_stats()
        print(f"Final feedback count: {final_feedback_stats['total_feedback']}")
        print(f"Success count: {final_feedback_stats['success_count']}")
        print(f"Failed count: {final_feedback_stats['failed_count']}")
        
        if final_feedback_stats['total_feedback'] < 3:  # Solution A (success) + A (failed) + B (success)
            print("❌ Not all feedback entries saved")
            return False
        
        print("✅ All feedback entries persisted")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Multi-solution test failed: {e}")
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
    """Main test function."""
    print("SmartSupport Multi-Solution Learning Validation")
    print("This test validates the reject-and-refine feedback loop.")
    print()
    
    success = test_multi_solution_workflow()
    
    if success:
        print("\n🎉 MULTI-SOLUTION LEARNING VALIDATION COMPLETED!")
        print("✅ Auto-reply → reject → refine → improve workflow works")
        print("✅ Multiple solutions stored and ranked correctly")
        print("✅ Failed solutions are deprioritized")
        print("✅ New solutions are learned from corrections")
        print("✅ Ranking improves based on success/failure history")
    else:
        print("\n❌ MULTI-SOLUTION VALIDATION FAILED!")
        print("Check the error messages above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
