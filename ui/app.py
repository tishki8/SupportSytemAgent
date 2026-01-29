"""
SmartSupport Streamlit UI
Agentic Customer Support System Interface
"""

import streamlit as st
import sys
import os
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agents.triage_agent import get_triage_agent
from agents.response_agent import get_response_agent
from core.vector_store import get_vector_store

@st.cache_resource
def initialize_vector_store():
    """Initialize vector store and bootstrap FAISS index. Runs once per session."""
    vector_store = get_vector_store()
    vector_store.ensure_index_initialized()
    return vector_store

def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="SmartSupport",
        page_icon=":robot:",
        layout="wide"
    )
    
    # Initialize session state for metrics
    if 'metrics' not in st.session_state:
        st.session_state.metrics = {
            'auto_reply': 0,
            'draft_for_review': 0,
            'manual': 0
        }
    
    # Initialize vector store on startup
    vector_store = initialize_vector_store()
    faiss_count = vector_store.index.ntotal
    
    # Sidebar for metrics and controls
    with st.sidebar:
        st.header("📊 System Metrics")
        st.write(f"**FAISS Memory Size:** {faiss_count}")
        st.write(f"**Auto Replies:** {st.session_state.metrics['auto_reply']}")
        st.write(f"**Drafts:** {st.session_state.metrics['draft_for_review']}")
        st.write(f"**Manual:** {st.session_state.metrics['manual']}")
        
        st.divider()
        
        # Reset button
        if st.button("Reset Learned Knowledge", type="secondary"):
            try:
                # Clear SQLite feedback table
                from core.feedback_db import get_feedback_db
                feedback_db = get_feedback_db()
                feedback_db.clear_all_feedback()
                
                # Clear FAISS index and reinitialize
                vector_store.create_index()
                vector_store.ensure_index_initialized()
                
                # Reset metrics
                st.session_state.metrics = {
                    'auto_reply': 0,
                    'draft_for_review': 0,
                    'manual': 0
                }
                
                st.warning("All learned knowledge has been reset.")
                st.rerun()
                
            except Exception as e:
                st.error(f"Failed to reset knowledge: {e}")
    
    # Header
    st.title("SmartSupport - Agentic Customer Support System")
    st.markdown("""
    **Intelligent customer support ticket router and auto-responder using local AI.**
    
    This system uses two agents:
    - **Triage Agent**: Classifies tickets, detects urgency, and routes to team members
    - **Response Agent**: Finds similar past tickets and drafts responses
    """)
    
    # Debug visibility
    st.caption(f"FAISS vectors loaded: {faiss_count}")
    
    # Input section
    st.header("Submit Support Ticket")
    
    ticket_text = st.text_area(
        "Paste the customer support ticket text below:",
        height=150,
        placeholder="Example: I can't log into my account, password reset isn't working. This is urgent for my work!"
    )
    
    # Process button
    if st.button("Process Ticket", type="primary"):
        # Validate input
        if not ticket_text.strip():
            st.error("Please enter a support ticket text.")
            return
        
        try:
            # Show processing status
            with st.spinner("Processing ticket with AI agents..."):
                # Triage Agent processing
                triage_agent = get_triage_agent()
                triage_result = triage_agent.process_ticket(ticket_text)
                
                # Response Agent processing
                response_agent = get_response_agent()
                response_result = response_agent.process_ticket(ticket_text, triage_result['category'])
            
            # Display results
            st.success("Ticket processed successfully!")
            
            # Update metrics
            action = response_result['action']
            if action in st.session_state.metrics:
                st.session_state.metrics[action] += 1
            
            # Results columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Triage Results")
                st.write(f"**Category:** {triage_result['category']}")
                st.write(f"**Urgency:** {triage_result['urgency']}")
                st.write(f"**Assigned to:** {triage_result['assigned_to']}")
            
            with col2:
                st.subheader("Response Decision")
                st.write(f"**Action:** {response_result['action']}")
                st.write(f"**Confidence:** {response_result['confidence']:.3f}")
                
                # Show explainability info only if similarity exists
                if response_result.get('similarity') is not None and response_result.get('similarity') > 0:
                    st.write("**Top Similar Ticket:**")
                    st.write(f"\"{response_result['top_match']}\"")
                    st.write(f"**Similarity:** {response_result['similarity']:.3f}")
            
            # Show drafted response only if action != manual
            if response_result['action'] != "manual" and response_result['draft']:
                st.subheader("Drafted Response")
                st.text_area(
                    "Generated Response:",
                    value=response_result['draft'],
                    height=200,
                    disabled=True,
                    help="This response was automatically drafted based on similar past tickets"
                )
                
                # Auto-reply feedback loop
                if response_result['action'] == "auto_reply":
                    st.subheader("Did this work?")
                    col_worked, col_didnt_work = st.columns(2)
                    
                    with col_worked:
                        if st.button("✅ This worked", key="worked", type="primary"):
                            try:
                                # Save success feedback
                                from core.feedback_db import save_ticket_feedback
                                save_ticket_feedback(
                                    issue_text=ticket_text,
                                    category=triage_result['category'],
                                    resolution_text=response_result['draft'],
                                    outcome="success",
                                    source="auto_confirmation"
                                )
                                
                                st.success("Confirmed! This solution is now more trusted.")
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"Failed to save feedback: {e}")
                    
                    with col_didnt_work:
                        if st.button("❌ This didn't work", key="didnt_work"):
                            # Show refinement input
                            st.session_state.show_refinement = True
                
                # Refinement loop for failed auto-replies
                if st.session_state.get('show_refinement', False):
                    st.subheader("What actually fixed the issue?")
                    correction = st.text_area(
                        "What actually fixed the issue? (This teaches the system a new solution)",
                        key="correction",
                        height=150,
                        placeholder="Example: Technical team resent the password reset link manually"
                    )
                    
                    col_submit, col_cancel = st.columns(2)
                    
                    with col_submit:
                        if st.button("Submit New Fix", key="submit_fix", type="primary"):
                            if not correction.strip():
                                st.error("Please enter what actually fixed the issue.")
                            else:
                                try:
                                    # Save new solution as success
                                    from core.feedback_db import save_ticket_feedback
                                    save_ticket_feedback(
                                        issue_text=ticket_text,
                                        category=triage_result['category'],
                                        resolution_text=correction,
                                        outcome="success",
                                        source="auto_correction"
                                    )
                                    
                                    # Add to FAISS as new entry
                                    structured_text = f"Category: {triage_result['category']}. Issue: {ticket_text}. Resolution: {correction}"
                                    vector_store.add_single_ticket(
                                        structured_text,
                                        metadata={
                                            "category": triage_result['category'],
                                            "source": "auto_correction",
                                            "issue_text": ticket_text,
                                            "resolution_text": correction,
                                            "outcome": "success"
                                        }
                                    )
                                    
                                    # Mark previous suggestion as failed (if we can identify it)
                                    # This would require tracking which suggestion was made
                                    
                                    st.success("New solution learned. Future replies will improve.")
                                    st.session_state.show_refinement = False
                                    st.rerun()
                                    
                                except Exception as e:
                                    st.error(f"Failed to save new solution: {e}")
                    
                    with col_cancel:
                        if st.button("Cancel", key="cancel_refinement"):
                            st.session_state.show_refinement = False
                            st.rerun()
                
                # Legacy approve/reject for draft_for_review
                elif response_result['action'] == "draft_for_review":
                    st.subheader("Feedback")
                    col_approve, col_reject = st.columns(2)
                    
                    with col_approve:
                        if st.button("✅ Approve Response", key="approve", type="primary"):
                            try:
                                # Save approved feedback to SQLite and FAISS
                                from core.feedback_db import save_ticket_feedback
                                from core.data_loader import get_data_loader
                                from core.vector_store import get_vector_store
                                
                                # Save to database
                                save_ticket_feedback(
                                    issue_text=ticket_text,
                                    category=triage_result['category'],
                                    resolution_text=response_result['draft'],
                                    outcome="success",
                                    source="manual"
                                )
                                
                                # Add to FAISS for future learning
                                data_loader = get_data_loader()
                                vector_store = get_vector_store()
                                
                                # Create structured text
                                structured_text = data_loader.create_structured_text(
                                    category=triage_result['category'],
                                    issue_text=ticket_text,
                                    resolution=response_result['draft']
                                )
                            
                            # Create metadata
                                feedback_metadata = {
                                    'ticket_id': f"feedback_{hash(ticket_text) % 10000}",
                                    'subject': ticket_text[:50] + "..." if len(ticket_text) > 50 else ticket_text,
                                    'description': ticket_text,
                                    'category': triage_result['category'],
                                    'resolution_text': response_result['draft'],
                                    'outcome': 'success'
                                }
                                
                                # Add to vector store
                                vector_store.add_single_ticket(structured_text, feedback_metadata)
                                
                                st.success("✅ Response approved and learned for future tickets.")
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"Failed to save feedback: {e}")
                    
                    with col_reject:
                        if st.button("❌ Reject Response", key="reject"):
                            try:
                                # Save rejected feedback to SQLite only
                                from core.feedback_db import save_ticket_feedback
                                
                                save_ticket_feedback(
                                    issue_text=ticket_text,
                                    category=triage_result['category'],
                                    resolution_text=response_result['draft'],
                                    outcome="failed",
                                    source="manual"
                                )
                                
                                st.info("Response rejected. Feedback saved for improvement.")
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"Failed to save feedback: {e}")
                            
            elif response_result['action'] == "manual":
                st.info("No automated response was generated because no sufficiently similar past ticket was found.")
                
                # Human feedback UI for manual cases
                st.subheader("Teach the System")
                st.write("Enter your resolution below to help the system learn for future similar tickets:")
                
                manual_resolution = st.text_area(
                    "Enter final resolution (this teaches the system):",
                    key="manual_resolution",
                    height=150,
                    placeholder="Example: I've reviewed your account and processed a full refund for the duplicate charge. You should see the credit within 3-5 business days."
                )
                
                approve = st.button("Approve & Learn", type="primary")
                
                if approve:
                    if not manual_resolution.strip():
                        st.error("Please enter a resolution before approving.")
                    else:
                        try:
                            # Save feedback to SQLite
                            from core.feedback_db import save_ticket_feedback
                            save_ticket_feedback(
                                issue_text=ticket_text,
                                category=triage_result['category'],
                                resolution_text=manual_resolution,
                                outcome="success",
                                source="manual"
                            )
                            
                            # Build structured learning text
                            structured_text = f"Category: {triage_result['category']}. Issue: {ticket_text}. Resolution: {manual_resolution}"
                            
                            # Add to FAISS
                            vector_store.add_single_ticket(
                                structured_text,
                                metadata={
                                    "category": triage_result['category'],
                                    "source": "manual",
                                    "issue_text": ticket_text,
                                    "resolution_text": manual_resolution,
                                    "outcome": "success"
                                }
                            )
                            
                            st.success("Approved! The system has learned this solution.")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Failed to save learning: {e}")
            
            # Additional information
            with st.expander("Processing Details"):
                st.write("**Triage Agent:** Used TinyLlama for classification and urgency detection")
                st.write("**Response Agent:** Used FAISS similarity search with past tickets")
                st.write(f"**Similarity Thresholds:** Auto-reply (>=0.75), Draft (0.6-0.75), Manual (<0.6)")
        
        except Exception as e:
            st.error(f"Error processing ticket: {str(e)}")
            st.write("Please check that all components are properly initialized.")
    
    # Footer
    st.markdown("---")
    st.markdown("**SmartSupport** - 100% free, CPU-only, local AI customer support system")

if __name__ == "__main__":
    main()
