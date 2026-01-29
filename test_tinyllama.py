#!/usr/bin/env python3
"""
Test script to verify TinyLlama works locally.
This script tests the TinyLlamaClient class functionality.
"""

import sys
import os
import logging

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tinyllama_client import TinyLlamaClient

def setup_logging():
    """Setup basic logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def test_classification():
    """Test text classification functionality."""
    print("\n=== Testing Text Classification ===")
    
    categories = ["Billing", "Technical", "Sales", "Account", "General"]
    test_tickets = [
        "I can't log into my account, password reset isn't working",
        "My credit card was charged twice for the same subscription",
        "I'm interested in upgrading to the premium plan",
        "The system keeps crashing when I try to export reports",
        "How do I change my email address in my profile?"
    ]
    
    for ticket in test_tickets:
        category = client.classify_text(ticket, categories)
        print(f"Ticket: '{ticket[:50]}...' -> Category: {category}")

def test_urgency_detection():
    """Test urgency detection functionality."""
    print("\n=== Testing Urgency Detection ===")
    
    test_tickets = [
        "I have a quick question about billing cycles",
        "URGENT: Our entire system is down and we're losing money!",
        "When does the next update release?",
        "CRITICAL: Database connection failed, all services offline",
        "Can you explain how to use the new dashboard feature?"
    ]
    
    for ticket in test_tickets:
        urgency = client.detect_urgency(ticket)
        print(f"Ticket: '{ticket[:50]}...' -> Urgency: {urgency}")

def test_response_rewriting():
    """Test response rewriting functionality."""
    print("\n=== Testing Response Rewriting ===")
    
    original_solution = """
    To reset your password, click the 'Forgot Password' link on the login page.
    Enter your email address and follow the instructions sent to your inbox.
    Check your spam folder if you don't receive the email within 5 minutes.
    """
    
    new_context = "Customer can't log in and hasn't received the password reset email"
    
    rewritten = client.rewrite_response(original_solution, new_context)
    print(f"Original Solution: {original_solution.strip()}")
    print(f"New Context: {new_context}")
    print(f"Rewritten Response: {rewritten}")

def main():
    """Main test function."""
    print("SmartSupport - TinyLlama Test Script")
    print("=" * 50)
    
    setup_logging()
    
    # Initialize client
    global client
    client = TinyLlamaClient()
    
    print("Loading TinyLlama model...")
    if not client.load_model():
        print("❌ Failed to load model. Please check your installation.")
        return False
    
    print("✅ Model loaded successfully!")
    
    try:
        # Run tests
        test_classification()
        test_urgency_detection()
        test_response_rewriting()
        
        print("\n" + "=" * 50)
        print("✅ All tests completed successfully!")
        print("TinyLlama is working correctly on your local machine.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        return False
    
    finally:
        # Cleanup
        client.unload_model()
        print("\n🧹 Model unloaded from memory")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
