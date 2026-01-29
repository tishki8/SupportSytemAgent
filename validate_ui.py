#!/usr/bin/env python3
"""
Validation script to check if the Streamlit UI components are properly structured.
This validates the UI app without actually running Streamlit.
"""

import sys
import os
from pathlib import Path

def validate_ui_structure():
    """Validate the UI directory and app.py structure."""
    print("SmartSupport UI Validation")
    print("=" * 50)
    
    # Check if ui directory exists
    ui_dir = Path(__file__).parent / "ui"
    if not ui_dir.exists():
        print("❌ ui/ directory does not exist")
        return False
    
    print("✅ ui/ directory exists")
    
    # Check if app.py exists
    app_file = ui_dir / "app.py"
    if not app_file.exists():
        print("❌ ui/app.py does not exist")
        return False
    
    print("✅ ui/app.py exists")
    
    # Check if app.py has the required imports
    try:
        with open(app_file, 'r') as f:
            content = f.read()
        
        required_imports = [
            'import streamlit as st',
            'from agents.triage_agent import get_triage_agent',
            'from agents.response_agent import get_response_agent'
        ]
        
        for imp in required_imports:
            if imp not in content:
                print(f"❌ Missing import: {imp}")
                return False
        
        print("✅ All required imports present")
        
        # Check for key functions
        required_elements = [
            'def main():',
            'st.title',
            'st.text_area',
            'st.button',
            'get_triage_agent()',
            'get_response_agent()'
        ]
        
        for element in required_elements:
            if element not in content:
                print(f"❌ Missing element: {element}")
                return False
        
        print("✅ All required UI elements present")
        
        # Check file size (should be substantial)
        if len(content) < 1000:
            print("❌ app.py seems too small")
            return False
        
        print(f"✅ app.py has substantial content ({len(content)} characters)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error reading app.py: {e}")
        return False

def validate_agent_integration():
    """Validate that agents can be imported from the UI."""
    print("\n🔗 Testing Agent Integration")
    print("-" * 30)
    
    try:
        # Add project root to path
        project_root = Path(__file__).parent
        sys.path.insert(0, str(project_root))
        
        # Test imports
        from agents.triage_agent import get_triage_agent
        from agents.response_agent import get_response_agent
        
        print("✅ Agent imports successful")
        
        # Test agent initialization (without loading models)
        triage_agent = get_triage_agent()
        response_agent = get_response_agent()
        
        print("✅ Agent instances created")
        
        return True
        
    except Exception as e:
        print(f"❌ Agent integration failed: {e}")
        return False

def main():
    """Main validation function."""
    print("SmartSupport UI Validation Script")
    print("This validates the Streamlit UI structure and agent integration.")
    print()
    
    # Validate UI structure
    if not validate_ui_structure():
        print("\n❌ UI structure validation failed!")
        return False
    
    # Validate agent integration
    if not validate_agent_integration():
        print("\n❌ Agent integration validation failed!")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 UI VALIDATION SUCCESSFUL!")
    print("The Streamlit app is properly structured and ready to run.")
    print()
    print("To run the app, use:")
    print("  streamlit run ui/app.py")
    print()
    print("Note: Make sure streamlit is installed:")
    print("  pip install streamlit")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
