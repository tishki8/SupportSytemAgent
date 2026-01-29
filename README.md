# SmartSupport - Intelligent Customer Support System

A local, CPU-only customer support ticket router and auto-responder using TinyLlama.

## Project Structure

```
smartsupport-agentic/
├── src/
│   ├── __init__.py
│   └── tinyllama_client.py    # TinyLlama wrapper class
├── test_tinyllama.py          # Test script for TinyLlama
├── requirements.txt           # Python dependencies
└── README.md                 # This file
```

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Download spaCy model (optional):
```bash
python -m spacy download en_core_web_sm
```

## Step 1: Testing TinyLlama

Run the test script to verify TinyLlama works locally:

```bash
python test_tinyllama.py
```

This will test:
- Text classification (Billing, Technical, Sales, Account, General)
- Urgency detection (High/Low)
- Response rewriting

## Architecture

- **Agent 1 - Triage Agent**: Classifies tickets, detects urgency, routes to team members
- **Agent 2 - Response Agent**: Retrieves similar tickets, drafts responses or escalates

## Constraints

- 100% FREE and local (no paid APIs, no cloud services)
- CPU-only, low-RAM friendly
- Uses TinyLlama for lightweight text processing
- Rules + retrieval based (not heavy LLM reasoning)
- Maximum 2 agents
