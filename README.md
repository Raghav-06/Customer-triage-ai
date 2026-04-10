# Customer Support Ticket Triage Environment

A production-ready OpenEnv environment for AI agents to process customer support tickets.

## Overview

This environment simulates a customer support ticket triage system where an AI agent must:

1. **Classify** the issue category (billing, technical, account, general)
2. **Assign** priority level (low, medium, high)
3. **Generate** an appropriate customer response

## Real-World Utility

This environment models a genuine task performed by customer support teams worldwide:

- **Email triage**: Automatically categorize incoming support requests
- **Priority assignment**: Route urgent issues to senior staff
- **Response generation**: Draft initial responses for agent review

Organizations can use this to train and evaluate AI agents for automated support workflows.

## Installation

### Local Setup

```bash
# Clone or navigate to the project directory
cd customer-support-triage

# Create virtual environment (optional)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="your-api-key-here"
export MODEL_NAME="gpt-4o-mini"  # Optional
export API_BASE_URL="https://api.openai.com/v1"  # Optional
```

### Docker Setup

```bash
# Build the Docker image
docker build -t customer-support-triage .

# Run the server (for HF Spaces validation)
docker run -p 8080:8080 customer-support-triage

# Test the /reset endpoint
curl -X POST http://localhost:8080/reset -H "Content-Type: application/json" -d '{}'
```

## Action Space

The agent must output actions in the following format:

| Field | Type | Values | Description |
|-------|------|--------|-------------|
| `category` | string | `billing`, `technical`, `account`, `general` | Issue classification |
| `priority` | string | `low`, `medium`, `high` | Priority assignment |
| `response` | string | Any text | Customer-facing response |

**Example Action:**
```json
{
    "category": "billing",
    "priority": "high",
    "response": "We apologize for the duplicate charge. We've initiated a refund..."
}
```

## Observation Space

The environment provides observations with the following structure:

| Field | Type | Description |
|-------|------|-------------|
| `ticket_id` | string | Unique ticket identifier |
| `message` | string | Customer's query/message |
| `history` | array (optional) | Previous processing steps |
| `step_number` | integer | Current step in episode |
| `total_tickets` | integer | Total tickets in episode |

**Example Observation:**
```json
{
    "ticket_id": "TKT-0000-00",
    "message": "I was charged twice for my subscription this month...",
    "history": null,
    "step_number": 0,
    "total_tickets": 4
}
```

## Tasks

The environment includes three progressively difficult tasks:

### Task 1: Easy (Classification Only)

Focus: Correctly classify the ticket category.

**Scoring:**
- Correct category: 1.0 points
- Priority and response: Not graded

**Expected Baseline Score:** 0.8-1.0

### Task 2: Medium (Classification + Priority)

Focus: Classify category AND assign correct priority.

**Scoring:**
- Correct category: 0.5 points
- Correct priority: 0.5 points
- Response: Not graded

**Expected Baseline Score:** 0.7-1.0

### Task 3: Hard (Full Triage)

Focus: Complete triage with classification, priority, and response.

**Scoring:**
- Correct category: 0.3 points
- Correct priority: 0.3 points
- Response quality (keyword matching): 0.4 points

**Expected Baseline Score:** 0.6-0.9

## Reward Function

Rewards are step-wise and clamped between 0.0 and 1.0:

| Component | Points | Criteria |
|-----------|--------|----------|
| Category | 0.3 | Exact match with ground truth |
| Priority | 0.3 | Exact match with ground truth |
| Response | 0.4 | Keyword matching (proportional) |

**Example Breakdown:**
```
category: 0.30/0.30, priority: 0.30/0.30, response: 0.20/0.40
Total: 0.80
```

## Running Inference

### Using the Script

```bash
export OPENAI_API_KEY="sk-..."
export MODEL_NAME="gpt-4o-mini"
export API_BASE_URL="https://api.openai.com/v1"
python inference.py
```

### Expected Output Format

```
============================================================
Customer Support Ticket Triage - Inference
============================================================
API Base URL: https://api.openai.com/v1
Model: gpt-4o-mini
Task: customer-support-triage
============================================================

----------------------------------------
[START] task=easy, env=openenv, model=gpt-4o-mini
[STEP] step=1, action='billing/high', reward=+0.90, done=False
[STEP] step=2, action='technical/medium', reward=+0.85, done=False
[STEP] step=3, action='account/high', reward=+0.90, done=False
[STEP] step=4, action='general/low', reward=+0.80, done=True
[END] success=True, steps=4, score=0.862, rewards=[0.9, 0.85, 0.9, 0.8]
----------------------------------------

... (medium and hard tasks)

============================================================
SUMMARY
============================================================
✓ easy: score=0.862, total_reward=3.450
✓ medium: score=0.775, total_reward=3.100
✓ hard: score=0.720, total_reward=2.880

Overall Score: 0.786
Overall Success: True
============================================================
```

## HTTP API Endpoints

When running the server, the following endpoints are available:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/reset` | POST | Reset environment, start new episode |
| `/step` | POST | Take an action in the environment |
| `/state` | GET | Get current environment state |
| `/info` | GET | Get environment metadata |

### Example: Reset Environment

```bash
curl -X POST http://localhost:8080/reset \
  -H "Content-Type: application/json" \
  -d '{"task_type": "easy", "seed": 0}'
```

### Example: Take a Step

```bash
curl -X POST http://localhost:8080/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"category": "billing", "priority": "high", "response": "We will help you"}}'
```

## Environment API

### OpenEnv Compliance

The environment implements the standard OpenEnv interface:

```python
from env import CustomerSupportTriageEnv

# Create environment
env = CustomerSupportTriageEnv(task_type="easy", seed=0)

# Reset for new episode
observation, info = env.reset()

# Step through environment
observation, reward, done, info = env.step(action)

# Get current state
state = env.state()
```

### Methods

| Method | Description |
|--------|-------------|
| `reset(task_type, seed)` | Start new episode |
| `step(action)` | Take action, return result |
| `state()` | Get full environment state |

## Project Structure

```
customer-support-triage/
├── env.py              # Main environment implementation
├── models.py           # Pydantic models (Action, Observation, Reward)
├── server.py           # FastAPI HTTP server for HF Spaces
├── inference.py        # OpenAI-based inference script
├── test_local.py       # Local test without API key
├── tasks/
│   ├── __init__.py
│   ├── easy.py         # Easy task grader
│   ├── medium.py       # Medium task grader
│   └── hard.py         # Hard task grader
├── openenv.yaml        # OpenEnv configuration
├── Dockerfile          # Docker container definition
├── requirements.txt    # Python dependencies
├── gradio_app.py       # Gradio UI for HF Spaces
├── app.py              # HF Spaces entry point
└── README.md           # This file
```

## Resource Requirements

- **CPU:** 2 vCPU minimum
- **Memory:** 8GB RAM recommended
- **GPU:** Not required
- **Network:** Required for OpenAI API calls (or offline with local test)

## Determinism & Reproducibility

- Environment uses deterministic ticket generation
- Seed parameter ensures reproducible episodes
- Inference uses `temperature=0.0` for consistent outputs
- No randomness in grading functions

## Deployment

### HuggingFace Spaces

1. Create a new Space on HuggingFace (Docker type)
2. Push your code to the Space repository
3. Set environment variables in Space settings:
   - `API_BASE_URL`
   - `MODEL_NAME`
   - `OPENAI_API_KEY`
4. The Space will automatically start the server on port 8080

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | `https://api.openai.com/v1` |
| `MODEL_NAME` | Model identifier | `gpt-4o-mini` |
| `OPENAI_API_KEY` | API authentication key | (required) |
| `PORT` | Server port | `8080` |
| `DEFAULT_TASK` | Default task type | `easy` |
| `DEFAULT_SEED` | Default seed | `0` |

## License

MIT License
