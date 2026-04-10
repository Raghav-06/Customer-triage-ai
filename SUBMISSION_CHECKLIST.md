# Submission Checklist for OpenEnv Hackathon

## Pre-Submission Validation

Run these checks before submitting:

### 1. Docker Build
```bash
docker build -t customer-support-triage .
# Should complete without errors
```

### 2. Docker Run & Test Endpoints
```bash
docker run -d -p 8080:8080 customer-support-triage
sleep 2

# Test health endpoint
curl http://localhost:8080/

# Test reset endpoint (CRITICAL for validation)
curl -X POST http://localhost:8080/reset -H "Content-Type: application/json" -d '{}'

# Stop container
docker stop $(docker ps -q --filter ancestor=customer-support-triage)
```

### 3. Local Environment Test
```bash
python test_local.py
# Should show scores around 0.7-0.8
```

### 4. Inference Script (requires API key)
```bash
export OPENAI_API_KEY="sk-..."
python inference.py
```

## HuggingFace Spaces Deployment Steps

### Step 1: Create HF Account/Login
```bash
pip install huggingface_hub
huggingface-cli login
```

### Step 2: Create New Space
1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Settings:
   - **Space name**: `customer-support-triage` (or your preferred name)
   - **License**: MIT
   - **Space SDK**: Select **Docker**
   - **Visibility**: Public (required for hackathon)

### Step 3: Push Code to HF
```bash
cd customer-support-triage
git init
git add .
git commit -m "Initial submission"

# Add HF remote (replace YOUR_USERNAME with your HF username)
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/customer-support-triage
git push -u origin main
```

### Step 4: Configure Space Environment Variables
In your HF Space settings, add:
- `API_BASE_URL`: `https://api.openai.com/v1`
- `MODEL_NAME`: `gpt-4o-mini`
- `OPENAI_API_KEY`: Your OpenAI API key
- `PORT`: `8080`

### Step 5: Verify Deployment
1. Wait for the Space to build (check the "Logs" tab)
2. Test the `/reset` endpoint:
```bash
curl -X POST https://YOUR_USERNAME-customer-support-triage.hf.space/reset \
  -H "Content-Type: application/json" -d '{}'
```

## Final Submission

Paste your HF Spaces URL in the submission form:
```
https://huggingface.co/spaces/YOUR_USERNAME/customer-support-triage
```

## Validation Script

The hackathon validators will check:
1. ✅ HF Space is live and responds to `/reset` with HTTP 200
2. ✅ Docker build succeeds
3. ✅ `openenv validate` passes (if you have openenv-core installed)
4. ✅ 3+ tasks with graders returning scores in [0.0, 1.0]

## Files Included

| File | Purpose |
|------|---------|
| `env.py` | Main environment with reset(), step(), state() |
| `models.py` | Pydantic models (Action, Observation, Reward) |
| `server.py` | FastAPI HTTP server for HF Spaces |
| `inference.py` | OpenAI inference script with [START]/[STEP]/[END] logs |
| `tasks/*.py` | 3 task graders (easy, medium, hard) |
| `openenv.yaml` | OpenEnv configuration |
| `Dockerfile` | Container definition |
| `requirements.txt` | Dependencies |
| `README.md` | Documentation |
| `gradio_app.py` | Optional Gradio UI |
| `test_local.py` | Local test without API key |

## Scoring Criteria

Your environment will be evaluated on:

| Criteria | Weight | Your Status |
|----------|--------|-------------|
| Real-world utility | 30% | ✅ Customer support triage is a real task |
| Task & grader quality | 25% | ✅ 3 tasks with deterministic graders |
| Environment design | 20% | ✅ Clean state, proper rewards |
| Code quality & spec | 15% | ✅ OpenEnv compliant, Docker works |
| Creativity & novelty | 10% | ⚠️ Standard triage problem |

## Deadline

**April 12, 2026, 11:59 PM IST**

Good luck!
