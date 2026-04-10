"""
OpenEnv HTTP Server for Customer Support Ticket Triage.

Exposes the environment via HTTP endpoints for HF Spaces integration.
Endpoints: /reset, /step, /state, /info
"""

import os
import json
import logging
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from env import CustomerSupportTriageEnv
from models import Action, Observation, Reward

# Configuration from environment
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
DEFAULT_TASK = os.environ.get("DEFAULT_TASK", "easy")
DEFAULT_SEED = int(os.environ.get("DEFAULT_SEED", "0"))

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="Customer Support Ticket Triage Environment",
    description="OpenEnv-compliant environment for AI agent training",
    version="1.0.0",
)

# Enable CORS for HF Spaces
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global environment state
_env: Optional[CustomerSupportTriageEnv] = None
_current_task: str = DEFAULT_TASK
_current_seed: int = DEFAULT_SEED


class ResetRequest(BaseModel):
    """Request body for reset endpoint."""
    task_type: Optional[str] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    """Request body for step endpoint."""
    action: Dict[str, Any]


class ResetResponse(BaseModel):
    """Response body for reset endpoint."""
    observation: Dict[str, Any]
    info: Dict[str, Any]


class StepResponse(BaseModel):
    """Response body for step endpoint."""
    observation: Dict[str, Any]
    reward: Dict[str, Any]
    done: bool
    info: Dict[str, Any]


class StateResponse(BaseModel):
    """Response body for state endpoint."""
    state: Dict[str, Any]


class InfoResponse(BaseModel):
    """Response body for info endpoint."""
    name: str
    version: str
    task_type: str
    seed: int
    action_space: Dict[str, Any]
    observation_space: Dict[str, Any]


def get_env() -> CustomerSupportTriageEnv:
    """Get or create the environment instance."""
    global _env
    if _env is None:
        _env = CustomerSupportTriageEnv(task_type=_current_task, seed=_current_seed)
    return _env


@app.on_event("startup")
async def startup_event():
    """Initialize environment on startup."""
    global _env
    _env = CustomerSupportTriageEnv(task_type=_current_task, seed=_current_seed)
    logger.info(f"Environment initialized with task={_current_task}, seed={_current_seed}")


@app.get("/")
async def root():
    """Root endpoint - health check."""
    return {
        "status": "healthy",
        "environment": "customer-support-triage",
        "version": "1.0.0"
    }


@app.post("/reset", response_model=ResetResponse)
async def reset(request: Optional[ResetRequest] = None):
    """
    Reset the environment and start a new episode.

    This is the main ping endpoint for HF Spaces validation.
    """
    global _env, _current_task, _current_seed

    env = get_env()

    # Update task/seed if provided
    if request:
        if request.task_type:
            _current_task = request.task_type
        if request.seed is not None:
            _current_seed = request.seed

    # Reset environment
    observation, info = env.reset(task_type=_current_task, seed=_current_seed)

    logger.info(f"Environment reset: task={_current_task}, seed={_current_seed}")

    return ResetResponse(
        observation=observation.model_dump(),
        info=info,
    )


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    """
    Take a step in the environment.
    """
    global _env

    env = get_env()

    # Parse action
    try:
        action = Action(**request.action)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid action format: {e}")

    # Take step
    observation, reward, done, info = env.step(action)

    logger.info(f"Step: reward={reward.total}, done={done}")

    return StepResponse(
        observation=observation.model_dump(),
        reward=reward.model_dump(),
        done=done,
        info=info,
    )


@app.get("/state", response_model=StateResponse)
async def get_state():
    """
    Get the current environment state.
    """
    env = get_env()
    state = env.state()
    return StateResponse(state=state)


@app.get("/info", response_model=InfoResponse)
async def get_info():
    """
    Get environment information and metadata.
    """
    env = get_env()
    return InfoResponse(
        name="customer-support-triage",
        version="1.0.0",
        task_type=_current_task,
        seed=_current_seed,
        action_space=env.get_action_space(),
        observation_space=env.get_observation_space(),
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "0.0.0.0")

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )
