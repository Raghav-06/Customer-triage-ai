"""
Pydantic models for the Customer Support Ticket Triage Environment.
Defines Observation, Action, and Reward structures.
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional, List, Dict, Any
from enum import Enum


class Category(str, Enum):
    """Valid ticket categories."""
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class Priority(str, Enum):
    """Valid priority levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Ticket(BaseModel):
    """Represents a customer support ticket."""
    ticket_id: str = Field(..., description="Unique ticket identifier")
    message: str = Field(..., description="Customer's query/message")
    category: str = Field(..., description="Ground truth category")
    priority: str = Field(..., description="Ground truth priority")
    expected_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords expected in a good response"
    )
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional context or history"
    )


class Observation(BaseModel):
    """
    Observation returned by the environment.
    Represents the current ticket to process.
    """
    ticket_id: str = Field(..., description="Unique ticket identifier")
    message: str = Field(..., description="Customer's query/message")
    history: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Processing history for context"
    )
    step_number: int = Field(..., description="Current step in episode")
    total_tickets: int = Field(..., description="Total tickets in episode")

    model_config = {
        "json_schema_extra": {
            "description": "Observation containing ticket information"
        }
    }


class Action(BaseModel):
    """
    Action taken by the agent.
    Must include category, priority, and response.
    """
    category: Literal["billing", "technical", "account", "general"] = Field(
        ...,
        description="Classified issue category"
    )
    priority: Literal["low", "medium", "high"] = Field(
        ...,
        description="Assigned priority level"
    )
    response: str = Field(
        ...,
        description="Generated response to customer"
    )

    model_config = {
        "json_schema_extra": {
            "description": "Agent action with classification and response"
        }
    }


class Reward(BaseModel):
    """
    Reward structure with breakdown.
    Total reward is clamped between 0.0 and 1.0.
    """
    total: float = Field(..., ge=0.0, le=1.0, description="Total reward")
    category_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Category classification score"
    )
    priority_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Priority assignment score"
    )
    response_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Response quality score"
    )
    breakdown: Optional[str] = Field(
        default=None,
        description="Human-readable breakdown of scoring"
    )

    model_config = {
        "json_schema_extra": {
            "description": "Reward with component breakdown"
        }
    }


class StepResult(BaseModel):
    """Complete result from a step."""
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any]

    model_config = {
        "json_schema_extra": {
            "description": "Complete step result"
        }
    }


class EpisodeConfig(BaseModel):
    """Configuration for an episode."""
    tickets: List[Ticket] = Field(
        ...,
        description="List of tickets in this episode"
    )
    task_type: str = Field(
        ...,
        description="Task type: easy, medium, or hard"
    )

    model_config = {
        "json_schema_extra": {
            "description": "Episode configuration"
        }
    }
