"""
Customer Support Ticket Triage Environment.
OpenEnv-compliant environment for AI agent training and evaluation.
"""

from typing import List, Dict, Any, Optional, Tuple
from copy import deepcopy

from models import (
    Observation,
    Action,
    Reward,
    Ticket,
    StepResult,
    EpisodeConfig,
)


# Deterministic ticket templates for reproducibility
TICKET_TEMPLATES = {
    "billing": [
        {
            "message": "I was charged twice for my subscription this month. Can you please refund the duplicate charge?",
            "expected_keywords": ["refund", "duplicate", "charge", "billing"],
            "context": {"subscription_type": "premium", "amount": 29.99}
        },
        {
            "message": "My invoice shows an incorrect amount. I should be on the annual plan discount but was charged monthly rate.",
            "expected_keywords": ["invoice", "discount", "annual", "plan"],
            "context": {"plan_type": "annual", "issue": "pricing"}
        },
        {
            "message": "I need to update my payment method. My credit card expired and now my account is suspended.",
            "expected_keywords": ["payment", "card", "update", "suspended"],
            "context": {"status": "suspended", "issue": "payment_method"}
        },
    ],
    "technical": [
        {
            "message": "The application crashes every time I try to export data to CSV. Error code: ERR_EXPORT_FAIL",
            "expected_keywords": ["crash", "export", "CSV", "error", "troubleshoot"],
            "context": {"error_code": "ERR_EXPORT_FAIL", "feature": "export"}
        },
        {
            "message": "API rate limiting is not working as expected. We're getting 429 errors even below our quota.",
            "expected_keywords": ["API", "rate limit", "quota", "429", "debug"],
            "context": {"error_code": "429", "feature": "api"}
        },
        {
            "message": "Dashboard widgets are not loading. Page shows infinite spinner. Using Chrome version 120.",
            "expected_keywords": ["loading", "dashboard", "browser", "fix"],
            "context": {"browser": "chrome", "feature": "dashboard"}
        },
    ],
    "account": [
        {
            "message": "I forgot my password and the reset email is not arriving. Checked spam folder too.",
            "expected_keywords": ["password", "reset", "email", "recover"],
            "context": {"issue": "password_reset", "tried": ["spam_check"]}
        },
        {
            "message": "Need to change my account email from old@company.com to new@company.com for all team members.",
            "expected_keywords": ["email", "change", "account", "update"],
            "context": {"issue": "email_change", "account_type": "team"}
        },
        {
            "message": "Please delete my account and all associated data per GDPR requirements.",
            "expected_keywords": ["delete", "GDPR", "data", "privacy"],
            "context": {"issue": "deletion", "compliance": "GDPR"}
        },
    ],
    "general": [
        {
            "message": "What are your business hours for phone support? I prefer speaking to a representative.",
            "expected_keywords": ["hours", "phone", "support", "contact"],
            "context": {"inquiry_type": "support_hours"}
        },
        {
            "message": "Do you offer educational discounts for universities? I'm a professor looking to use this for my class.",
            "expected_keywords": ["discount", "education", "university", "pricing"],
            "context": {"inquiry_type": "pricing", "customer_type": "education"}
        },
        {
            "message": "Is there an API documentation available? I want to integrate with our internal tools.",
            "expected_keywords": ["API", "documentation", "integration", "developer"],
            "context": {"inquiry_type": "documentation"}
        },
    ],
}

# Priority keywords for deterministic priority assignment
PRIORITY_KEYWORDS = {
    "high": ["crash", "urgent", "immediately", "down", "critical", "emergency", "gdpr", "delete", "suspended"],
    "medium": ["issue", "problem", "error", "not working", "incorrect", "duplicate"],
    "low": ["question", "how to", "wondering", "when", "do you offer"],
}


def determine_priority(message: str) -> str:
    """Deterministically determine priority based on message content."""
    message_lower = message.lower()

    # Check for high priority keywords first
    for keyword in PRIORITY_KEYWORDS["high"]:
        if keyword in message_lower:
            return "high"

    # Then medium priority
    for keyword in PRIORITY_KEYWORDS["medium"]:
        if keyword in message_lower:
            return "medium"

    # Default to low
    return "low"


def generate_tickets(task_type: str, seed: int = 0) -> List[Ticket]:
    """
    Generate a deterministic set of tickets for an episode.

    Args:
        task_type: One of "easy", "medium", "hard"
        seed: Seed for reproducibility

    Returns:
        List of Ticket objects
    """
    tickets = []
    categories = ["billing", "technical", "account", "general"]

    # Generate 4 tickets per episode (one from each category)
    for i, category in enumerate(categories):
        template_idx = (seed + i) % len(TICKET_TEMPLATES[category])
        template = TICKET_TEMPLATES[category][template_idx]

        ticket = Ticket(
            ticket_id=f"TKT-{seed:04d}-{i:02d}",
            message=template["message"],
            category=category,
            priority=determine_priority(template["message"]),
            expected_keywords=template["expected_keywords"],
            context=template.get("context"),
        )
        tickets.append(ticket)

    return tickets


class CustomerSupportTriageEnv:
    """
    OpenEnv-compliant environment for customer support ticket triage.

    The environment simulates processing customer support tickets where an AI agent
    must classify issues, assign priorities, and generate appropriate responses.

    Attributes:
        task_type: Current task difficulty ("easy", "medium", "hard")
        current_step: Current step in the episode
        tickets: List of tickets to process
        history: Processing history
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        task_type: str = "easy",
        seed: int = 0,
    ):
        """
        Initialize the environment.

        Args:
            task_type: Task difficulty - "easy", "medium", or "hard"
            seed: Seed for reproducibility
        """
        if task_type not in ["easy", "medium", "hard"]:
            raise ValueError(f"Invalid task_type: {task_type}. Must be 'easy', 'medium', or 'hard'")

        self.task_type = task_type
        self.seed = seed
        self._reset_state()

    def _reset_state(self) -> None:
        """Reset internal state."""
        self.current_step = 0
        self.tickets: List[Ticket] = []
        self.history: List[Dict[str, Any]] = []
        self.episode_config: Optional[EpisodeConfig] = None
        self._done = False

    def reset(
        self,
        task_type: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[Observation, Dict[str, Any]]:
        """
        Reset the environment and start a new episode.

        Args:
            task_type: Optional new task type
            seed: Optional new seed

        Returns:
            Tuple of (first_observation, info_dict)
        """
        if task_type is not None:
            self.task_type = task_type
        if seed is not None:
            self.seed = seed

        self._reset_state()

        # Generate tickets for this episode
        self.tickets = generate_tickets(self.task_type, self.seed)

        self.episode_config = EpisodeConfig(
            tickets=self.tickets,
            task_type=self.task_type,
        )

        # Return first observation
        observation = self._get_observation()
        info = {
            "episode_started": True,
            "total_tickets": len(self.tickets),
            "task_type": self.task_type,
            "seed": self.seed,
        }

        return observation, info

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Take an action in the environment.

        Args:
            action: Action containing category, priority, and response

        Returns:
            Tuple of (observation, reward, done, info)
        """
        if self._done:
            # Episode already complete
            observation = self._get_observation()
            reward = Reward(total=0.0, breakdown="Episode already complete")
            return observation, reward, True, {"error": "Episode already complete"}

        # Validate action
        if not isinstance(action, Action):
            # Try to parse dict as Action
            if isinstance(action, dict):
                action = Action(**action)
            else:
                raise ValueError(f"Action must be an Action object or dict, got {type(action)}")

        # Get current ticket
        current_ticket = self.tickets[self.current_step]

        # Grade the action
        reward = self._grade_action(action, current_ticket)

        # Record history
        self.history.append({
            "step": self.current_step,
            "ticket_id": current_ticket.ticket_id,
            "action": {
                "category": action.category,
                "priority": action.priority,
                "response": action.response,
            },
            "reward": reward.total,
        })

        # Advance step
        self.current_step += 1

        # Check if episode is complete
        self._done = self.current_step >= len(self.tickets)

        # Prepare next observation or terminal observation
        if not self._done:
            observation = self._get_observation()
        else:
            # Return a terminal observation (empty message)
            observation = Observation(
                ticket_id="",
                message="",
                history=self.history.copy(),
                step_number=self.current_step,
                total_tickets=len(self.tickets),
            )

        info = {
            "step": self.current_step,
            "total_steps": len(self.tickets),
            "episode_complete": self._done,
            "current_reward": reward.total,
            "cumulative_reward": sum(h["reward"] for h in self.history),
        }

        return observation, reward, self._done, info

    def state(self) -> Dict[str, Any]:
        """
        Get the current state of the environment.

        Returns:
            Dictionary containing full environment state
        """
        return {
            "task_type": self.task_type,
            "seed": self.seed,
            "current_step": self.current_step,
            "total_tickets": len(self.tickets),
            "done": self._done,
            "history": deepcopy(self.history),
            "tickets": [
                {
                    "ticket_id": t.ticket_id,
                    "message": t.message,
                    "category": t.category,
                    "priority": t.priority,
                }
                for t in self.tickets
            ],
            "cumulative_reward": sum(h["reward"] for h in self.history),
        }

    def _get_observation(self) -> Observation:
        """Get observation for current ticket."""
        if self.current_step >= len(self.tickets):
            # Terminal observation
            return Observation(
                ticket_id="",
                message="",
                history=self.history.copy(),
                step_number=self.current_step,
                total_tickets=len(self.tickets),
            )

        ticket = self.tickets[self.current_step]
        return Observation(
            ticket_id=ticket.ticket_id,
            message=ticket.message,
            history=self.history[-3:] if self.history else None,  # Last 3 steps for context
            step_number=self.current_step,
            total_tickets=len(self.tickets),
        )

    def _grade_action(self, action: Action, ticket: Ticket) -> Reward:
        """
        Grade an action against the ground truth.

        Scoring:
        - Category correct: +0.3
        - Priority correct: +0.3
        - Response quality: +0.4 (based on keyword matching)

        Args:
            action: Agent's action
            ticket: Ground truth ticket

        Returns:
            Reward object with breakdown
        """
        category_score = 0.0
        priority_score = 0.0
        response_score = 0.0

        # Category scoring (0.3 points)
        if action.category == ticket.category:
            category_score = 0.3

        # Priority scoring (0.3 points)
        if action.priority == ticket.priority:
            priority_score = 0.3

        # Response scoring (0.4 points) - keyword matching
        response_lower = action.response.lower()
        expected_keywords = ticket.expected_keywords

        if expected_keywords:
            matches = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
            response_score = 0.4 * (matches / len(expected_keywords))
        else:
            # If no expected keywords, give partial credit for non-empty response
            if action.response.strip():
                response_score = 0.2

        # Calculate total and clamp
        total = category_score + priority_score + response_score
        total = max(0.0, min(1.0, total))

        # Create breakdown string
        breakdown = (
            f"category: {category_score:.2f}/0.30, "
            f"priority: {priority_score:.2f}/0.30, "
            f"response: {response_score:.2f}/0.40"
        )

        return Reward(
            total=total,
            category_score=category_score,
            priority_score=priority_score,
            response_score=response_score,
            breakdown=breakdown,
        )

    def get_action_space(self) -> Dict[str, Any]:
        """Get the action space definition."""
        return {
            "category": ["billing", "technical", "account", "general"],
            "priority": ["low", "medium", "high"],
            "response": "string (customer-facing response)",
        }

    def get_observation_space(self) -> Dict[str, Any]:
        """Get the observation space definition."""
        return {
            "ticket_id": "string",
            "message": "string (customer query)",
            "history": "list of previous actions (optional)",
            "step_number": "int",
            "total_tickets": "int",
        }


# Convenience function for creating environment
def make_env(task_type: str = "easy", seed: int = 0) -> CustomerSupportTriageEnv:
    """
    Create a new environment instance.

    Args:
        task_type: Task difficulty
        seed: Random seed

    Returns:
        CustomerSupportTriageEnv instance
    """
    return CustomerSupportTriageEnv(task_type=task_type, seed=seed)
