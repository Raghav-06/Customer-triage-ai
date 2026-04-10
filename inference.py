"""
Inference script for the Customer Support Ticket Triage Environment.

Uses OpenAI API to run an AI agent through all three tasks.
Follows strict logging format for reproducibility.

Environment variables:
- API_BASE_URL: OpenAI API base URL (default: https://api.openai.com/v1)
- MODEL_NAME: Model identifier to use for inference
- OPENAI_API_KEY: API key for authentication
"""

import os
import sys
import json
import asyncio
from typing import Dict, Any, List, Optional

from openai import OpenAI

from models import Action, Observation
from env import CustomerSupportTriageEnv


# Configuration from environment
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Task configuration
TASK_NAME = "customer-support-triage"
BENCHMARK = "openenv"
MAX_STEPS = 10
SUCCESS_SCORE_THRESHOLD = 0.5
MAX_TOTAL_REWARD = 4.0  # 4 tickets * 1.0 max reward each


def log_start(task: str, env: str, model: str) -> None:
    """Log episode start."""
    print(f"[START] task={task}, env={env}, model={model}", flush=True)


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str] = None,
) -> None:
    """Log step result."""
    error_str = f", error={error}" if error else ""
    print(
        f"[STEP] step={step}, action={action!r}, reward={reward:+.2f}, done={done}{error_str}",
        flush=True,
    )


def log_end(
    success: bool,
    steps: int,
    score: float,
    rewards: List[float],
) -> None:
    """Log episode end."""
    print(
        f"[END] success={success}, steps={steps}, score={score:.3f}, rewards={rewards}",
        flush=True,
    )


def create_agent_prompt(task_type: str) -> str:
    """Create the system prompt for the agent based on task type."""

    base_prompt = """You are a customer support ticket triage agent. Your job is to analyze customer support tickets and:
1. Classify the issue into one of these categories: billing, technical, account, general
2. Assign a priority level: low, medium, or high
3. Generate a helpful, professional response to the customer

Category Guidelines:
- billing: Issues about charges, payments, invoices, refunds, subscriptions
- technical: Bugs, crashes, errors, API issues, feature malfunctions
- account: Password resets, email changes, account deletion, profile updates
- general: Questions about features, pricing, hours, documentation

Priority Guidelines:
- high: Urgent issues like crashes, data loss, account suspension, GDPR requests
- medium: Standard problems like errors, incorrect charges, feature issues
- low: General questions, how-to inquiries, feature requests

Response Guidelines:
- Be empathetic and professional
- Address the specific issue mentioned
- Include relevant keywords related to the issue
- Provide actionable next steps"""

    task_prompts = {
        "easy": f"""{base_prompt}

TASK: For this easy task, focus on correctly classifying the category. Priority and response are still required but only category will be graded.

Respond in this exact JSON format:
{{
    "category": "billing|technical|account|general",
    "priority": "low|medium|high",
    "response": "Your customer-facing response here"
}}""",

        "medium": f"""{base_prompt}

TASK: For this medium task, correctly classify the category AND assign the right priority. Response is still required but not graded.

Respond in this exact JSON format:
{{
    "category": "billing|technical|account|general",
    "priority": "low|medium|high",
    "response": "Your customer-facing response here"
}}""",

        "hard": f"""{base_prompt}

TASK: For this hard task, you must:
1. Correctly classify the category
2. Assign the appropriate priority
3. Generate a high-quality response with relevant keywords

All three components are graded. Make sure your response addresses the specific issue and includes relevant terminology.

Respond in this exact JSON format:
{{
    "category": "billing|technical|account|general",
    "priority": "low|medium|high",
    "response": "Your customer-facing response here"
}}""",
    }

    return task_prompts.get(task_type, task_prompts["easy"])


def get_model_message(
    client: OpenAI,
    step: int,
    observation: Observation,
    last_reward: float,
    history: List[str],
    task_type: str,
) -> Dict[str, Any]:
    """Get action from the model."""
    system_prompt = create_agent_prompt(task_type)

    user_message = f"""Ticket ID: {observation.ticket_id}

Customer Message:
{observation.message}

Previous step reward: {last_reward:+.2f}

Please analyze this ticket and provide your classification, priority, and response."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,  # Deterministic for reproducibility
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        action_data = json.loads(content)

        return {
            "category": action_data.get("category", "general"),
            "priority": action_data.get("priority", "medium"),
            "response": action_data.get("response", "Thank you for contacting support."),
        }

    except Exception as exc:
        print(f"[DEBUG] Model request failed at step {step}: {exc}", flush=True)
        return {
            "category": "general",
            "priority": "medium",
            "response": "Thank you for contacting support. We will look into your issue.",
        }


async def run_task(
    client: OpenAI,
    task_type: str,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Run a single task through the environment.

    Args:
        client: OpenAI client
        task_type: Task difficulty
        seed: Random seed

    Returns:
        Dictionary with task results
    """
    env = CustomerSupportTriageEnv(task_type=task_type, seed=seed)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_type, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Reset environment
        result = env.reset(task_type=task_type, seed=seed)
        observation, info = result

        last_reward = 0.0
        done = False

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            # Get action from model
            action_data = get_model_message(
                client, step, observation, last_reward, history, task_type
            )

            # Create action object
            action = Action(**action_data)

            # Take step
            observation, reward, done, info = env.step(action)

            reward_value = reward.total if reward else 0.0

            rewards.append(reward_value)
            steps_taken = step

            log_step(
                step=step,
                action=f"{action_data['category']}/{action_data['priority']}",
                reward=reward_value,
                done=done,
            )

            history.append(f"Step {step}: {action_data!r} -> reward {reward_value:+.2f}")

            if done:
                break

        # Calculate score
        total_reward = sum(rewards)
        score = min(max(total_reward / MAX_TOTAL_REWARD, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Task execution failed: {e}", flush=True)
        success = False
        score = 0.0

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {
        "task_type": task_type,
        "seed": seed,
        "success": success,
        "score": score,
        "steps": steps_taken,
        "total_reward": sum(rewards),
        "rewards": rewards,
    }


async def main() -> None:
    """Main entry point for inference."""
    print("=" * 60, flush=True)
    print("Customer Support Ticket Triage - Inference")
    print("=" * 60, flush=True)
    print(f"API Base URL: {API_BASE_URL}", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Task: {TASK_NAME}", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)

    # Validate API key
    if not OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY environment variable is not set", flush=True)
        sys.exit(1)

    # Initialize OpenAI client
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key=OPENAI_API_KEY,
    )

    results: List[Dict[str, Any]] = []

    # Run all three tasks
    for task_type in ["easy", "medium", "hard"]:
        print("-" * 40, flush=True)
        result = await run_task(client, task_type=task_type, seed=0)
        results.append(result)
        print("-" * 40, flush=True)
        print(flush=True)

    # Summary
    print("=" * 60, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 60, flush=True)

    total_score = 0.0
    for result in results:
        status = "✓" if result["success"] else "✗"
        print(
            f"{status} {result['task_type']}: score={result['score']:.3f}, "
            f"total_reward={result['total_reward']:.3f}",
            flush=True,
        )
        total_score += result["score"]

    overall_score = total_score / len(results)
    overall_success = overall_score >= SUCCESS_SCORE_THRESHOLD

    print(flush=True)
    print(f"Overall Score: {overall_score:.3f}", flush=True)
    print(f"Overall Success: {overall_success}", flush=True)
    print("=" * 60, flush=True)

    # Output JSON results for programmatic access
    output = {
        "model": MODEL_NAME,
        "task": TASK_NAME,
        "tasks": results,
        "overall_score": overall_score,
        "overall_success": overall_success,
    }

    print(flush=True)
    print("JSON Results:")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
