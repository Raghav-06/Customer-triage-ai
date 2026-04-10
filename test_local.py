"""
Local test script - No API key required.
Simulates agent actions to verify environment works correctly.
"""

from env import CustomerSupportTriageEnv
from models import Action


def get_simulated_action(observation, task_type: str) -> Action:
    """
    Simulate an agent action based on ticket content.
    This is a simple rule-based simulator for testing.
    """
    message_lower = observation.message.lower()

    # Simple keyword-based classification
    if any(word in message_lower for word in ["charge", "refund", "invoice", "payment", "billing"]):
        category = "billing"
    elif any(word in message_lower for word in ["crash", "error", "api", "bug", "loading"]):
        category = "technical"
    elif any(word in message_lower for word in ["password", "email", "delete", "account", "gdpr"]):
        category = "account"
    else:
        category = "general"

    # Simple priority assignment
    if any(word in message_lower for word in ["crash", "urgent", "suspended", "gdpr", "delete"]):
        priority = "high"
    elif any(word in message_lower for word in ["error", "incorrect", "not working", "issue"]):
        priority = "medium"
    else:
        priority = "low"

    # Generate response
    response = f"Thank you for contacting support regarding your {category} issue. "
    response += f"We have classified this as {priority} priority. "
    response += f"Our team will address your concern: {observation.message[:50]}..."

    return Action(category=category, priority=priority, response=response)


def run_local_test():
    """Run local test without API calls."""
    print("=" * 60)
    print("Customer Support Ticket Triage - Local Test")
    print("=" * 60)
    print()

    results = []

    for task_type in ["easy", "medium", "hard"]:
        print("-" * 40)
        print(f"[START] task={task_type}, seed=0, mode=simulated")

        env = CustomerSupportTriageEnv(task_type=task_type, seed=0)
        observation, info = env.reset(task_type=task_type, seed=0)

        total_reward = 0.0
        step_count = 0
        done = False

        while not done:
            # Get simulated action
            action = get_simulated_action(observation, task_type)

            # Take step
            observation, reward, done, info = env.step(action)

            print(
                f"[STEP] step={step_count}, ticket_id={info.get('step', step_count)}, "
                f"category={action.category}, priority={action.priority}, "
                f"reward={reward.total:.3f}"
            )

            total_reward += reward.total
            step_count += 1

        avg_reward = total_reward / step_count if step_count > 0 else 0.0

        print(
            f"[END] task={task_type}, total_reward={total_reward:.3f}, "
            f"avg_reward={avg_reward:.3f}, steps={step_count}"
        )
        print()

        results.append({
            "task_type": task_type,
            "avg_reward": avg_reward,
            "total_reward": total_reward,
            "steps": step_count,
        })

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total_score = 0.0
    for result in results:
        print(f"{result['task_type']}: {result['avg_reward']:.3f} avg reward")
        total_score += result["avg_reward"]

    overall_score = total_score / len(results)
    print(f"\nOverall Score: {overall_score:.3f}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_local_test()
