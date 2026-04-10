"""
Gradio app for HuggingFace Spaces.
Provides a simple UI for interacting with the environment.
"""

import os
import json
import gradio as gr

from env import CustomerSupportTriageEnv
from models import Action

# Initialize environment
env = CustomerSupportTriageEnv(task_type="easy", seed=0)


def reset_env(task_type: str, seed: int):
    """Reset the environment."""
    global env
    env = CustomerSupportTriageEnv(task_type=task_type.lower(), seed=seed)
    obs, info = env.reset()

    return (
        f"Ticket ID: {obs.ticket_id}\n\nMessage:\n{obs.message}",
        f"Task: {task_type}, Seed: {seed}\nTotal tickets: {info['total_tickets']}",
        "",
        "0",
    )


def step_env(category: str, priority: str, response: str):
    """Take a step in the environment."""
    global env

    action = Action(category=category.lower(), priority=priority.lower(), response=response)
    obs, reward, done, info = env.step(action)

    obs_text = ""
    if not done:
        obs_text = f"Ticket ID: {obs.ticket_id}\n\nMessage:\n{obs.message}"
    else:
        obs_text = "Episode complete!"

    reward_info = (
        f"Total: {reward.total:.3f}\n"
        f"  Category: {reward.category_score:.3f}\n"
        f"  Priority: {reward.priority_score:.3f}\n"
        f"  Response: {reward.response_score:.3f}"
    )

    state = env.state()
    cumulative = state.get("cumulative_reward", 0)

    return (
        obs_text,
        reward_info,
        str(cumulative),
        "1" if done else "0",
    )


def get_state():
    """Get current environment state."""
    global env
    state = env.state()
    return json.dumps(state, indent=2)


# Gradio UI
with gr.Blocks(title="Customer Support Triage") as demo:
    gr.Markdown("# Customer Support Ticket Triage Environment")
    gr.Markdown("Interact with the OpenEnv environment directly in your browser.")

    with gr.Row():
        with gr.Column():
            task_type = gr.Dropdown(
                choices=["easy", "medium", "hard"],
                value="easy",
                label="Task Type",
            )
            seed = gr.Number(value=0, label="Seed", precision=0)
            reset_btn = gr.Button("Reset Environment", variant="primary")

        with gr.Column():
            category = gr.Dropdown(
                choices=["billing", "technical", "account", "general"],
                value="billing",
                label="Category",
            )
            priority = gr.Dropdown(
                choices=["low", "medium", "high"],
                value="medium",
                label="Priority",
            )
            response = gr.Textbox(
                label="Response",
                placeholder="Enter your response to the customer...",
                lines=4,
            )
            step_btn = gr.Button("Submit Action", variant="primary")

    with gr.Row():
        observation = gr.Textbox(label="Observation", lines=6)
        reward_info = gr.Textbox(label="Reward Breakdown", lines=6)

    with gr.Row():
        cumulative_reward = gr.Textbox(label="Cumulative Reward", value="0")
        done_status = gr.Textbox(label="Done (1=Yes, 0=No)", value="0")

    reset_btn.click(
        fn=reset_env,
        inputs=[task_type, seed],
        outputs=[observation, reward_info, cumulative_reward, done_status],
    )

    step_btn.click(
        fn=step_env,
        inputs=[category, priority, response],
        outputs=[observation, reward_info, cumulative_reward, done_status],
    )

    # Initialize on load
    demo.load(fn=reset_env, inputs=[task_type, seed], outputs=[observation, reward_info, cumulative_reward, done_status])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
