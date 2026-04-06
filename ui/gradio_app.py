import os
from typing import Any

import gradio as gr
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def call_chat_api(message: str, history: list[dict[str, str]]) -> str:
    transformed_history: list[tuple[str, str]] = []
    for item in history:
        if item.get("role") == "user":
            user_message = item.get("content", "")
            transformed_history.append((user_message, ""))
        elif item.get("role") == "assistant" and transformed_history:
            last_user, _ = transformed_history[-1]
            transformed_history[-1] = (last_user, item.get("content", ""))

    payload: dict[str, Any] = {
        "question": message,
        "history": transformed_history,
    }

    response = requests.post(f"{API_BASE_URL}/api/chat", json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data["answer"]


def chatbot_reply(message: str, history: list[dict[str, str]]) -> str:
    try:
        return call_chat_api(message, history)
    except requests.RequestException as exc:
        return f"API error: {exc}. Ensure FastAPI is running at {API_BASE_URL}."


with gr.Blocks(title="Customer Support Chatbot") as demo:
    gr.Markdown("# Customer Support Chatbot")
    gr.Markdown(
        "Ask questions based on your data.txt knowledge base. "
        "Run FastAPI first, then use this Gradio interface."
    )

    gr.ChatInterface(
        fn=chatbot_reply,
        type="messages",
        title="Support Assistant",
        description="Powered by FastAPI + open-source Hugging Face models",
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
