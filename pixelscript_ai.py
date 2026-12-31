import requests


OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "gemma4"


def build_user_message(question, document_text=""):
    return (
        f"{question}\n\nDocument context:\n{document_text}"
        if document_text
        else question
    )


def ollama_chat(messages):
    response = requests.post(
        OLLAMA_CHAT_URL,
        json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    message = payload.get("message") if isinstance(payload, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError("Ollama returned an unexpected chat response.")
    return content
