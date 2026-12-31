import pytest

import pixelscript_ai


def test_build_user_message_always_uses_document_context():
    message = pixelscript_ai.build_user_message(
        "Summarize this",
        document_text="whole document",
    )

    assert message == "Summarize this\n\nDocument context:\nwhole document"


def test_build_user_message_without_document_uses_question_only():
    assert pixelscript_ai.build_user_message("Question") == "Question"


def test_ollama_chat_uses_local_chat_api(monkeypatch):
    received = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "Hello"}}

    def fake_post(url, **kwargs):
        received["url"] = url
        received.update(kwargs)
        return Response()

    monkeypatch.setattr(pixelscript_ai.requests, "post", fake_post)
    messages = [{"role": "user", "content": "Hi"}]

    assert pixelscript_ai.ollama_chat(messages) == "Hello"
    assert received["url"] == "http://127.0.0.1:11434/api/chat"
    assert received["json"] == {
        "model": "gemma4",
        "messages": messages,
        "stream": False,
    }
    assert received["timeout"] == 120


def test_ollama_chat_rejects_unexpected_response(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {}}

    monkeypatch.setattr(pixelscript_ai.requests, "post", lambda *args, **kwargs: Response())

    with pytest.raises(ValueError, match="unexpected chat response"):
        pixelscript_ai.ollama_chat([])
