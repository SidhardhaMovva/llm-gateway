"""Tests for request validation at the API boundary.

A malformed request used to travel through authentication and rate
limiting and fail at the provider, where it looked like a provider
error, triggered a fallback attempt, and wrote an audit row. The
schema now rejects it up front, so it consumes no budget and reaches
no provider.
"""
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.schemas import ChatRequest

VALID = {"model": "gpt-4", "messages": [{"role": "user", "content": "Hi"}]}


def test_valid_request_passes_unchanged():
    request = ChatRequest(**VALID, temperature=0.5, max_tokens=100)
    assert request.model == "gpt-4"
    assert request.temperature == 0.5
    assert request.max_tokens == 100


def test_model_is_stripped_and_must_not_be_blank():
    assert ChatRequest(**{**VALID, "model": " gpt-4 "}).model == "gpt-4"
    with pytest.raises(ValidationError):
        ChatRequest(**{**VALID, "model": "  "})


def test_messages_must_not_be_empty():
    with pytest.raises(ValidationError):
        ChatRequest(model="gpt-4", messages=[])


def test_unknown_role_is_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(
            model="gpt-4", messages=[{"role": "narrator", "content": "Hi"}]
        )


def test_user_message_needs_content():
    with pytest.raises(ValidationError):
        ChatRequest(model="gpt-4", messages=[{"role": "user"}])


def test_assistant_message_needs_content_or_tool_calls():
    with pytest.raises(ValidationError):
        ChatRequest(model="gpt-4", messages=[{"role": "assistant"}])
    # Tool calls alone are a complete assistant turn.
    request = ChatRequest(
        model="gpt-4",
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            }
        ],
    )
    assert request.messages[0].tool_calls[0]["id"] == "call-1"


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_temperature_outside_openai_range_is_rejected(temperature):
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, temperature=temperature)


@pytest.mark.parametrize("temperature", [0.0, 2.0])
def test_temperature_range_edges_are_allowed(temperature):
    assert ChatRequest(**VALID, temperature=temperature).temperature == temperature


@pytest.mark.parametrize("max_tokens", [0, -10])
def test_non_positive_max_tokens_is_rejected(max_tokens):
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, max_tokens=max_tokens)


def test_empty_tools_list_normalizes_to_none():
    assert ChatRequest(**VALID, tools=[]).tools is None


def test_tool_choice_without_tools_is_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, tool_choice="auto")
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, tools=[], tool_choice="auto")


def test_unknown_tool_choice_string_is_rejected():
    tool = {"type": "function", "function": {"name": "get_weather"}}
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, tools=[tool], tool_choice="sometimes")
    assert ChatRequest(**VALID, tools=[tool], tool_choice="required").tool_choice == "required"


def test_malformed_request_is_422_before_the_handler_runs():
    # No lifespan context: validation rejects the body before the
    # endpoint (and therefore before auth, rate limiting, or any
    # provider call) ever runs, so no database or Redis is needed.
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4", "messages": [], "temperature": 5},
    )
    assert response.status_code == 422
