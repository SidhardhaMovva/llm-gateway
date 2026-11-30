"""Tests for per-tenant scoping: tool-call permissions and system prompt
isolation. These guard the boundary that keeps one tenant's instructions
and tools out of another tenant's request."""
from app.security.permissions import scope_tools_for_tenant
from app.security.prompt_isolation import apply_system_prompt_isolation


# --- tool-call permissions ----------------------------------------------

def test_no_tenant_config_leaves_tools_untouched():
    tools = [{"type": "function", "function": {"name": "search"}}]
    assert scope_tools_for_tenant(None, tools, "auto") == (tools, "auto")


def test_tenant_allowed_tools_keeps_tools_and_choice():
    tools = [{"type": "function", "function": {"name": "search"}}]
    assert scope_tools_for_tenant({"allow_tool_calls": True}, tools, "auto") == (tools, "auto")


def test_tenant_without_flag_defaults_to_allowed():
    tools = [{"type": "function", "function": {"name": "search"}}]
    assert scope_tools_for_tenant({}, tools, "auto") == (tools, "auto")


def test_tenant_denied_tools_strips_tools_and_choice():
    tools = [{"type": "function", "function": {"name": "search"}}]
    assert scope_tools_for_tenant({"allow_tool_calls": False}, tools, "auto") == (None, None)


def test_tenant_denied_tools_with_no_tools_still_strips_choice():
    assert scope_tools_for_tenant({"allow_tool_calls": False}, None, "auto") == (None, None)


# --- system prompt isolation --------------------------------------------

def test_no_override_returns_messages_unchanged():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hi"},
    ]
    assert apply_system_prompt_isolation(messages, None) == messages
    assert apply_system_prompt_isolation(messages, "") == messages
    assert apply_system_prompt_isolation(messages, "   ") == messages


def test_override_is_prepended_as_first_system_message():
    messages = [{"role": "user", "content": "Hi"}]
    out = apply_system_prompt_isolation(messages, "You are a support agent.")
    assert out == [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Hi"},
    ]


def test_override_merges_with_existing_system_message():
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Hi"},
    ]
    out = apply_system_prompt_isolation(messages, "You are a support agent.")
    assert out == [
        {"role": "system", "content": "You are a support agent.\n\nAnswer briefly."},
        {"role": "user", "content": "Hi"},
    ]


def test_override_does_not_duplicate_identical_system_content():
    messages = [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Hi"},
    ]
    out = apply_system_prompt_isolation(messages, "You are a support agent.")
    assert out == [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Hi"},
    ]


def test_multiple_system_messages_merge_in_order():
    messages = [
        {"role": "system", "content": "First."},
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "Second."},
    ]
    out = apply_system_prompt_isolation(messages, "Tenant prompt.")
    assert out == [
        {"role": "system", "content": "Tenant prompt.\n\nFirst.\n\nSecond."},
        {"role": "user", "content": "Hi"},
    ]


def test_override_does_not_reorder_non_system_messages():
    messages = [
        {"role": "user", "content": "One"},
        {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Three"},
    ]
    out = apply_system_prompt_isolation(messages, "Tenant prompt.")
    assert out[1:] == messages
    assert out[0] == {"role": "system", "content": "Tenant prompt."}


def test_override_is_stripped_of_surrounding_whitespace():
    out = apply_system_prompt_isolation([{"role": "user", "content": "Hi"}], "  Tenant prompt.  ")
    assert out[0] == {"role": "system", "content": "Tenant prompt."}
