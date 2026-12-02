"""Unit tests for streaming in the Extended OpenAI Conversation agent.

Run with: python3 tests/test_conversation_streaming.py

No network, no Home Assistant and no openai package: the modules
conversation.py imports are replaced with fakes through sys.modules, and the
client speaks the standard chat-completions chunk protocol, so the real
query() and _async_handle_message() code runs unchanged.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any, ClassVar, Literal, Union, get_args, get_origin

REPO = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# A schema-checking stand-in for the pydantic models of the openai package.
# Only the fields conversation.py touches are declared.
# --------------------------------------------------------------------------

_REQUIRED = object()


def _convert(hint: Any, value: Any) -> Any:
    """Convert value according to a type hint, rejecting the wrong shape."""
    if value is None:
        return None
    origin = get_origin(hint)
    if origin is list:
        (item_hint,) = get_args(hint)
        return [_convert(item_hint, item) for item in value]
    if origin is Literal:
        allowed = get_args(hint)
        if value not in allowed:
            raise TypeError(f"expected one of {allowed}, got {value!r}")
        return value
    if origin is types.UnionType or origin is Union:
        for arg in get_args(hint):
            if arg is type(None):
                continue
            try:
                return _convert(arg, value)
            except TypeError:
                continue
        raise TypeError(f"no union member accepted {value!r}")
    if isinstance(hint, type) and issubclass(hint, _Model):
        if isinstance(value, dict):
            return hint.model_validate(value)
        if isinstance(value, hint):
            return value
        raise TypeError(f"expected {hint.__name__}, got {type(value).__name__}")
    if isinstance(hint, type) and not isinstance(value, hint):
        raise TypeError(f"expected {hint.__name__}, got {type(value).__name__}")
    return value


def _dump(value: Any, exclude_none: bool) -> Any:
    if isinstance(value, _Model):
        return value.model_dump(exclude_none=exclude_none)
    if isinstance(value, list):
        return [_dump(item, exclude_none) for item in value]
    return value


class _Model:
    """Minimal pydantic stand-in: declared fields, dict in, dict out."""

    _fields: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs: Any) -> None:
        unknown = set(kwargs) - set(self._fields)
        if unknown:
            raise TypeError(f"{type(self).__name__}: unexpected {sorted(unknown)}")
        for name, (hint, default) in self._fields.items():
            value = kwargs.get(name, default)
            if value is _REQUIRED:
                raise TypeError(f"{type(self).__name__}: missing required {name}")
            setattr(self, name, _convert(hint, value))

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        dumped = {}
        for name in self._fields:
            value = getattr(self, name)
            if exclude_none and value is None:
                continue
            dumped[name] = _dump(value, exclude_none)
        return dumped

    @classmethod
    def model_validate(cls, data: Any) -> Any:
        if isinstance(data, cls):
            return data
        return cls(**data)


class FunctionCall(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "arguments": (str, _REQUIRED),
        "name": (str, _REQUIRED),
    }


class Function(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "arguments": (str, _REQUIRED),
        "name": (str, _REQUIRED),
    }


class ChatCompletionMessageFunctionToolCall(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "id": (str, _REQUIRED),
        "function": (Function, _REQUIRED),
        "type": (Literal["function"], "function"),
    }


class ChatCompletionMessage(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "content": (str | None, None),
        "role": (Literal["assistant", "user", "system", "tool", "function"], _REQUIRED),
        "function_call": (FunctionCall | None, None),
        "tool_calls": (list[ChatCompletionMessageFunctionToolCall] | None, None),
        "refusal": (str | None, None),
    }


class CompletionUsage(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "completion_tokens": (int, _REQUIRED),
        "prompt_tokens": (int, _REQUIRED),
        "total_tokens": (int, _REQUIRED),
    }


class Choice(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "finish_reason": (
            Literal["stop", "length", "tool_calls", "content_filter", "function_call"]
            | None,
            None,
        ),
        "index": (int, 0),
        "message": (ChatCompletionMessage, _REQUIRED),
    }


class ChatCompletion(_Model):
    _fields: ClassVar[dict[str, Any]] = {
        "id": (str, _REQUIRED),
        "choices": (list[Choice], _REQUIRED),
        "created": (int, _REQUIRED),
        "model": (str, _REQUIRED),
        "object": (Literal["chat.completion"], "chat.completion"),
        "usage": (CompletionUsage | None, None),
    }


# --------------------------------------------------------------------------
# Fakes for the modules conversation.py imports.
# --------------------------------------------------------------------------


class ConversationResult:
    def __init__(self, response, conversation_id=None, continue_conversation=False):
        self.response = response
        self.conversation_id = conversation_id
        self.continue_conversation = continue_conversation

    def as_dict(self):
        return {
            "response": self.response.model_dump(),
            "conversation_id": self.conversation_id,
            "continue_conversation": self.continue_conversation,
        }


class IntentResponse:
    def __init__(self, language=None):
        self.language = language
        self.speech = None
        self.error = None

    def async_set_speech(self, speech, extra_details=None):
        self.speech = speech

    def async_set_error(self, code, text):
        self.error = (code, text)

    def model_dump(self):
        return {"speech": self.speech, "error": self.error}


class Template:
    def __init__(self, raw_prompt, hass):
        self.raw_prompt = raw_prompt

    def async_render(self, variables, parse_result=False):
        return "system prompt"


class FakeHass:
    def __init__(self):
        self.events = []
        self.config = types.SimpleNamespace(location_name="Test Home")
        self.states = types.SimpleNamespace(async_all=list)
        self.bus = types.SimpleNamespace(async_fire=self.async_fire)

    def async_fire(self, event_type, data):
        self.events.append((event_type, data))


def install_stubs() -> None:
    """Register the fake modules conversation.py imports."""
    openai_error = type("OpenAIError", (Exception,), {})

    openai = types.ModuleType("openai")
    openai_exceptions = types.ModuleType("openai._exceptions")
    openai_exceptions.OpenAIError = openai_error
    openai_types = types.ModuleType("openai.types")
    openai_types.__path__ = []
    openai_chat = types.ModuleType("openai.types.chat")
    openai_chat.__path__ = []
    chat_completion = types.ModuleType("openai.types.chat.chat_completion")
    chat_completion.ChatCompletion = ChatCompletion
    chat_completion.Choice = Choice
    chat_completion_message = types.ModuleType(
        "openai.types.chat.chat_completion_message"
    )
    chat_completion_message.ChatCompletionMessage = ChatCompletionMessage

    ha = types.ModuleType("homeassistant")
    ha.__path__ = []
    ha_components = types.ModuleType("homeassistant.components")
    ha_components.__path__ = []
    ha_conversation = types.ModuleType("homeassistant.components.conversation")
    ha_conversation.DOMAIN = "conversation"
    ha_conversation.ChatLog = type("ChatLog", (), {})
    ha_conversation.ConversationEntity = type("ConversationEntity", (), {})
    ha_conversation.ConversationEntityFeature = types.SimpleNamespace(CONTROL=1)
    ha_conversation.ConversationInput = type("ConversationInput", (), {})
    ha_conversation.ConversationResult = ConversationResult
    ha_conversation.AbstractConversationAgent = type(
        "AbstractConversationAgent", (), {}
    )
    ha_conversation.async_get_chat_log = lambda hass, session, user_input: None
    ha_homeassistant = types.ModuleType("homeassistant.components.homeassistant")
    ha_homeassistant.__path__ = []
    ha_exposed = types.ModuleType(
        "homeassistant.components.homeassistant.exposed_entities"
    )
    ha_exposed.async_should_expose = lambda hass, domain, entity_id: False
    ha_config_entries = types.ModuleType("homeassistant.config_entries")
    ha_config_entries.ConfigSubentry = type("ConfigSubentry", (), {})
    ha_const = types.ModuleType("homeassistant.const")
    ha_const.ATTR_NAME = "name"
    ha_const.MATCH_ALL = "*"
    ha_core = types.ModuleType("homeassistant.core")
    ha_core.HomeAssistant = type("HomeAssistant", (), {})
    ha_exceptions = types.ModuleType("homeassistant.exceptions")
    ha_exceptions.HomeAssistantError = type("HomeAssistantError", (Exception,), {})
    ha_exceptions.TemplateError = type("TemplateError", (Exception,), {})

    ha_helpers = types.ModuleType("homeassistant.helpers")
    ha_helpers.__path__ = []
    ha_helpers.device_registry = types.SimpleNamespace(
        DeviceInfo=lambda **kwargs: kwargs,
        DeviceEntryType=types.SimpleNamespace(SERVICE="service"),
    )
    ha_helpers.entity_registry = types.SimpleNamespace(
        async_get=lambda hass: types.SimpleNamespace(async_get=lambda entity_id: None)
    )
    ha_intent = types.ModuleType("homeassistant.helpers.intent")
    ha_intent.IntentResponse = IntentResponse
    ha_intent.IntentResponseErrorCode = types.SimpleNamespace(UNKNOWN="unknown")
    ha_helpers.intent = ha_intent
    ha_template = types.ModuleType("homeassistant.helpers.template")
    ha_template.Template = Template
    ha_helpers.template = ha_template
    ha_chat_session = types.ModuleType("homeassistant.helpers.chat_session")
    ha_chat_session.async_get_chat_session = lambda hass, conversation_id: None
    ha_entity_platform = types.ModuleType("homeassistant.helpers.entity_platform")
    ha_entity_platform.AddConfigEntryEntitiesCallback = type("Callback", (), {})

    package = types.ModuleType("custom_components")
    package.__path__ = [str(REPO / "custom_components")]
    integration = types.ModuleType("custom_components.extended_openai_conversation")
    integration.__path__ = [
        str(REPO / "custom_components" / "extended_openai_conversation")
    ]
    integration.ExtendedOpenAIConfigEntry = type("ExtendedOpenAIConfigEntry", (), {})
    helpers = types.ModuleType("custom_components.extended_openai_conversation.helpers")
    helpers.get_function_executor = get_function_executor

    sys.modules.update(
        {
            "openai": openai,
            "openai._exceptions": openai_exceptions,
            "openai.types": openai_types,
            "openai.types.chat": openai_chat,
            "openai.types.chat.chat_completion": chat_completion,
            "openai.types.chat.chat_completion_message": chat_completion_message,
            "homeassistant": ha,
            "homeassistant.components": ha_components,
            "homeassistant.components.conversation": ha_conversation,
            "homeassistant.components.homeassistant": ha_homeassistant,
            "homeassistant.components.homeassistant.exposed_entities": ha_exposed,
            "homeassistant.config_entries": ha_config_entries,
            "homeassistant.const": ha_const,
            "homeassistant.core": ha_core,
            "homeassistant.exceptions": ha_exceptions,
            "homeassistant.helpers": ha_helpers,
            "homeassistant.helpers.intent": ha_intent,
            "homeassistant.helpers.template": ha_template,
            "homeassistant.helpers.chat_session": ha_chat_session,
            "homeassistant.helpers.entity_platform": ha_entity_platform,
            "custom_components": package,
            "custom_components.extended_openai_conversation": integration,
            "custom_components.extended_openai_conversation.helpers": helpers,
        }
    )


# Function executions recorded by the fake function executor.
FUNCTION_CALLS: list[tuple[str, Any]] = []


def get_function_executor(function_type):
    """Fake executor: record the call and answer with a fixed result."""

    class Executor:
        def to_arguments(self, function):
            return function

        async def execute(self, hass, function, arguments, user_input, exposed):
            FUNCTION_CALLS.append((function.get("name"), arguments))
            return f"result of {function.get('name')}"

    return Executor()


install_stubs()

conversation = importlib.import_module(
    "custom_components.extended_openai_conversation.conversation"
)
const = importlib.import_module("custom_components.extended_openai_conversation.const")
exceptions = importlib.import_module(
    "custom_components.extended_openai_conversation.exceptions"
)

AGENT_ENTITY_ID = "conversation.extended_openai_conversation"


# --------------------------------------------------------------------------
# Fake OpenAI chunk stream.
# --------------------------------------------------------------------------


async def _aiter(items):
    for item in items:
        yield item


class Chunk:
    """One chat.completion.chunk, shaped as the SDK parses it."""

    def __init__(self, choices, usage=None):
        self.id = "chatcmpl-test"
        self.created = 1_700_000_000
        self.model = "gpt-4o-mini"
        self.object = "chat.completion.chunk"
        self.choices = choices
        self.usage = usage


def _choice(content=None, tool_calls=None, function_call=None, finish_reason=None):
    delta = types.SimpleNamespace(
        content=content, tool_calls=tool_calls, function_call=function_call
    )
    return types.SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)


def text(content, finish_reason=None):
    return Chunk([_choice(content=content, finish_reason=finish_reason)])


def tool_fragment(index, id=None, name=None, arguments=None, finish_reason=None):
    fragment = types.SimpleNamespace(
        index=index,
        id=id,
        type="function" if id else None,
        function=types.SimpleNamespace(name=name, arguments=arguments),
    )
    return Chunk([_choice(tool_calls=[fragment], finish_reason=finish_reason)])


def function_fragment(name=None, arguments=None, finish_reason=None):
    return Chunk(
        [
            _choice(
                function_call=types.SimpleNamespace(name=name, arguments=arguments),
                finish_reason=finish_reason,
            )
        ]
    )


def usage(total, completion):
    """The usage-only chunk that closes a stream with include_usage."""
    return Chunk(
        [],
        usage=CompletionUsage(
            prompt_tokens=total - completion,
            completion_tokens=completion,
            total_tokens=total,
        ),
    )


class FakeCompletions:
    """Stand-in for client.chat.completions, one canned stream per round."""

    def __init__(self, rounds):
        self._rounds = list(rounds)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return _aiter(self._rounds.pop(0))


class FakeChatLog:
    """Records what async_add_delta_content_stream is handed."""

    def __init__(self, conversation_id="conv-1"):
        self.conversation_id = conversation_id
        self.agent_ids = []
        self.deltas = []
        self.messages = []

    async def async_add_delta_content_stream(self, agent_id, stream):
        """Mimic Home Assistant's own accumulation of the deltas."""
        self.agent_ids.append(agent_id)
        content = None
        tool_calls = []
        async for delta in stream:
            self.deltas.append(delta)
            if "role" in delta:
                if content is not None or tool_calls:
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": tool_calls,
                        }
                    )
                content = delta.get("content")
                tool_calls = list(delta.get("tool_calls") or [])
                continue
            if delta.get("content") is not None:
                content = (content or "") + delta["content"]
            tool_calls += delta.get("tool_calls") or []
        if content is not None or tool_calls:
            self.messages.append(
                {"role": "assistant", "content": content, "tool_calls": tool_calls}
            )
            yield self.messages[-1]


def user_input(text_=None):
    return types.SimpleNamespace(
        text=text_ or "is the kitchen light on?",
        conversation_id=None,
        context=types.SimpleNamespace(user_id=None),
        device_id=None,
        language="en",
    )


def make_entity(completions, options=None):
    entity = conversation.ExtendedOpenAIAgentEntity.__new__(
        conversation.ExtendedOpenAIAgentEntity
    )
    entity.entity_id = AGENT_ENTITY_ID
    entity.options = options or {}
    entity.history = {}
    entity.subentry = types.SimpleNamespace(
        subentry_id="subentry-1", data=entity.options
    )
    entity.entry = types.SimpleNamespace(async_create_task=lambda *args, **kw: None)
    entity.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions)
    )
    entity.hass = FakeHass()
    return entity


def streamed_text(chat_log):
    """Text the chat log was handed, in order."""
    return "".join(
        delta["content"] for delta in chat_log.deltas if delta.get("content")
    )


# --------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------


def test_content_only_stream():
    """A plain answer is streamed once and rebuilt into the response."""
    completions = FakeCompletions(
        [
            [
                text("The kitchen "),
                text("light is on."),
                text(None, finish_reason="stop"),
                usage(total=42, completion=7),
            ]
        ]
    )
    entity = make_entity(completions)
    chat_log = FakeChatLog()

    query_response = asyncio.run(
        entity.query(user_input(), [{"role": "user", "content": "?"}], [], 0, chat_log)
    )
    response = query_response.response

    assert query_response.message.content == "The kitchen light is on."
    assert query_response.message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == 42
    assert response.usage.completion_tokens == 7
    dumped = response.model_dump(exclude_none=True)
    assert dumped["choices"][0]["message"]["content"] == "The kitchen light is on."
    assert json.dumps(dumped)

    assert completions.calls[0]["stream"] is True
    assert completions.calls[0]["stream_options"] == {"include_usage": True}

    assert chat_log.agent_ids == [AGENT_ENTITY_ID]
    assert chat_log.deltas[0] == {"role": "assistant"}
    assert [d["content"] for d in chat_log.deltas if "content" in d] == [
        "The kitchen ",
        "light is on.",
    ]
    assert streamed_text(chat_log) == "The kitchen light is on."
    assert streamed_text(chat_log).count("light is on") == 1
    assert chat_log.messages == [
        {"role": "assistant", "content": "The kitchen light is on.", "tool_calls": []}
    ]
    print("ok - content-only stream rebuilt, deltas contain the answer once")


def test_tool_calls_stream_and_assemble():
    """Tool call fragments are assembled and every round is streamed."""
    FUNCTION_CALLS.clear()
    completions = FakeCompletions(
        [
            [
                text("Let me check."),
                tool_fragment(
                    0, id="call_1", name="execute_services", arguments='{"list": ['
                ),
                tool_fragment(0, arguments='{"domain": "light", '),
                tool_fragment(0, arguments='"service": "turn_on"}]}'),
                tool_fragment(
                    1, id="call_2", name="execute_services", arguments='{"list"'
                ),
                tool_fragment(1, arguments=": []}"),
                text(None, finish_reason="tool_calls"),
                usage(total=120, completion=40),
            ],
            [
                text("The kitchen "),
                text("light is on."),
                text(None, finish_reason="stop"),
                usage(total=180, completion=12),
            ],
        ]
    )
    entity = make_entity(completions)
    chat_log = FakeChatLog()

    result = asyncio.run(entity._async_handle_message(user_input(), chat_log))

    # Both rounds were streamed, each answer exactly once.
    assert [d for d in chat_log.deltas if d == {"role": "assistant"}] == [
        {"role": "assistant"},
        {"role": "assistant"},
    ]
    assert streamed_text(chat_log) == "Let me check.The kitchen light is on."
    # No tool_calls delta is sent: HA's tool-boundary rule would then treat the
    # preamble as the streamed answer, while this integration runs tools itself.
    assert not any("tool_calls" in delta for delta in chat_log.deltas)
    assert [message["content"] for message in chat_log.messages] == [
        "Let me check.",
        "The kitchen light is on.",
    ]

    # Two tool calls, arguments reassembled from fragments, executed once each.
    assert [name for name, _ in FUNCTION_CALLS] == [
        "execute_service",
        "execute_service",
    ]
    assert FUNCTION_CALLS[0][1] == {"list": [{"domain": "light", "service": "turn_on"}]}
    assert FUNCTION_CALLS[1][1] == {"list": []}

    # The assistant tool_calls message is in the history sent on the next round.
    second_round_messages = completions.calls[1]["messages"]
    tool_call_message = second_round_messages[2]
    assert tool_call_message["role"] == "assistant"
    assert tool_call_message["content"] == "Let me check."
    assert tool_call_message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "execute_services",
                "arguments": '{"list": [{"domain": "light", "service": "turn_on"}]}',
            },
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "execute_services", "arguments": '{"list": []}'},
        },
    ]
    assert [message["role"] for message in second_round_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in second_round_messages[3:]] == [
        "call_1",
        "call_2",
    ]

    # Behaviour of the surrounding turn is unchanged.
    assert result.response.speech == "The kitchen light is on."
    assert result.continue_conversation is False
    assert entity.history["conv-1"][-1] == {
        "role": "assistant",
        "content": "The kitchen light is on.",
    }
    event_type, payload = entity.hass.events[0]
    assert event_type == const.EVENT_CONVERSATION_FINISHED
    assert payload["agent_id"] == "subentry-1"
    assert payload["response"]["choices"][0]["message"]["content"] == (
        "The kitchen light is on."
    )
    print("ok - tool calls assembled from fragments, both rounds streamed once")


def test_function_call_stream():
    """The legacy function_call path assembles name and arguments."""
    FUNCTION_CALLS.clear()
    completions = FakeCompletions(
        [
            [
                function_fragment(name="execute_services", arguments='{"list": ['),
                function_fragment(
                    arguments='{"domain": "light", "service": "turn_on"}]}'
                ),
                text(None, finish_reason="function_call"),
                usage(total=90, completion=30),
            ],
            [
                text("Done."),
                text(None, finish_reason="stop"),
                usage(total=99, completion=3),
            ],
        ]
    )
    entity = make_entity(completions)
    chat_log = FakeChatLog()

    result = asyncio.run(entity._async_handle_message(user_input(), chat_log))

    assert FUNCTION_CALLS == [
        ("execute_service", {"list": [{"domain": "light", "service": "turn_on"}]})
    ]
    function_message = completions.calls[1]["messages"][2]
    assert function_message == {
        "role": "function",
        "name": "execute_services",
        "content": "result of execute_service",
    }
    assert result.response.speech == "Done."
    # Only the final answer was handed to the chat log as text.
    assert streamed_text(chat_log) == "Done."
    print("ok - function_call fragments assembled, only the answer is streamed")


def test_length_finish_reason():
    """finish_reason length still raises TokenLengthExceededError with usage."""
    completions = FakeCompletions(
        [
            [
                text("truncated answ"),
                text(None, finish_reason="length"),
                usage(total=150, completion=150),
            ]
        ]
    )
    entity = make_entity(completions)
    chat_log = FakeChatLog()

    try:
        asyncio.run(
            entity.query(
                user_input(), [{"role": "user", "content": "?"}], [], 0, chat_log
            )
        )
    except exceptions.TokenLengthExceededError as err:
        assert err.token == 150, err.token
        assert "token length(`150`) exceeded" in str(err)
    else:
        raise AssertionError("TokenLengthExceededError not raised")
    print("ok - finish_reason length raises TokenLengthExceededError(150)")


def test_usage_triggers_truncation():
    """The usage from the final chunk still drives the truncation check."""
    completions = FakeCompletions(
        [
            [
                text("Hi."),
                text(None, finish_reason="stop"),
                usage(total=200, completion=2),
            ]
        ]
    )
    entity = make_entity(completions, {const.CONF_CONTEXT_THRESHOLD: 100})
    chat_log = FakeChatLog()
    truncated = []

    async def truncate(messages, exposed_entities, user_input):
        truncated.append(messages)

    entity.truncate_message_history = truncate
    asyncio.run(
        entity.query(user_input(), [{"role": "user", "content": "?"}], [], 0, chat_log)
    )

    assert len(truncated) == 1
    print("ok - usage above the threshold triggers truncate_message_history")


def main():
    tests = [
        test_content_only_stream,
        test_tool_calls_stream_and_assemble,
        test_function_call_stream,
        test_length_finish_reason,
        test_usage_triggers_truncation,
    ]
    for test in tests:
        test()
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    main()
