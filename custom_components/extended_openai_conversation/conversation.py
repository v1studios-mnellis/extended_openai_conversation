"""Extended OpenAI Conversation agent entity."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any, Literal

from openai._exceptions import OpenAIError
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
import yaml

from homeassistant.components import conversation
from homeassistant.components.conversation import (
    AssistantContent,
    ChatLog,
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
    async_get_chat_log,
)
from homeassistant.components.conversation.agent_manager import get_agent_manager
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.components.media_player.const import INTENT_MEDIA_SEARCH_AND_PLAY
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import ATTR_NAME, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import (
    device_registry as dr,
    entity_registry as er,
    intent,
    template,
)
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import ExtendedOpenAIConfigEntry
from .const import (
    CONF_ATTACH_USERNAME,
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_FUNCTIONS,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_USE_TOOLS,
    DEFAULT_ATTACH_USERNAME,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONF_FUNCTIONS,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_USE_TOOLS,
    DOMAIN,
    EVENT_CONVERSATION_FINISHED,
)
from .exceptions import (
    FunctionLoadFailed,
    FunctionNotFound,
    InvalidFunction,
    ParseArgumentsFailed,
    TokenLengthExceededError,
)
from .helpers import get_function_executor

_LOGGER = logging.getLogger(__name__)

# Qwen-family models sometimes emit their native tool-call block as plain
# answer text instead of as a structured tool call. Spoken, the Dot reads the
# raw XML aloud (docs/log 2026-12-31, home-tools). Everything from this marker
# on is cut from both the streamed and the final text; a structured tool call
# in the same message still executes normally.
NATIVE_TOOL_CALL_MARKER = "<tool_call>"


def _cut_at_native_tool_call(text: str) -> tuple[str, bool]:
    """Return text cut before the first native tool-call marker, and whether cut."""
    index = text.find(NATIVE_TOOL_CALL_MARKER)
    if index == -1:
        return text, False
    return text[:index], True


def _strip_dangling_marker_prefix(text: str) -> str:
    """Drop a trailing fragment that is a proper prefix of the marker (>= 2 chars)."""
    for size in range(min(len(NATIVE_TOOL_CALL_MARKER) - 1, len(text)), 1, -1):
        if NATIVE_TOOL_CALL_MARKER.startswith(text[-size:]):
            return text[:-size]
    return text


class StreamedResponse:
    """Accumulate chat completion chunks into the response they replace."""

    def __init__(self) -> None:
        """Initialize the accumulator."""
        self.id: str | None = None
        self.created: int | None = None
        self.model: str | None = None
        self.content: list[str] = []
        self.function_call_name = ""
        self.function_call_arguments = ""
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage = None
        self.finish_reason: str | None = None
        # Set once a native tool-call marker has been cut from the text.
        self.cut_at_marker = False
        # Tail held back because it could still grow into the marker across
        # chunk boundaries; emitted once the next chunk proves otherwise.
        self._pending = ""

    def _filter_spoken(self, text: str) -> list[str]:
        """Content fragments with any native tool-call block cut out."""
        if self.cut_at_marker:
            return []
        text = self._pending + text
        self._pending = ""
        text, cut = _cut_at_native_tool_call(text)
        if cut:
            self.cut_at_marker = True
            return [text] if text else []
        hold = 0
        for size in range(
            min(len(NATIVE_TOOL_CALL_MARKER) - 1, len(text)), 0, -1
        ):
            if NATIVE_TOOL_CALL_MARKER.startswith(text[-size:]):
                hold = size
                break
        if hold:
            self._pending = text[len(text) - hold:]
            text = text[: len(text) - hold]
        return [text] if text else []

    def apply(self, chunk) -> list[str]:
        """Accumulate one chunk and return its content fragments."""
        if self.id is None:
            self.id = chunk.id
            self.created = chunk.created
            self.model = chunk.model

        # A usage-only chunk arrives last when include_usage is requested.
        if chunk.usage is not None:
            self.usage = chunk.usage

        if not chunk.choices:
            return []

        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            self.finish_reason = choice.finish_reason

        delta = choice.delta
        fragments: list[str] = []
        if delta.content:
            fragments = self._filter_spoken(delta.content)
            self.content.extend(fragments)

        if delta.function_call is not None:
            self.function_call_name += delta.function_call.name or ""
            self.function_call_arguments += delta.function_call.arguments or ""

        # Tool call arguments arrive as fragments that share a tool call index.
        for fragment in delta.tool_calls or []:
            tool_call = self.tool_calls.setdefault(
                fragment.index,
                {
                    "id": fragment.id or "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            tool_call["function"]["name"] += fragment.function.name or ""
            tool_call["function"]["arguments"] += fragment.function.arguments or ""

        return fragments

    def build(self) -> ChatCompletion:
        """Rebuild the response the rest of this module reads."""
        content = "".join(self.content) + self._pending
        if not self.cut_at_marker:
            # The stream can end mid-marker; a dangling prefix is not an answer.
            content = _strip_dangling_marker_prefix(content)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content or None,
        }
        if self.function_call_name or self.function_call_arguments:
            message["function_call"] = {
                "name": self.function_call_name,
                "arguments": self.function_call_arguments,
            }
        if self.tool_calls:
            message["tool_calls"] = [
                self.tool_calls[index] for index in sorted(self.tool_calls)
            ]
        response: dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [
                {"index": 0, "finish_reason": self.finish_reason, "message": message}
            ],
        }
        if self.usage is not None:
            response["usage"] = self.usage.model_dump()
        return ChatCompletion.model_validate(response)


async def _async_transform_stream(
    stream: AsyncIterable[Any],
    streamed_response: StreamedResponse,
) -> AsyncGenerator[dict[str, Any], None]:
    """Forward text deltas to the chat log while accumulating the response.

    A role delta starts each round, which makes the pipeline put a space between
    the rounds instead of running them together in the TTS stream.

    No tool_calls delta is emitted: the pipeline starts streaming TTS once it
    has seen text and then a tool call, and this integration runs the tools
    itself. Such a delta would put a short preamble on the TTS stream as if it
    were the answer. Without one, streaming only starts once the turn has
    produced more than STREAM_RESPONSE_CHARS of text, so a turn that stays under
    it is spoken once, from the final response, at intent-end.
    """
    yield {"role": "assistant"}
    async for chunk in stream:
        for content in streamed_response.apply(chunk):
            yield {"content": content}


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ExtendedOpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the OpenAI Conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue

        async_add_entities(
            [ExtendedOpenAIAgentEntity(hass, config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class ExtendedOpenAIAgentEntity(
    ConversationEntity, conversation.AbstractConversationAgent
):
    """OpenAI conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = ConversationEntityFeature.CONTROL
    _attr_supports_streaming = True

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ExtendedOpenAIConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the agent."""
        self.hass = hass
        self.entry = entry
        self.subentry = subentry
        self.history: dict[str, list[dict]] = {}

        self.options = subentry.data
        self._attr_unique_id = subentry.subentry_id

        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenAI",
            model=self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        self.client = entry.runtime_data

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process a sentence."""
        with (
            async_get_chat_session(self.hass, user_input.conversation_id) as session,
            async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            if (
                local := await self._async_answer_locally(user_input, chat_log)
            ) is not None:
                return local
            return await self._async_handle_message(user_input, chat_log)

    async def _async_answer_locally(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult | None:
        """Answer from Home Assistant's own sentence matcher, before the model.

        The pipeline's local stage (`prefer_local_intents`) discards two kinds of
        match before an agent is called, because this entity holds CONTROL: a
        `HassGetState` match (`assist_pipeline/default_pipeline.py`, its local
        fallback filter and the branch that installs it), and any match that
        resolves to `NO_INTENT_MATCH` or `NO_VALID_TARGETS`
        (`conversation/default_agent.py`, `async_handle_intents`). Both then cost a
        model call: measured 2026-12-02 on the `Hermes voice` pipeline, a house-state
        question took 495-2267 ms and an unresolved control target 594-695 ms, where
        the same phrases answered locally take 5-13 ms with one wording instead of
        three.

        This calls only what the pipeline already called - strict recognition against
        exposed entities, then the same processing step, so the wording is Home
        Assistant's own - and keeps the response instead of discarding it. It adds no
        behaviour: `NO_INTENT_MATCH` still falls through to the model as before, and
        media search is left to the model deliberately, which is why the filter above
        drops it.

        It applies to every caller of this agent, not only to the pipeline: on a
        pipeline with `prefer_local_intents` off, a strict local match now answers here
        instead of reaching the model. Any failure falls through to the model, so a
        core change cannot turn a voice turn into an error.
        """
        try:
            return await self._async_local_intent_result(user_input, chat_log)
        except Exception:  # noqa: BLE001 - the model must answer if the probe breaks
            _LOGGER.exception(
                "Local intent probe failed for %r; falling back to the model",
                user_input.text,
            )
            return None

    async def _async_local_intent_result(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult | None:
        """Strict local match, processed and kept; see _async_answer_locally.

        The two private names are pinned to HA 2026.12: recognition returns a
        ranked list (``async_recognize_intents``, plural) and processing goes
        through ``_async_process_intent_results`` with ``discard_no_targets``.
        HA 2026.11's singular ``async_recognize_intent`` and the
        ``discard_match_errors`` keyword are gone there, and calling them used
        to raise into the ``except Exception`` below, which silently sent every
        agent-bound turn to the model (found 2026-12-25). Ceiling: if core
        renames these again the probe degrades the same silent way — grep this
        method once per HA upgrade; the call shapes are pinned in
        tests/test_conversation_streaming.py.
        """
        default_agent = get_agent_manager(self.hass).default_agent
        if default_agent is None:
            return None

        # The default agent checks automation sentence triggers before intent
        # recognition (DefaultAgent._async_handle_message); mirror that order
        # here or an automation's sentence is never seen on the agent-bound
        # path (kitchen timer ring-stop, 2027-01-01). async_recognize_intents
        # alone does not include trigger sentences.
        if trigger_result := await default_agent.async_recognize_sentence_trigger(
            user_input
        ):
            response_text = await default_agent._handle_trigger_result(  # noqa: SLF001
                trigger_result, user_input, chat_log
            )
            response = intent.IntentResponse(
                language=user_input.language or self.hass.config.language
            )
            response.async_set_speech(response_text)
            return ConversationResult(
                response=response, conversation_id=chat_log.conversation_id
            )

        results = await default_agent.async_recognize_intents(
            user_input, strict_intents_only=True
        )
        results = [
            result
            for result in results
            if result.intent.name != INTENT_MEDIA_SEARCH_AND_PLAY
            and not self._is_unmatched_person_zone_query(result)
        ]
        if not results:
            return None
        # discard_no_targets=False keeps a NO_VALID_TARGETS answer — HA's own
        # wording — instead of handing it back to the model, as measured
        # 2026-12-02; the native async_handle_intents discards those.
        response = await default_agent._async_process_intent_results(  # noqa: SLF001
            results, user_input, chat_log, discard_no_targets=False
        )
        if response.error_code is intent.IntentResponseErrorCode.NO_INTENT_MATCH:
            return None
        _LOGGER.debug(
            "Answered %r locally with %s, no model call",
            user_input.text,
            results[0].intent.name,
        )
        chat_log.async_add_assistant_content_without_tools(
            AssistantContent(
                agent_id=user_input.agent_id,
                content=response.speech.get("plain", {}).get("speech", ""),
            )
        )
        return ConversationResult(
            response=response, conversation_id=chat_log.conversation_id
        )

    def _is_unmatched_person_zone_query(self, result: Any) -> bool:
        """Skip HassGetState person queries that steal 'who is ...' questions.

        HA's built-in ``who is [<in>] [<the>] {zone:state}`` template treats
        ``{zone}`` as a wildcard, so general questions like "Who is the
        President of the United States?" match ``HassGetState(domain="person")``
        and answer "Not any" (or ``NO_VALID_TARGETS`` when no person is
        exposed) instead of reaching the model. Only keep the match local when
        at least one person is exposed and the state slot is a real zone.
        """
        if result.intent.name != intent.INTENT_GET_STATE:
            return False
        entities = getattr(result, "entities", None) or {}
        domain_entity = entities.get("domain")
        if domain_entity is None or domain_entity.value != "person":
            return False
        has_exposed_person = any(
            async_should_expose(self.hass, conversation.DOMAIN, entity_id)
            for entity_id in self.hass.states.async_entity_ids("person")
        )
        if not has_exposed_person:
            return True
        state_entity = entities.get("state")
        if state_entity is None or not isinstance(state_entity.value, str):
            return False
        known_zones = {"home", "not_home", "away"}
        for zone_state in self.hass.states.async_all("zone"):
            known_zones.add(zone_state.object_id.casefold())
            known_zones.add(zone_state.name.casefold())
        return state_entity.value.casefold() not in known_zones

    async def _async_handle_message(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Call the API."""
        exposed_entities = self.get_exposed_entities()

        conversation_id = chat_log.conversation_id
        if conversation_id in self.history:
            messages = self.history[conversation_id]
        else:
            user_input.conversation_id = conversation_id
            try:
                system_message = self._generate_system_message(
                    exposed_entities, user_input
                )
            except TemplateError as err:
                _LOGGER.error("Error rendering prompt: %s", err)
                intent_response = intent.IntentResponse(language=user_input.language)
                intent_response.async_set_error(
                    intent.IntentResponseErrorCode.UNKNOWN,
                    f"Sorry, I had a problem with my template: {err}",
                )
                return conversation.ConversationResult(
                    response=intent_response, conversation_id=conversation_id
                )
            messages = [system_message]
        user_message = {"role": "user", "content": user_input.text}
        if self.options.get(CONF_ATTACH_USERNAME, DEFAULT_ATTACH_USERNAME):
            user = user_input.context.user_id
            if user is not None:
                user_message[ATTR_NAME] = user

        messages.append(user_message)

        try:
            query_response = await self.query(
                user_input, messages, exposed_entities, 0, chat_log
            )
        except OpenAIError as err:
            _LOGGER.error(err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Sorry, I had a problem talking to OpenAI: {err}",
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )
        except HomeAssistantError as err:
            _LOGGER.error(err, exc_info=err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Something went wrong: {err}",
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        msg = query_response.message.model_dump(exclude_none=True)
        if msg.get("tool_calls") == []:
            msg.pop("tool_calls", None)
        messages.append(msg)
        self.history[conversation_id] = messages

        self.hass.bus.async_fire(
            EVENT_CONVERSATION_FINISHED,
            {
                "response": query_response.response.model_dump(),
                "user_input": user_input,
                "messages": messages,
                "agent_id": self.subentry.subentry_id,
            },
        )

        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(query_response.message.content)

        # Detect if LLM is asking a follow-up question to enable continued conversation
        response_text = query_response.message.content or ""
        should_continue = response_text.rstrip().endswith("?") or any(
            phrase in response_text.lower()
            for phrase in [
                "which one",
                "would you like",
                "do you want",
                "would you prefer",
                "which do you",
                "what would you",
                "shall i",
                "should i",
                "choose from",
                "select from",
                "pick from",
            ]
        )

        return conversation.ConversationResult(
            response=intent_response,
            conversation_id=conversation_id,
            continue_conversation=should_continue,
        )

    def _generate_system_message(
        self, exposed_entities, user_input: conversation.ConversationInput
    ):
        raw_prompt = self.options.get(CONF_PROMPT, DEFAULT_PROMPT)
        prompt = self._async_generate_prompt(raw_prompt, exposed_entities, user_input)
        return {"role": "system", "content": prompt}

    def _async_generate_prompt(
        self,
        raw_prompt: str,
        exposed_entities,
        user_input: conversation.ConversationInput,
    ) -> str:
        """Generate a prompt for the user."""
        return template.Template(raw_prompt, self.hass).async_render(
            {
                "ha_name": self.hass.config.location_name,
                "exposed_entities": exposed_entities,
                "current_device_id": user_input.device_id,
            },
            parse_result=False,
        )

    def get_exposed_entities(self):
        states = [
            state
            for state in self.hass.states.async_all()
            if async_should_expose(self.hass, conversation.DOMAIN, state.entity_id)
        ]
        entity_registry = er.async_get(self.hass)
        exposed_entities = []
        for state in states:
            entity_id = state.entity_id
            entity = entity_registry.async_get(entity_id)

            aliases = []
            if entity and entity.aliases:
                aliases = entity.aliases

            exposed_entities.append(
                {
                    "entity_id": entity_id,
                    "name": state.name,
                    "state": self.hass.states.get(entity_id).state,
                    "aliases": aliases,
                }
            )
        return exposed_entities

    def get_functions(self):
        try:
            function = self.options.get(CONF_FUNCTIONS)
            result = yaml.safe_load(function) if function else DEFAULT_CONF_FUNCTIONS
            if result:
                for setting in result:
                    function_executor = get_function_executor(
                        setting["function"]["type"]
                    )
                    setting["function"] = function_executor.to_arguments(
                        setting["function"]
                    )
            return result
        except (InvalidFunction, FunctionNotFound) as e:
            raise e
        except:
            raise FunctionLoadFailed()

    async def truncate_message_history(
        self, messages, exposed_entities, user_input: conversation.ConversationInput
    ):
        """Truncate message history."""
        strategy = self.options.get(
            CONF_CONTEXT_TRUNCATE_STRATEGY, DEFAULT_CONTEXT_TRUNCATE_STRATEGY
        )

        if strategy == "clear":
            last_user_message_index = None
            for i in reversed(range(len(messages))):
                if messages[i]["role"] == "user":
                    last_user_message_index = i
                    break

            if last_user_message_index is not None:
                del messages[1:last_user_message_index]
                # refresh system prompt when all messages are deleted
                messages[0] = self._generate_system_message(
                    exposed_entities, user_input
                )

    async def query(
        self,
        user_input: conversation.ConversationInput,
        messages,
        exposed_entities,
        n_requests,
        chat_log: ChatLog,
    ) -> OpenAIQueryResponse:
        """Process a sentence."""
        model = self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL)
        max_tokens = self.options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        top_p = self.options.get(CONF_TOP_P, DEFAULT_TOP_P)
        temperature = self.options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
        use_tools = self.options.get(CONF_USE_TOOLS, DEFAULT_USE_TOOLS)
        context_threshold = self.options.get(
            CONF_CONTEXT_THRESHOLD, DEFAULT_CONTEXT_THRESHOLD
        )
        functions = list(map(lambda s: s["spec"], self.get_functions()))
        function_call = "auto"
        if n_requests == self.options.get(
            CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        ):
            function_call = "none"

        tool_kwargs = {"functions": functions, "function_call": function_call}
        if use_tools:
            tool_kwargs = {
                "tools": [{"type": "function", "function": func} for func in functions],
                "tool_choice": function_call,
            }

        if len(functions) == 0:
            tool_kwargs = {}

        _LOGGER.info("Prompt for %s: %s", model, json.dumps(messages))

        # Determine which token parameter to use based on model
        # Newer models (gpt-4o, gpt-5, o1, o3, etc.) require max_completion_tokens
        model_lower = model.lower()
        use_new_token_param = any(
            model_lower.startswith(prefix) or f"-{prefix}" in model_lower
            for prefix in ("gpt-4o", "gpt-5", "o1", "o3", "o4")
        )
        token_kwargs = {"max_completion_tokens": max_tokens} if use_new_token_param else {"max_tokens": max_tokens}

        stream = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            top_p=top_p,
            temperature=temperature,
            user=user_input.conversation_id,
            **token_kwargs,
            **tool_kwargs,
            stream=True,
            stream_options={"include_usage": True},
        )

        # Rebuild the response from the chunks, handing the text deltas to the
        # chat log as they arrive so the pipeline emits intent-progress events
        # and can start TTS before the answer is complete.
        streamed_response = StreamedResponse()
        async for _content in chat_log.async_add_delta_content_stream(
            self.entity_id, _async_transform_stream(stream, streamed_response)
        ):
            pass
        response = streamed_response.build()

        _LOGGER.info("Response %s", json.dumps(response.model_dump(exclude_none=True)))

        if response.usage and response.usage.total_tokens > context_threshold:
            await self.truncate_message_history(messages, exposed_entities, user_input)

        choice: Choice = response.choices[0]
        message = choice.message

        if choice.finish_reason == "function_call" or (
            choice.finish_reason == "stop" and choice.message.function_call is not None
        ):
            return await self.execute_function_call(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests + 1,
                chat_log,
            )
        # Some OpenAI servers returns tool_calls=[] on normal "stop" completions.
        # Only enter tool execution when tool_calls is present AND non-empty.
        if message.tool_calls and (
            choice.finish_reason == "tool_calls" or choice.finish_reason == "stop"
        ):
            return await self.execute_tool_calls(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests + 1,
                chat_log,
            )
        if choice.finish_reason == "length":
            # usage is missing if the server ignored stream_options.
            raise TokenLengthExceededError(
                response.usage.completion_tokens if response.usage else max_tokens
            )

        if (
            streamed_response.cut_at_marker
            and not message.tool_calls
            and not (message.content or "").strip()
        ):
            # The whole answer was a leaked tool-call block and there is no
            # structured call to execute; say something honest, not nothing.
            message.content = "Sorry, I couldn't do that."

        return OpenAIQueryResponse(response=response, message=message)

    async def execute_function_call(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        chat_log: ChatLog,
    ) -> OpenAIQueryResponse:
        function_name = message.function_call.name
        function = next(
            (s for s in self.get_functions() if s["spec"]["name"] == function_name),
            None,
        )
        if function is not None:
            return await self.execute_function(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests,
                function,
                chat_log,
            )
        raise FunctionNotFound(function_name)

    async def execute_function(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        functionSpec,
        chat_log: ChatLog,
    ) -> OpenAIQueryResponse:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])

        try:
            arguments = json.loads(message.function_call.arguments)
        except json.decoder.JSONDecodeError as err:
            raise ParseArgumentsFailed(message.function_call.arguments) from err

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_executor = get_function_executor("composite")
            self.entry.async_create_task(
                self.hass,
                function_executor.execute(
                    self.hass,
                    self.get_delayed_function(function, arguments),
                    arguments,
                    user_input,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function_executor.execute(
                self.hass, function, arguments, user_input, exposed_entities
            )

        messages.append(
            {
                "role": "function",
                "name": message.function_call.name,
                "content": str(result),
            }
        )
        return await self.query(
            user_input, messages, exposed_entities, n_requests, chat_log
        )

    async def execute_tool_calls(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        chat_log: ChatLog,
    ) -> OpenAIQueryResponse:
        messages.append(message.model_dump(exclude_none=True))
        for tool in message.tool_calls:
            function_name = tool.function.name
            function = next(
                (s for s in self.get_functions() if s["spec"]["name"] == function_name),
                None,
            )
            if function is not None:
                result = await self.execute_tool_function(
                    user_input,
                    tool,
                    exposed_entities,
                    function,
                )

                messages.append(
                    {
                        "tool_call_id": tool.id,
                        "role": "tool",
                        "name": function_name,
                        "content": str(result),
                    }
                )
            else:
                raise FunctionNotFound(function_name)
        return await self.query(
            user_input, messages, exposed_entities, n_requests, chat_log
        )

    async def execute_tool_function(
        self,
        user_input: conversation.ConversationInput,
        tool,
        exposed_entities,
        functionSpec,
    ) -> Any:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])

        try:
            arguments = json.loads(tool.function.arguments)
        except json.decoder.JSONDecodeError as err:
            raise ParseArgumentsFailed(tool.function.arguments) from err

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_executor = get_function_executor("composite")
            self.entry.async_create_task(
                self.hass,
                function_executor.execute(
                    self.hass,
                    self.get_delayed_function(function, arguments),
                    arguments,
                    user_input,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function_executor.execute(
                self.hass, function, arguments, user_input, exposed_entities
            )
        return result

    def should_run_in_background(self, arguments) -> bool:
        """Check if function needs delay."""
        return isinstance(arguments, dict) and arguments.get("delay") is not None

    def get_delayed_function(self, function, arguments) -> dict:
        """Execute function with delay."""
        # create a composite function with delay in script function
        return {
            "type": "composite",
            "sequence": [
                {
                    "type": "script",
                    "sequence": [{"delay": arguments["delay"]}],
                },
                function,
            ],
        }


class OpenAIQueryResponse:
    """OpenAI query response value object."""

    def __init__(
        self, response: ChatCompletion, message: ChatCompletionMessage
    ) -> None:
        """Initialize OpenAI query response value object."""
        self.response = response
        self.message = message
