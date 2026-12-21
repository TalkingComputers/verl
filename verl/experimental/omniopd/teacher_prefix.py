# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import BaseModel
from transformers import PreTrainedTokenizerBase, ProcessorMixin

from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolCall, ToolResponse
from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text
from verl.utils.tokenizer.chat_template import apply_chat_template
from verl.utils.tokenizer.tokenizer import hf_processor, hf_tokenizer, normalize_token_ids

if TYPE_CHECKING:
    from verl.workers.config import DistillationTeacherModelConfig
    from verl.workers.rollout.llm_server import LLMServerClient


class Message(BaseModel):
    role: str
    content: str | dict[str, object] | list[dict[str, object]] | ToolResponse
    name: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[OpenAIFunctionToolCall] | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True)
class OmniOPDTeacherRuntime:
    key: str
    model_config: DistillationTeacherModelConfig
    client: LLMServerClient
    processing_class: PreTrainedTokenizerBase | ProcessorMixin
    apply_chat_template_kwargs: Mapping[str, object]


class OmniOPDTeacherRuntimeCache:
    def __init__(self, apply_chat_template_kwargs: Mapping[str, object]) -> None:
        self.apply_chat_template_kwargs = MappingProxyType(dict(apply_chat_template_kwargs))
        self.runtimes: dict[str, OmniOPDTeacherRuntime] = {}

    def get_runtime(self, route) -> OmniOPDTeacherRuntime:
        if route.key in self.runtimes:
            return self.runtimes[route.key]
        if not route.model_config.model_path:
            raise ValueError("teacher model_path must be specified for OmniOPD teacher prefix rendering")

        processing_class = hf_processor(route.model_config.model_path) or hf_tokenizer(route.model_config.model_path)
        runtime = OmniOPDTeacherRuntime(
            key=route.key,
            model_config=route.model_config,
            client=route.client,
            processing_class=processing_class,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
        )
        self.runtimes[route.key] = runtime
        return runtime


@dataclass(frozen=True)
class OmniOPDTeacherPrefixContext:
    chunk: OmniOPDChunk
    raw_prompt: tuple[Message, ...]
    response_prefix_ids: tuple[int, ...]
    messages: tuple[Mapping[str, object], ...]
    partial_assistant_text: str
    tool_schemas: tuple[Mapping[str, object], ...] = ()
    chunk_role: str | None = None
    assistant_turn_index: int | None = None
    assistant_turn_span: Mapping[str, object] | None = None
    message_snapshot: tuple[Mapping[str, object], ...] | None = None
    assistant_message: Mapping[str, object] | None = None
    tool_result_messages: tuple[Mapping[str, object], ...] = ()
    tool_schema_policy: str = "none"
    include_tool_results: bool = True
    media_indices: tuple[tuple[str, int], ...] = ()


def visible_media_indices(
    history: Sequence[Mapping[str, object]], include_tool_results: bool
) -> tuple[tuple[str, int], ...]:
    offsets = {"image": 0, "video": 0, "audio": 0}
    indices: list[tuple[str, int]] = []
    for message in history:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            kind = block.get("type") if isinstance(block, Mapping) else None
            if not isinstance(kind, str) or kind not in offsets:
                continue
            if include_tool_results or message["role"] != "tool":
                indices.append((kind, offsets[kind]))
            offsets[kind] += 1
    return tuple(indices)


class OmniOPDTeacherPrefixCache:
    def __init__(self, max_entries: int) -> None:
        if max_entries <= 0:
            raise ValueError("prefix_cache_max_entries must be greater than 0")
        self.max_entries = max_entries
        self.entries: OrderedDict[str, tuple[int, ...]] = OrderedDict()

    def get(self, cache_key: str) -> list[int] | None:
        if cache_key not in self.entries:
            return None
        token_ids = self.entries.pop(cache_key)
        self.entries[cache_key] = token_ids
        return list(token_ids)

    def put(self, cache_key: str, prefix_ids: Sequence[int]) -> None:
        if not prefix_ids:
            raise ValueError("teacher prefix ids must not be empty")
        if cache_key in self.entries:
            self.entries.pop(cache_key)
        self.entries[cache_key] = tuple(int(token_id) for token_id in prefix_ids)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)


def build_teacher_prefix_contexts(
    raw_prompt: Sequence[Message],
    response_ids: Sequence[int],
    chunks: Sequence[OmniOPDChunk],
    student_tokenizer: PreTrainedTokenizerBase,
    agent_name: str | None,
    assistant_turn_spans: object = None,
    message_snapshots: object = None,
    assistant_messages: object = None,
    tool_result_messages: object = None,
    active_tool_schemas: object = None,
    all_tool_schemas: object = None,
    response_role_mask: object = None,
    tool_schema_policy: str = "none",
    max_prefix_messages: int | None = None,
    include_tool_results: bool = True,
) -> list[OmniOPDTeacherPrefixContext]:
    tool_schemas = select_tool_schemas(tool_schema_policy, active_tool_schemas, all_tool_schemas)
    if assistant_turn_spans and message_snapshots:
        return build_message_span_prefix_contexts(
            raw_prompt=raw_prompt,
            response_ids=response_ids,
            chunks=chunks,
            student_tokenizer=student_tokenizer,
            agent_name=agent_name,
            assistant_turn_spans=assistant_turn_spans,
            message_snapshots=message_snapshots,
            assistant_messages=assistant_messages,
            tool_result_messages=tool_result_messages,
            tool_schemas=tool_schemas,
            response_role_mask=response_role_mask,
            tool_schema_policy=tool_schema_policy,
            max_prefix_messages=max_prefix_messages,
            include_tool_results=include_tool_results,
        )
    return build_single_turn_prefix_contexts(
        raw_prompt=raw_prompt,
        response_ids=response_ids,
        chunks=chunks,
        student_tokenizer=student_tokenizer,
        agent_name=agent_name,
        tool_schemas=tool_schemas,
        tool_schema_policy=tool_schema_policy,
        include_tool_results=include_tool_results,
    )


def build_single_turn_prefix_contexts(
    raw_prompt: Sequence[Message],
    response_ids: Sequence[int],
    chunks: Sequence[OmniOPDChunk],
    student_tokenizer: PreTrainedTokenizerBase,
    agent_name: str | None,
    tool_schemas: tuple[Mapping[str, object], ...] = (),
    tool_schema_policy: str = "none",
    include_tool_results: bool = True,
) -> list[OmniOPDTeacherPrefixContext]:
    if not chunks:
        raise ValueError("omniopd chunks must not be empty")
    if agent_name == "tool_agent":
        raise ValueError("omniopd single-turn prefix building requires message-span context for tool_agent rows")

    raw_prompt_tuple = tuple(
        message if isinstance(message, Message) else Message.model_validate(message) for message in raw_prompt
    )
    history = messages_to_chat_template_dicts(raw_prompt_tuple)
    indices = visible_media_indices(history, include_tool_results)
    if not include_tool_results:
        raw_prompt_tuple = tuple(message for message in raw_prompt_tuple if message.role != "tool")
        history = [message for message in history if message["role"] != "tool"]
    contexts: list[OmniOPDTeacherPrefixContext] = []
    for chunk in chunks:
        start_token = chunk["start_token"]
        if start_token < 0 or start_token > len(response_ids):
            raise ValueError("chunk start_token must be in [0, len(response_ids)]")
        response_prefix_ids = tuple(int(token_id) for token_id in response_ids[:start_token])
        partial_assistant_text = student_tokenizer.decode(list(response_prefix_ids), skip_special_tokens=True)
        messages: list[Mapping[str, object]] = list(history)
        if partial_assistant_text:
            messages.append({"role": "assistant", "content": partial_assistant_text})
        contexts.append(
            OmniOPDTeacherPrefixContext(
                chunk=chunk,
                raw_prompt=raw_prompt_tuple,
                response_prefix_ids=response_prefix_ids,
                messages=tuple(messages),
                partial_assistant_text=partial_assistant_text,
                tool_schemas=tool_schemas,
                tool_schema_policy=tool_schema_policy,
                include_tool_results=include_tool_results,
                media_indices=indices,
            )
        )
    return contexts


def build_message_span_prefix_contexts(
    raw_prompt: Sequence[Message],
    response_ids: Sequence[int],
    chunks: Sequence[OmniOPDChunk],
    student_tokenizer: PreTrainedTokenizerBase,
    agent_name: str | None,
    assistant_turn_spans: object,
    message_snapshots: object,
    assistant_messages: object,
    tool_result_messages: object,
    tool_schemas: tuple[Mapping[str, object], ...],
    response_role_mask: object,
    tool_schema_policy: str,
    max_prefix_messages: int | None,
    include_tool_results: bool = True,
) -> list[OmniOPDTeacherPrefixContext]:
    if not chunks:
        raise ValueError("omniopd chunks must not be empty")
    if not assistant_turn_spans or not message_snapshots:
        raise ValueError("omniopd message_spans requires assistant turn spans and message snapshots")
    if assistant_messages is None:
        raise ValueError("omniopd message_spans requires captured assistant messages")
    if tool_result_messages is None:
        raise ValueError("omniopd message_spans requires captured tool result messages")
    if response_role_mask is None:
        raise ValueError("omniopd message_spans requires a captured response_role_mask")
    spans = list(assistant_turn_spans)
    snapshots = list(message_snapshots)
    assistant_message_list = list(assistant_messages)
    tool_result_message_list = list(tool_result_messages) if include_tool_results else []
    role_mask = list(response_role_mask)
    if len(spans) != len(snapshots):
        raise ValueError("omniopd assistant_turn_spans and message_snapshots must have the same length")
    raw_prompt_tuple = tuple(
        message if isinstance(message, Message) else Message.model_validate(message) for message in raw_prompt
    )
    if not include_tool_results:
        raw_prompt_tuple = tuple(message for message in raw_prompt_tuple if message.role != "tool")
    contexts: list[OmniOPDTeacherPrefixContext] = []
    for chunk in chunks:
        start_token = chunk["start_token"]
        turn_index = find_assistant_turn_index(spans, start_token)
        if turn_index is None:
            raise ValueError("omniopd chunk start_token cannot be mapped to an assistant turn")
        span = dict(spans[turn_index])
        turn_start = int(span["start_token"])
        turn_end = int(span["end_token"])
        if start_token < turn_start or start_token >= turn_end:
            raise ValueError("omniopd chunk start_token is outside assistant turn span")
        response_prefix_ids = tuple(int(token_id) for token_id in response_ids[:start_token])
        turn_prefix_ids = tuple(int(token_id) for token_id in response_ids[turn_start:start_token])
        partial_assistant_text = student_tokenizer.decode(list(turn_prefix_ids), skip_special_tokens=True)
        snapshot_messages = tuple(to_chat_template_dict(message) for message in snapshots[turn_index])
        indices = visible_media_indices(snapshot_messages, include_tool_results)
        if not include_tool_results:
            snapshot_messages = tuple(message for message in snapshot_messages if message["role"] != "tool")
        messages: list[Mapping[str, object]] = list(snapshot_messages)
        if partial_assistant_text:
            messages.append({"role": "assistant", "content": partial_assistant_text})
        if max_prefix_messages is not None:
            messages = truncate_prefix_messages(messages, max_prefix_messages)
        if not 0 <= start_token < len(role_mask):
            raise ValueError("omniopd response_role_mask does not cover chunk start_token")
        chunk_role = role_mask[start_token]
        assistant_message = assistant_message_list[turn_index] if turn_index < len(assistant_message_list) else None
        # tool_result_message_list[i] is captured after assistant turn i completes,
        # so only groups from strictly prior turns exist at this chunk's start_token.
        tool_messages = tuple(
            dict(message)
            for tool_group in tool_result_message_list[:turn_index]
            for message in (
                tool_group if isinstance(tool_group, Sequence) and not isinstance(tool_group, Mapping) else []
            )
        )
        contexts.append(
            OmniOPDTeacherPrefixContext(
                chunk=chunk,
                raw_prompt=raw_prompt_tuple,
                response_prefix_ids=response_prefix_ids,
                messages=tuple(messages),
                partial_assistant_text=partial_assistant_text,
                tool_schemas=tool_schemas,
                tool_schema_policy=tool_schema_policy,
                include_tool_results=include_tool_results,
                media_indices=indices,
                chunk_role=chunk_role,
                assistant_turn_index=turn_index,
                assistant_turn_span=span,
                message_snapshot=snapshot_messages,
                assistant_message=assistant_message,
                tool_result_messages=tool_messages,
            )
        )
    return contexts


def truncate_prefix_messages(
    messages: list[Mapping[str, object]], max_prefix_messages: int
) -> list[Mapping[str, object]]:
    if max_prefix_messages <= 0:
        raise ValueError("omniopd max_prefix_messages must be greater than 0")
    if len(messages) <= max_prefix_messages:
        return messages
    system_head: list[Mapping[str, object]] = []
    for message in messages:
        if message["role"] != "system":
            break
        system_head.append(message)
    tail_budget = max_prefix_messages - len(system_head)
    if tail_budget <= 0:
        raise ValueError("omniopd max_prefix_messages must exceed the leading system message count")
    tail = messages[len(system_head) :][-tail_budget:]
    while tail and tail[0]["role"] == "tool":
        tail = tail[1:]
    if not tail:
        raise ValueError("omniopd prefix truncation removed all transcript messages")
    return [*system_head, *tail]


def select_tool_schemas(
    tool_schema_policy: str,
    active_tool_schemas: object,
    all_tool_schemas: object,
) -> tuple[Mapping[str, object], ...]:
    if tool_schema_policy == "none":
        return ()
    if tool_schema_policy not in ("active", "all"):
        raise ValueError("omniopd tool_schema_policy must be none, active, or all")
    schemas = active_tool_schemas if tool_schema_policy == "active" else all_tool_schemas
    if schemas is None:
        raise ValueError(
            f"omniopd tool_schema_policy={tool_schema_policy} requires captured {tool_schema_policy}_tool_schemas"
        )
    if not isinstance(schemas, Sequence) or isinstance(schemas, str | bytes):
        raise TypeError(f"omniopd {tool_schema_policy}_tool_schemas must be a sequence of mappings")
    selected: list[Mapping[str, object]] = []
    for schema in schemas:
        if not isinstance(schema, Mapping) or not all(isinstance(key, str) for key in schema):
            raise TypeError(f"omniopd {tool_schema_policy}_tool_schemas must contain mappings with string keys")
        selected.append(dict(schema))
    return tuple(selected)


def to_chat_template_dict(message: Message | Mapping[str, object]) -> dict[str, object]:
    """Render a transcript message as a plain chat-template dict.

    verl builds assistant/tool messages as raw dicts (tool-call ``id`` omitted
    when the parser has none) and feeds them straight to ``apply_chat_template``;
    it never round-trips its own built messages through the strict ``Message``
    schema. OmniOPD replays captured transcripts the same way: ``Message`` inputs
    are dumped with ``exclude_none`` semantics, and raw captured mappings pass
    through with only ``None`` values dropped, preserving any template-relevant
    fields the ``Message`` schema does not model.
    """
    if isinstance(message, Message):
        message = message.model_dump(exclude_none=True)
    if not isinstance(message, Mapping):
        raise TypeError(f"omniopd transcript message must be a Message or mapping, got {type(message)!r}")
    result = {key: value for key, value in message.items() if value is not None}
    content = result.get("content")
    if isinstance(content, list):
        result["content"] = [
            {"type": block["type"]}
            if isinstance(block, Mapping) and block.get("type") in ("image", "video", "audio")
            else block
            for block in content
        ]
    return result


def find_assistant_turn_index(spans: Sequence[Mapping[str, object]], start_token: int) -> int | None:
    for turn_index, span in enumerate(spans):
        span_start = int(span["start_token"])
        span_end = int(span["end_token"])
        if span_start <= start_token < span_end:
            return turn_index
    return None


def build_teacher_prefix_cache_key(
    teacher_runtime: OmniOPDTeacherRuntime,
    prefix_context: OmniOPDTeacherPrefixContext,
    max_new_tokens: int,
) -> str:
    raw_prompt = messages_to_chat_template_dicts(prefix_context.raw_prompt)
    messages = messages_to_chat_template_dicts(prefix_context.messages)
    cache_key = {
        "teacher_key": teacher_runtime.key,
        "teacher_model_path": teacher_runtime.model_config.model_path,
        "apply_chat_template_kwargs": convert_to_json_value(teacher_runtime.apply_chat_template_kwargs),
        "raw_prompt": [convert_to_json_value(message) for message in raw_prompt],
        "response_prefix_ids": list(prefix_context.response_prefix_ids),
        "messages": [convert_to_json_value(message) for message in messages],
        "partial_assistant_text": prefix_context.partial_assistant_text,
        "tool_schema_policy": prefix_context.tool_schema_policy,
        "tool_schemas": [convert_to_json_value(schema) for schema in prefix_context.tool_schemas],
        "chunk_role": prefix_context.chunk_role,
        "assistant_turn_index": prefix_context.assistant_turn_index,
        "chunk_start_token": prefix_context.chunk["start_token"],
        "max_new_tokens": max_new_tokens,
    }
    return json.dumps(cache_key, sort_keys=True, separators=(",", ":"))


def render_teacher_history(
    teacher_runtime: OmniOPDTeacherRuntime, context: OmniOPDTeacherPrefixContext, *, tokenize: bool
) -> list[int] | str:
    history = context.messages[:-1] if context.partial_assistant_text else context.messages
    tools = [dict(schema) for schema in context.tool_schemas]
    return apply_chat_template(
        teacher_runtime.processing_class,
        messages_to_chat_template_dicts(history),
        tokenize=tokenize,
        add_generation_prompt=True,
        tools=tools if tools or context.tool_schema_policy != "none" else None,
        **teacher_runtime.apply_chat_template_kwargs,
    )


def render_teacher_text(teacher_runtime: OmniOPDTeacherRuntime, context: OmniOPDTeacherPrefixContext) -> str:
    history = render_teacher_history(teacher_runtime, context, tokenize=False)
    if not isinstance(history, str):
        raise TypeError("teacher chat template must return text when tokenize=False")
    return history + context.partial_assistant_text


def render_teacher_prefix_ids(
    teacher_runtime: OmniOPDTeacherRuntime,
    prefix_cache: OmniOPDTeacherPrefixCache,
    prefix_contexts: Sequence[OmniOPDTeacherPrefixContext],
    max_new_tokens: int,
) -> list[list[int]]:
    if not prefix_contexts:
        raise ValueError("teacher prefix contexts must not be empty")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be greater than 0")

    prefix_ids_by_chunk: list[list[int]] = []
    for prefix_context in prefix_contexts:
        cache_key = build_teacher_prefix_cache_key(teacher_runtime, prefix_context, max_new_tokens)
        cached_ids = prefix_cache.get(cache_key)
        if cached_ids is not None:
            validate_prefix_ids(teacher_runtime, cached_ids, prefix_context, max_new_tokens)
            prefix_ids_by_chunk.append(cached_ids)
            continue

        processing_class = teacher_runtime.processing_class
        if prefix_context.partial_assistant_text or isinstance(processing_class, ProcessorMixin):
            tokenizer: PreTrainedTokenizerBase = getattr(processing_class, "tokenizer", processing_class)
            tokenized_output = tokenizer.encode(
                render_teacher_text(teacher_runtime, prefix_context), add_special_tokens=False
            )
        else:
            tokenized_output = render_teacher_history(teacher_runtime, prefix_context, tokenize=True)
        prefix_ids = normalize_token_ids(tokenized_output)
        validate_prefix_ids(teacher_runtime, prefix_ids, prefix_context, max_new_tokens)
        prefix_cache.put(cache_key, prefix_ids)
        prefix_ids_by_chunk.append(prefix_ids)

    return prefix_ids_by_chunk


def messages_to_chat_template_dicts(messages: Sequence[Message | Mapping[str, object]]) -> list[dict[str, object]]:
    return [to_chat_template_dict(message) for message in messages]


def convert_to_json_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        converted: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("teacher prefix cache key contains non-json value")
            converted[key] = convert_to_json_value(item)
        return converted
    if isinstance(value, list | tuple):
        return [convert_to_json_value(item) for item in value]
    raise TypeError("teacher prefix cache key contains non-json value")


def validate_prefix_ids(
    teacher_runtime: OmniOPDTeacherRuntime,
    prefix_ids: Sequence[int],
    prefix_context: OmniOPDTeacherPrefixContext,
    max_new_tokens: int,
) -> None:
    if not prefix_ids:
        raise ValueError("teacher prefix ids must not be empty")
    if prefix_context.partial_assistant_text:
        decoded_prefix = decode_prefix_ids(teacher_runtime.processing_class, prefix_ids)
        normalized_prefix = prepare_omniopd_scoring_text(decoded_prefix)
        normalized_partial = prepare_omniopd_scoring_text(prefix_context.partial_assistant_text)
        if not normalized_prefix.endswith(normalized_partial):
            raise ValueError("teacher prefix does not preserve partial assistant suffix")
    max_model_len = getattr(teacher_runtime.model_config.inference, "max_model_len", None)
    if max_model_len is not None and len(prefix_ids) + max_new_tokens > max_model_len:
        raise ValueError("teacher prefix plus rollout length exceeds teacher max_model_len")


def decode_prefix_ids(
    processing_class: PreTrainedTokenizerBase | ProcessorMixin,
    prefix_ids: Sequence[int],
) -> str:
    if hasattr(processing_class, "decode"):
        return processing_class.decode(list(prefix_ids), skip_special_tokens=False)
    tokenizer = processing_class.tokenizer
    return tokenizer.decode(list(prefix_ids), skip_special_tokens=False)
