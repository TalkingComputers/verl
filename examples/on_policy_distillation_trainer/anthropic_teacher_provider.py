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

import asyncio
import json
import os
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypedDict

import anthropic

from verl.experimental.omniopd.teacher_metrics import (
    OmniOPDProviderUsageValue,
    OmniOPDTeacherMetrics,
    empty_teacher_metrics,
)
from verl.experimental.omniopd.teacher_provider import (
    OmniOPDTeacherContinuationBatch,
    OmniOPDTeacherContinuationRequest,
)

if TYPE_CHECKING:
    from anthropic.types import (
        CacheControlEphemeralParam,
        MessageParam,
        TextBlockParam,
        ToolParam,
        ToolResultBlockParam,
        ToolUseBlockParam,
    )
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

    PrefixBlock = TextBlockParam | ToolUseBlockParam | ToolResultBlockParam

    class TeacherParams(MessageCreateParamsNonStreaming, total=False):
        extra_headers: dict[str, str]
        extra_body: dict[str, float]


RETRYABLE_ANTHROPIC_ERRORS = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)
Rollout = tuple[str, int, int, OmniOPDTeacherMetrics]


class PrefixMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str | list[PrefixBlock]


def extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, Mapping) or block.get("type") != "text" or not isinstance(block.get("text"), str):
                raise ValueError("anthropic teacher provider supports text content blocks only")
            text_parts.append(block["text"])
        return "".join(text_parts)
    raise ValueError("anthropic teacher provider supports text message content only")


def mark_final_message_cache_breakpoint(messages: list[PrefixMessage]) -> list[MessageParam]:
    # Prompt caching covers the request prefix up to the cache_control block, so a
    # single breakpoint on the final message caches system + transcript + prefill.
    # All rollouts of a chunk share that exact prefix; generate_batch serializes one
    # primer call per chunk so the rest read the entry at the discounted rate.
    # Prefixes below the model's minimum cacheable length are silently uncached.
    marked: list[MessageParam] = []
    for message_index, message in enumerate(messages):
        content = message["content"]
        if message_index == len(messages) - 1:
            if isinstance(content, str):
                blocks: list[PrefixBlock] = [{"type": "text", "text": content}]
            else:
                blocks = content.copy()
                blocks[-1] = blocks[-1].copy()
            cache: CacheControlEphemeralParam = {"type": "ephemeral"}
            blocks[-1]["cache_control"] = cache
            content = blocks
        if message["role"] == "user":
            marked.append({"role": "user", "content": content})
        else:
            marked.append({"role": "assistant", "content": content})
    return marked


def openai_function(value: Mapping[str, object]) -> tuple[str, Mapping[str, object]]:
    function = value.get("function")
    if value.get("type", "function") != "function" or not isinstance(function, Mapping):
        raise ValueError("anthropic teacher provider requires OpenAI function tools")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool function requires a non-empty name")
    return name, function


def convert_tool_schema(schema: Mapping[str, object]) -> ToolParam:
    name, function = openai_function(schema)
    parameters = function.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(parameters, Mapping) or parameters.get("type", "object") != "object":
        raise ValueError("tool parameters must be an object schema")
    tool: ToolParam = {"name": name, "input_schema": {"type": "object", **parameters}}
    description = function.get("description")
    if description is not None:
        if not isinstance(description, str):
            raise ValueError("tool description must be text")
        tool["description"] = description
    return tool


def convert_tool_turn(
    text: str,
    calls: list[object],
    messages: Iterator[Mapping[str, object]],
    seen_ids: set[str],
    include_tool_results: bool = True,
) -> tuple[PrefixMessage, PrefixMessage]:
    uses: list[PrefixBlock] = [{"type": "text", "text": text}] if text else []
    pending: set[str] = set()
    anonymous: deque[str] = deque()
    for call in calls:
        if not isinstance(call, Mapping):
            raise ValueError("tool calls must be OpenAI function objects")
        name, function = openai_function(call)
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as error:
                raise ValueError("tool arguments must be a JSON object") from error
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a JSON object")
        call_id = call.get("id")
        if call_id is None:
            call_id = f"toolu_omniopd_{len(seen_ids)}"
            anonymous.append(call_id)
        elif not isinstance(call_id, str) or not call_id:
            raise ValueError("tool call id must be a non-empty string")
        else:
            pending.add(call_id)
        if call_id in seen_ids:
            raise ValueError("duplicate tool call id")
        seen_ids.add(call_id)
        uses.append({"type": "tool_use", "name": name, "id": call_id, "input": arguments})

    results: list[PrefixBlock] = []
    for use in uses:
        if use["type"] != "tool_use":
            continue
        if not include_tool_results:
            results.append(
                {"type": "tool_result", "tool_use_id": use["id"], "content": "[Tool result omitted by configuration]"}
            )
            continue
        result = next(messages, None)
        if result is None or result.get("role") != "tool":
            raise ValueError("missing tool result immediately after assistant tool calls")
        result_id = result.get("tool_call_id")
        if result_id is None and anonymous:
            result_id = anonymous.popleft()
        elif isinstance(result_id, str) and result_id in pending:
            pending.remove(result_id)
        else:
            raise ValueError("duplicate or mismatched tool result id")
        results.append(
            {"type": "tool_result", "tool_use_id": result_id, "content": extract_text_content(result.get("content"))}
        )
    return {"role": "assistant", "content": uses}, {"role": "user", "content": results}


def convert_prefix_messages(
    prefix_messages: Sequence[Mapping[str, object]], include_tool_results: bool = True
) -> tuple[str | None, list[PrefixMessage]]:
    system_texts: list[str] = []
    converted: list[PrefixMessage] = []
    seen_ids: set[str] = set()
    messages = iter(prefix_messages)
    for message in messages:
        role = message["role"]
        if role == "tool" and not include_tool_results:
            continue
        calls = message.get("tool_calls")
        if calls is not None and (not isinstance(calls, list) or role != "assistant"):
            raise ValueError("tool_calls must be a list on an assistant message")
        content = message.get("content", "")
        text = "" if calls and content is None else extract_text_content(content)
        if role == "system":
            if converted:
                raise ValueError("anthropic teacher provider requires system messages to lead the transcript")
            system_texts.append(text)
        elif calls:
            converted.extend(convert_tool_turn(text, calls, messages, seen_ids, include_tool_results))
        elif role == "user" or role == "assistant":
            if converted and converted[-1]["role"] == role:
                previous = converted[-1]["content"]
                if isinstance(previous, str):
                    converted[-1]["content"] = f"{previous}\n{text}"
                else:
                    previous.append({"type": "text", "text": text})
            else:
                converted.append({"role": "user" if role == "user" else "assistant", "content": text})
        elif role == "tool":
            raise ValueError("unexpected or duplicate tool result without a matching tool call")
        else:
            raise ValueError(f"anthropic teacher provider does not support role {role!r}")
    if not converted or converted[0]["role"] != "user":
        raise ValueError("anthropic teacher provider requires a leading user message")
    if converted[-1]["role"] == "assistant":
        prefill = converted[-1]["content"]
        if not isinstance(prefill, str) or not prefill:
            raise ValueError("anthropic teacher provider requires non-empty assistant prefill text")
        if prefill[-1].isspace():
            raise ValueError(
                "Anthropic rejects trailing whitespace in assistant prefill; choose a chunk boundary after "
                "a non-whitespace character or use a teacher that supports this prefix"
            )
    system_text = "\n\n".join(system_texts)
    return (system_text if system_text else None, converted)


class AnthropicTeacherContinuationProvider:
    requires_non_whitespace_prefill = True

    def __init__(self, model: str, max_concurrency: int) -> None:
        if not model:
            raise ValueError("anthropic teacher provider requires a model id")
        max_concurrency = int(max_concurrency)
        if max_concurrency <= 0:
            raise ValueError("anthropic teacher provider requires max_concurrency > 0")
        self.model = model
        self.max_concurrency = max_concurrency
        self.client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=0)
        self.semaphores: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}

    def get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop not in self.semaphores:
            self.semaphores[loop] = asyncio.Semaphore(self.max_concurrency)
        return self.semaphores[loop]

    async def generate_batch(self, request: OmniOPDTeacherContinuationRequest) -> OmniOPDTeacherContinuationBatch:
        if request.multi_modal_data is not None or request.mm_processor_kwargs is not None:
            raise ValueError("anthropic teacher provider does not support multimodal context")
        if request.ignore_eos or request.require_exact_length:
            raise ValueError(
                "anthropic teacher provider cannot enforce exact-length continuations; set "
                "teacher_rollout.ignore_eos=false and teacher_rollout.require_exact_length=false"
            )
        if request.temperature > 1.0:
            raise ValueError("anthropic teacher provider requires temperature in [0.0, 1.0]")
        if request.top_p < 1.0 and request.temperature != 1.0:
            # The Anthropic API rejects requests that set temperature and top_p
            # together; only one sampling control can be active per request.
            raise ValueError("anthropic teacher provider accepts temperature or top_p, not both")

        converted_prefixes: list[TeacherParams] = []
        for context in request.prefix_contexts:
            system_text, messages = convert_prefix_messages(context.messages, context.include_tool_results)
            params: TeacherParams = {
                "model": self.model,
                "max_tokens": request.max_tokens,
                "messages": mark_final_message_cache_breakpoint(messages),
            }
            if context.tool_schemas:
                params["tools"] = [convert_tool_schema(schema) for schema in context.tool_schemas]
            if request.top_p < 1.0 or request.temperature != 1.0:
                params["extra_headers"] = {"anthropic-version": "2023-06-01"}
                params["extra_body"] = (
                    {"top_p": request.top_p} if request.top_p < 1.0 else {"temperature": request.temperature}
                )
            if system_text is not None:
                params["system"] = system_text
            converted_prefixes.append(params)
        semaphore = self.get_semaphore()
        failed = request.batch_failed if request.batch_failed is not None else asyncio.Event()

        async def generate_rollout(params: TeacherParams, primer: asyncio.Task[Rollout] | None = None) -> Rollout:
            if primer is not None:
                await primer
            try:
                return await self.generate_one_rollout(semaphore, params, request, failed)
            except BaseException:
                failed.set()
                raise

        tasks: list[asyncio.Task[Rollout]] = []
        for params in converted_prefixes:
            primer = asyncio.create_task(generate_rollout(params))
            tasks.append(primer)
            tasks.extend(
                asyncio.create_task(generate_rollout(params, primer))
                for rollout_index in range(1, request.rollout_count)
            )
        try:
            gathered = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        texts: list[list[str]] = []
        generated_token_counts: list[list[int]] = []
        merged = empty_teacher_metrics()
        merged["generated_token_count_is_measured"] = True
        total_input_tokens = 0
        total_cache_read_tokens = 0
        total_cache_creation_tokens = 0
        for chunk_index in range(len(request.prefix_contexts)):
            chunk_texts: list[str] = []
            chunk_counts: list[int] = []
            for rollout_index in range(request.rollout_count):
                text, input_tokens, output_tokens, call_metrics = gathered[
                    chunk_index * request.rollout_count + rollout_index
                ]
                chunk_texts.append(text)
                chunk_counts.append(output_tokens)
                total_input_tokens += input_tokens
                total_cache_read_tokens += int(call_metrics["provider_usage"]["cache_read_input_tokens"] or 0)
                total_cache_creation_tokens += int(call_metrics["provider_usage"]["cache_creation_input_tokens"] or 0)
                merged["request_count"] += call_metrics["request_count"]
                merged["retry_count"] += call_metrics["retry_count"]
                merged["timeout_count"] += call_metrics["timeout_count"]
                merged["failure_count"] += call_metrics["failure_count"]
                merged["latency_seconds"].extend(call_metrics["latency_seconds"])
                merged["prefix_token_lengths"].append(input_tokens)
            texts.append(chunk_texts)
            generated_token_counts.append(chunk_counts)

        generated_token_count = sum(sum(chunk_counts) for chunk_counts in generated_token_counts)
        merged["generated_token_count"] = generated_token_count
        merged["projected_generated_token_count"] = (
            len(request.prefix_contexts) * request.rollout_count * request.max_tokens
        )
        merged["provider_usage"] = {
            "model": self.model,
            "input_tokens": total_input_tokens,
            "output_tokens": generated_token_count,
            "cache_read_input_tokens": total_cache_read_tokens,
            "cache_creation_input_tokens": total_cache_creation_tokens,
        }
        provider_usage: dict[str, OmniOPDProviderUsageValue] = dict(merged["provider_usage"])
        return {
            "texts": texts,
            "generated_token_count": generated_token_count,
            "generated_token_counts": generated_token_counts,
            "max_tokens_enforced": False,
            "usage": provider_usage,
            "metrics": merged,
        }

    async def generate_one_rollout(
        self,
        semaphore: asyncio.Semaphore,
        params: TeacherParams,
        request: OmniOPDTeacherContinuationRequest,
        failed: asyncio.Event,
    ) -> Rollout:
        call_metrics = empty_teacher_metrics()
        for attempt_index in range(request.max_attempts):
            if attempt_index > 0:
                call_metrics["retry_count"] += 1
                await asyncio.sleep(request.retry_delay * (2 ** (attempt_index - 1)))
            call_metrics["request_count"] += 1
            start_time = time.perf_counter()
            try:
                async with semaphore:
                    if failed.is_set():
                        raise asyncio.CancelledError
                    response = await asyncio.wait_for(
                        self.client.messages.create(**params),
                        timeout=request.request_timeout,
                    )
            except TimeoutError:
                call_metrics["latency_seconds"].append(time.perf_counter() - start_time)
                call_metrics["timeout_count"] += 1
                if attempt_index + 1 >= request.max_attempts:
                    call_metrics["failure_count"] += 1
                    raise
                continue
            except RETRYABLE_ANTHROPIC_ERRORS:
                call_metrics["latency_seconds"].append(time.perf_counter() - start_time)
                if attempt_index + 1 >= request.max_attempts:
                    call_metrics["failure_count"] += 1
                    raise
                continue
            call_metrics["latency_seconds"].append(time.perf_counter() - start_time)
            if response.stop_reason not in {"end_turn", "max_tokens", "stop_sequence"}:
                raise ValueError(f"unsupported Anthropic teacher stop reason: {response.stop_reason!r}")
            text_parts: list[str] = []
            for block in response.content:
                if block.type != "text":
                    raise ValueError("anthropic teacher provider requires a text-only continuation")
                text_parts.append(block.text)
            text = "".join(text_parts)
            if not text.strip() and response.stop_reason != "end_turn":
                raise ValueError(f"empty Anthropic continuation without natural end_turn: {response.stop_reason!r}")
            cache_read_tokens = int(response.usage.cache_read_input_tokens or 0)
            cache_creation_tokens = int(response.usage.cache_creation_input_tokens or 0)
            call_metrics["provider_usage"] = {
                "cache_read_input_tokens": cache_read_tokens,
                "cache_creation_input_tokens": cache_creation_tokens,
            }
            return (
                text,
                int(response.usage.input_tokens) + cache_read_tokens + cache_creation_tokens,
                int(response.usage.output_tokens),
                call_metrics,
            )

        raise RuntimeError("anthropic teacher provider attempts exhausted without result")
