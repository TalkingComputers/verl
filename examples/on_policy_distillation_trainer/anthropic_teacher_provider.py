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
import os
import time
from collections.abc import Mapping, Sequence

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

RETRYABLE_ANTHROPIC_ERRORS = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


def extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict) or block["type"] != "text":
                raise ValueError("anthropic teacher provider supports text content blocks only")
            text_parts.append(str(block["text"]))
        return "".join(text_parts)
    raise ValueError("anthropic teacher provider supports text message content only")


def mark_final_message_cache_breakpoint(messages: list[dict[str, str]]) -> list[dict[str, object]]:
    # Prompt caching covers the request prefix up to the cache_control block, so a
    # single breakpoint on the final message caches system + transcript + prefill.
    # All rollouts of a chunk share that exact prefix; generate_batch serializes one
    # primer call per chunk so the rest read the entry at the discounted rate.
    # Prefixes below the model's minimum cacheable length are silently uncached.
    marked: list[dict[str, object]] = []
    for message_index, message in enumerate(messages):
        if message_index == len(messages) - 1:
            marked.append(
                {
                    "role": message["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": message["content"],
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            )
        else:
            marked.append(dict(message))
    return marked


def convert_prefix_messages(prefix_messages: Sequence[Mapping[str, object]]) -> tuple[str | None, list[dict[str, str]]]:
    system_texts: list[str] = []
    converted: list[dict[str, str]] = []
    for message in prefix_messages:
        role = message["role"]
        text = extract_text_content(message["content"] if "content" in message else "")
        if role == "system":
            if converted:
                raise ValueError("anthropic teacher provider requires system messages to lead the transcript")
            system_texts.append(text)
        elif role in {"user", "assistant", "tool"}:
            anthropic_role = "user" if role == "tool" else role
            if converted and converted[-1]["role"] == anthropic_role:
                converted[-1]["content"] = f"{converted[-1]['content']}\n{text}".strip()
            else:
                converted.append({"role": anthropic_role, "content": text})
        else:
            raise ValueError(f"anthropic teacher provider does not support role {role!r}")
    if not converted or converted[0]["role"] != "user":
        raise ValueError("anthropic teacher provider requires a leading user message")
    if converted[-1]["role"] == "assistant":
        stripped_prefill = converted[-1]["content"].rstrip()
        if not stripped_prefill:
            raise ValueError("anthropic teacher provider requires non-empty assistant prefill text")
        converted[-1]["content"] = stripped_prefill
    system_text = "\n\n".join(system_texts)
    return (system_text if system_text else None, converted)


class AnthropicTeacherContinuationProvider:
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

        converted_prefixes = [
            convert_prefix_messages(prefix_context.messages) for prefix_context in request.prefix_contexts
        ]
        semaphore = self.get_semaphore()
        tasks = [
            asyncio.create_task(self.generate_chunk_rollouts(semaphore, system_text, messages, request))
            for system_text, messages in converted_prefixes
        ]
        try:
            gathered_chunks = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        gathered = [rollout for chunk_rollouts in gathered_chunks for rollout in chunk_rollouts]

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
                total_cache_read_tokens += int(call_metrics["provider_usage"]["cache_read_input_tokens"])
                total_cache_creation_tokens += int(call_metrics["provider_usage"]["cache_creation_input_tokens"])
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

    async def generate_chunk_rollouts(
        self,
        semaphore: asyncio.Semaphore,
        system_text: str | None,
        messages: list[dict[str, str]],
        request: OmniOPDTeacherContinuationRequest,
    ) -> list[tuple[str, int, int, OmniOPDTeacherMetrics]]:
        rollouts: list[tuple[str, int, int, OmniOPDTeacherMetrics]] = [
            await self.generate_one_rollout(semaphore, system_text, messages, request)
        ]
        if request.rollout_count > 1:
            remaining = await asyncio.gather(
                *(
                    self.generate_one_rollout(semaphore, system_text, messages, request)
                    for rollout_index in range(request.rollout_count - 1)
                )
            )
            rollouts.extend(remaining)
        return rollouts

    async def generate_one_rollout(
        self,
        semaphore: asyncio.Semaphore,
        system_text: str | None,
        messages: list[dict[str, str]],
        request: OmniOPDTeacherContinuationRequest,
    ) -> tuple[str, int, int, OmniOPDTeacherMetrics]:
        call_metrics = empty_teacher_metrics()
        create_kwargs: dict[str, object] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "messages": mark_final_message_cache_breakpoint(messages),
        }
        if request.top_p < 1.0:
            create_kwargs["top_p"] = request.top_p
        else:
            create_kwargs["temperature"] = request.temperature
        if system_text is not None:
            create_kwargs["system"] = system_text

        for attempt_index in range(request.max_attempts):
            if attempt_index > 0:
                call_metrics["retry_count"] += 1
                await asyncio.sleep(request.retry_delay * (2 ** (attempt_index - 1)))
            call_metrics["request_count"] += 1
            start_time = time.perf_counter()
            try:
                async with semaphore:
                    response = await asyncio.wait_for(
                        self.client.messages.create(**create_kwargs),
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
            text = "".join(block.text for block in response.content if block.type == "text")
            if text.strip():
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
            if attempt_index + 1 >= request.max_attempts:
                call_metrics["failure_count"] += 1
                raise ValueError("anthropic teacher provider returned an empty continuation")

        raise RuntimeError("anthropic teacher provider attempts exhausted without result")
