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
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.utils.misc.import_utils import load_extern_object

if TYPE_CHECKING:
    from verl.experimental.omniopd.teacher_prefix import Message


class OmniOPDScoringInput(TypedDict):
    data_source: str
    raw_prompt: Sequence[Message]
    tokenizer: PreTrainedTokenizerBase
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_text: str
    chunk: OmniOPDChunk
    teacher_texts: list[str]
    teacher_rollout_count: int
    extra_info: Mapping[str, object]
    agent_name: str | None
    teacher_routing_key: str | None
    prefix_messages: NotRequired[Sequence[Mapping[str, object]]]
    tool_schemas: NotRequired[Sequence[Mapping[str, object]]]
    chunk_role: NotRequired[str | None]
    assistant_turn_index: NotRequired[int | None]
    assistant_turn_span: NotRequired[Mapping[str, object] | None]
    message_snapshot: NotRequired[Sequence[Mapping[str, object]] | None]
    assistant_message: NotRequired[Mapping[str, object] | None]
    tool_result_messages: NotRequired[Sequence[Mapping[str, object]]]


class OmniOPDVerifierResult(TypedDict):
    phi_values: list[float]
    reason: str


class OmniOPDVerifierMetrics(TypedDict):
    request_count: int
    retry_count: int
    timeout_count: int
    failure_count: int
    latency_seconds: list[float]


OmniOPDVerifier = Callable[[OmniOPDScoringInput, Mapping[str, object]], Awaitable[OmniOPDVerifierResult]]


def load_omniopd_verifier(path: str, name: str) -> OmniOPDVerifier:
    loaded_verifier = load_extern_object(module_path=path, object_name=name)
    if not callable(loaded_verifier):
        raise TypeError(f"omniopd verifier {name!r} is not callable")

    return cast(OmniOPDVerifier, loaded_verifier)


async def call_omniopd_verifier(
    verifier: OmniOPDVerifier,
    scoring_input: OmniOPDScoringInput,
    verifier_kwargs: Mapping[str, object],
    timeout: float,
    max_attempts: int,
    retry_delay: float,
) -> tuple[OmniOPDVerifierResult, OmniOPDVerifierMetrics]:
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("verifier_timeout must be greater than 0")
    if max_attempts <= 0:
        raise ValueError("verifier_max_attempts must be greater than 0")
    if not math.isfinite(retry_delay) or retry_delay < 0.0:
        raise ValueError("verifier_retry_delay must be non-negative")

    metrics = empty_verifier_metrics()
    retryable_errors = (asyncio.TimeoutError, TimeoutError, ConnectionError)

    for attempt_index in range(max_attempts):
        if attempt_index > 0:
            metrics["retry_count"] += 1

        metrics["request_count"] += 1
        start_time = time.perf_counter()
        try:
            result = await asyncio.wait_for(verifier(scoring_input, verifier_kwargs), timeout=timeout)
        except retryable_errors as error:
            metrics["latency_seconds"].append(time.perf_counter() - start_time)
            if isinstance(error, asyncio.TimeoutError | TimeoutError):
                metrics["timeout_count"] += 1
            if attempt_index + 1 >= max_attempts:
                metrics["failure_count"] += 1
                raise
            await asyncio.sleep(retry_delay * (2**attempt_index))
        except Exception:
            metrics["latency_seconds"].append(time.perf_counter() - start_time)
            metrics["failure_count"] += 1
            raise
        else:
            metrics["latency_seconds"].append(time.perf_counter() - start_time)
            return result, metrics

    raise RuntimeError("omniopd verifier attempts exhausted without result")


async def verify_omniopd_chunks(
    verifier: OmniOPDVerifier,
    verifier_kwargs: Mapping[str, object],
    verifier_timeout: float,
    verifier_max_attempts: int,
    verifier_retry_delay: float,
    data_source: str,
    raw_prompt: Sequence[Message],
    extra_info: Mapping[str, object],
    agent_name: str | None,
    teacher_routing_key: str | None,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    response_ids: list[int],
    response_mask: list[int],
    response_text: str,
    chunks: list[OmniOPDChunk],
    teacher_texts_by_chunk: list[list[str]],
    teacher_rollout_count: int,
    prefix_contexts: Sequence[object] | None = None,
) -> tuple[list[OmniOPDVerifierResult], OmniOPDVerifierMetrics]:
    if len(chunks) != len(teacher_texts_by_chunk):
        raise ValueError("chunks and teacher_texts_by_chunk must have the same length")
    if teacher_rollout_count <= 0:
        raise ValueError("teacher_rollout_count must be greater than 0")
    if any(len(teacher_texts) != teacher_rollout_count for teacher_texts in teacher_texts_by_chunk):
        raise ValueError("teacher_texts length must equal teacher_rollout_count")
    if prefix_contexts is not None and len(prefix_contexts) != len(chunks):
        raise ValueError("prefix_contexts length must equal chunk count")

    verifier_coroutines = []
    for chunk_index, (chunk, teacher_texts) in enumerate(zip(chunks, teacher_texts_by_chunk, strict=True)):
        scoring_input: OmniOPDScoringInput = {
            "data_source": data_source,
            "raw_prompt": raw_prompt,
            "tokenizer": tokenizer,
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "response_text": response_text,
            "chunk": chunk,
            "teacher_texts": teacher_texts,
            "teacher_rollout_count": teacher_rollout_count,
            "extra_info": extra_info,
            "agent_name": agent_name,
            "teacher_routing_key": teacher_routing_key,
        }
        if prefix_contexts is not None:
            prefix_context = prefix_contexts[chunk_index]
            scoring_input["prefix_messages"] = prefix_context.messages
            scoring_input["tool_schemas"] = prefix_context.tool_schemas
            scoring_input["chunk_role"] = prefix_context.chunk_role
            scoring_input["assistant_turn_index"] = prefix_context.assistant_turn_index
            scoring_input["assistant_turn_span"] = prefix_context.assistant_turn_span
            scoring_input["message_snapshot"] = prefix_context.message_snapshot
            scoring_input["assistant_message"] = prefix_context.assistant_message
            scoring_input["tool_result_messages"] = prefix_context.tool_result_messages
        verifier_coroutines.append(
            call_omniopd_verifier(
                verifier=verifier,
                scoring_input=scoring_input,
                verifier_kwargs=verifier_kwargs,
                timeout=verifier_timeout,
                max_attempts=verifier_max_attempts,
                retry_delay=verifier_retry_delay,
            )
        )
    gathered_results = await asyncio.gather(*verifier_coroutines)
    if len(gathered_results) != len(chunks):
        raise ValueError("verifier result count must equal chunk count")

    verifier_results: list[OmniOPDVerifierResult] = []
    aggregate_metrics = empty_verifier_metrics()
    for verifier_result, metrics in gathered_results:
        validate_verifier_result(verifier_result, teacher_rollout_count)
        verifier_results.append(verifier_result)
        aggregate_metrics["request_count"] += metrics["request_count"]
        aggregate_metrics["retry_count"] += metrics["retry_count"]
        aggregate_metrics["timeout_count"] += metrics["timeout_count"]
        aggregate_metrics["failure_count"] += metrics["failure_count"]
        aggregate_metrics["latency_seconds"].extend(metrics["latency_seconds"])

    return verifier_results, aggregate_metrics


def validate_verifier_result(verifier_result: OmniOPDVerifierResult, teacher_rollout_count: int) -> None:
    phi_values = verifier_result["phi_values"]
    if len(phi_values) != teacher_rollout_count:
        raise ValueError("verifier phi_values length must equal teacher_rollout_count")
    if any(not math.isfinite(phi_value) or phi_value < 0.0 or phi_value > 1.0 for phi_value in phi_values):
        raise ValueError("verifier phi_values must be in [0.0, 1.0]")


def empty_verifier_metrics() -> OmniOPDVerifierMetrics:
    return {
        "request_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
        "failure_count": 0,
        "latency_seconds": [],
    }
