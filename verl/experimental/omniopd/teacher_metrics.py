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

import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NotRequired, TypedDict

from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text

if TYPE_CHECKING:
    from verl.experimental.omniopd.teacher_provider import (
        OmniOPDTeacherContinuationBatch,
        OmniOPDTeacherContinuationRequest,
    )


OmniOPDProviderUsageValue = str | int | float | bool | None


class OmniOPDTeacherMetrics(TypedDict):
    request_count: int
    retry_count: int
    timeout_count: int
    failure_count: int
    empty_continuation_count: int
    generated_token_count: int
    projected_generated_token_count: int
    generated_token_count_is_measured: bool
    max_tokens_enforced: bool
    latency_seconds: list[float]
    prefix_token_lengths: list[int]
    provider_usage: dict[str, OmniOPDProviderUsageValue]
    rollout_window: NotRequired[tuple[float, float]]


class OmniOPDProviderUsage(TypedDict, total=False):
    usage: NotRequired[dict[str, OmniOPDProviderUsageValue]]


def empty_teacher_metrics() -> OmniOPDTeacherMetrics:
    return {
        "request_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
        "failure_count": 0,
        "empty_continuation_count": 0,
        "generated_token_count": 0,
        "projected_generated_token_count": 0,
        "generated_token_count_is_measured": False,
        "max_tokens_enforced": False,
        "latency_seconds": [],
        "prefix_token_lengths": [],
        "provider_usage": {},
    }


def merge_teacher_metrics(metrics_items: Sequence[OmniOPDTeacherMetrics]) -> OmniOPDTeacherMetrics:
    merged = empty_teacher_metrics()
    active = [
        item
        for item in metrics_items
        if item["request_count"] or item["projected_generated_token_count"] or item["generated_token_count"]
    ]
    if not active:
        return merged

    windows = [item["rollout_window"] for item in active if "rollout_window" in item]
    if len(windows) == len(active):
        merged["rollout_window"] = (min(start for start, end in windows), max(end for start, end in windows))
    merged["generated_token_count_is_measured"] = True
    merged["max_tokens_enforced"] = True
    for metrics in active:
        merged["request_count"] += metrics["request_count"]
        merged["retry_count"] += metrics["retry_count"]
        merged["timeout_count"] += metrics["timeout_count"]
        merged["failure_count"] += metrics["failure_count"]
        merged["empty_continuation_count"] += metrics["empty_continuation_count"]
        merged["generated_token_count"] += metrics["generated_token_count"]
        merged["projected_generated_token_count"] += metrics["projected_generated_token_count"]
        merged["generated_token_count_is_measured"] = (
            merged["generated_token_count_is_measured"] and metrics["generated_token_count_is_measured"]
        )
        merged["max_tokens_enforced"] = merged["max_tokens_enforced"] and metrics["max_tokens_enforced"]
        merged["latency_seconds"].extend(metrics["latency_seconds"])
        merged["prefix_token_lengths"].extend(metrics["prefix_token_lengths"])
        for key, value in metrics["provider_usage"].items():
            previous = merged["provider_usage"].get(key)
            if key.endswith("_tokens") and type(previous) is int and type(value) is int:
                value += previous
            merged["provider_usage"][key] = value

    return merged


def copy_provider_usage(
    usage: Mapping[str, object] | None,
) -> dict[str, OmniOPDProviderUsageValue]:
    if usage is None:
        return {}

    provider_usage: dict[str, OmniOPDProviderUsageValue] = {}
    for key, value in usage.items():
        if not isinstance(key, str):
            raise TypeError("teacher provider usage keys must be strings")
        if value is not None and not isinstance(value, str | int | float | bool):
            raise TypeError("teacher provider usage values must be scalar")
        provider_usage[key] = value
    return provider_usage


def validate_teacher_continuation_batch(
    request: "OmniOPDTeacherContinuationRequest",
    batch: "OmniOPDTeacherContinuationBatch",
) -> tuple[list[list[str]], OmniOPDTeacherMetrics]:
    texts = batch["texts"]
    if len(texts) != len(request.prefix_contexts):
        raise ValueError("teacher continuation provider returned wrong chunk count")

    # Empty continuations are legitimate teacher verdicts under natural EOS
    # (the teacher ends the turn immediately when the prefix already completes
    # it) and flow to the verifier like any other rollout. They are impossible
    # when the request enforces exact generation lengths, so treat them as a
    # provider bug in that mode.
    allow_empty_text = not (request.ignore_eos or request.require_exact_length)
    empty_continuation_count = 0
    normalized_texts: list[list[str]] = []
    for chunk_texts in texts:
        if len(chunk_texts) != request.rollout_count:
            raise ValueError("teacher continuation provider returned wrong rollout count")
        normalized_chunk_texts: list[str] = []
        for text in chunk_texts:
            normalized_text = prepare_omniopd_scoring_text(text)
            if not normalized_text:
                if not allow_empty_text:
                    raise ValueError("teacher continuation provider returned empty text")
                empty_continuation_count += 1
            normalized_chunk_texts.append(normalized_text)
        normalized_texts.append(normalized_chunk_texts)

    if not isinstance(batch["max_tokens_enforced"], bool):
        raise TypeError("teacher continuation provider max_tokens_enforced must be a bool")
    max_tokens_enforced = batch["max_tokens_enforced"]
    if request.ignore_eos or request.require_exact_length:
        generated_token_counts = batch.get("generated_token_counts")
        if not max_tokens_enforced or generated_token_counts is None:
            raise ValueError("teacher rollout length must equal chunk_token_count")
        validate_generated_token_counts(generated_token_counts, request)

    metrics = empty_teacher_metrics()
    metrics["rollout_window"] = (request.started_at, time.perf_counter())
    provider_metrics = batch.get("metrics")
    if provider_metrics is not None:
        metrics["request_count"] = provider_metrics["request_count"]
        metrics["retry_count"] = provider_metrics["retry_count"]
        metrics["timeout_count"] = provider_metrics["timeout_count"]
        metrics["failure_count"] = provider_metrics["failure_count"]
        metrics["latency_seconds"] = list(provider_metrics["latency_seconds"])
        metrics["prefix_token_lengths"] = list(provider_metrics["prefix_token_lengths"])
    metrics["empty_continuation_count"] = empty_continuation_count
    metrics["max_tokens_enforced"] = max_tokens_enforced
    metrics["projected_generated_token_count"] = (
        len(request.prefix_contexts) * request.rollout_count * request.max_tokens
    )
    generated_token_count = batch["generated_token_count"]
    if generated_token_count is None:
        metrics["generated_token_count"] = 0
        metrics["generated_token_count_is_measured"] = False
    else:
        if not isinstance(generated_token_count, int) or isinstance(generated_token_count, bool):
            raise TypeError("teacher generated_token_count must be an int")
        metrics["generated_token_count"] = generated_token_count
        if metrics["generated_token_count"] < 0:
            raise ValueError("teacher generated_token_count must be non-negative")
        if request.ignore_eos or request.require_exact_length:
            generated_token_counts = batch.get("generated_token_counts")
            expected_generated_token_count = sum(sum(chunk_counts) for chunk_counts in generated_token_counts)
            if metrics["generated_token_count"] != expected_generated_token_count:
                raise ValueError("teacher generated_token_count must equal generated_token_counts total")
        if max_tokens_enforced and metrics["generated_token_count"] > metrics["projected_generated_token_count"]:
            raise ValueError("teacher generated_token_count exceeds projected cap")
        metrics["generated_token_count_is_measured"] = True
    metrics["provider_usage"] = copy_provider_usage(batch.get("usage"))
    return normalized_texts, metrics


def validate_generated_token_counts(
    generated_token_counts: Sequence[Sequence[int]],
    request: "OmniOPDTeacherContinuationRequest",
) -> None:
    if len(generated_token_counts) != len(request.prefix_contexts):
        raise ValueError("teacher rollout length must equal chunk_token_count")
    for chunk_counts in generated_token_counts:
        if len(chunk_counts) != request.rollout_count:
            raise ValueError("teacher rollout length must equal chunk_token_count")
        if any(not isinstance(count, int) or isinstance(count, bool) for count in chunk_counts):
            raise TypeError("teacher generated_token_counts values must be ints")
        if any(count != request.max_tokens for count in chunk_counts):
            raise ValueError("teacher rollout length must equal chunk_token_count")
