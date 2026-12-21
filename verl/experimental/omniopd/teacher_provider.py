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
import functools
import inspect
import math
import time
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, AbstractSet, Any, AsyncIterator, NotRequired, Optional, Protocol, TypedDict, TypeVar
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase
from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text
from verl.experimental.omniopd.teacher_metrics import (
    OmniOPDProviderUsageValue,
    OmniOPDTeacherMetrics,
    empty_teacher_metrics,
    merge_teacher_metrics,
)
from verl.experimental.omniopd.teacher_prefix import (
    OmniOPDTeacherPrefixCache,
    OmniOPDTeacherPrefixContext,
    OmniOPDTeacherRuntime,
    OmniOPDTeacherRuntimeCache,
    render_teacher_prefix_ids,
    render_teacher_text,
    validate_prefix_ids,
)
from verl.utils.misc.import_utils import load_extern_object
from verl.utils.tokenizer.tokenizer import build_multimodal_processor_inputs, normalize_token_ids

if TYPE_CHECKING:
    from verl.workers.config import DistillationTeacherModelConfig
    from verl.workers.rollout.llm_server import LLMServerClient


TeacherResult = TypeVar("TeacherResult")


async def gather_teacher_tasks(
    tasks: Sequence[asyncio.Task[TeacherResult]], failed: asyncio.Event | None = None
) -> list[TeacherResult]:
    if not tasks:
        return []
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                task.result()
        return [task.result() for task in tasks]
    except BaseException:
        if failed is not None:
            failed.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        drain = asyncio.gather(*tasks, return_exceptions=True)
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            await drain
            raise
        raise


@dataclass(frozen=True)
class TeacherClientRoute:
    key: str
    model_config: DistillationTeacherModelConfig
    client: LLMServerClient


class TeacherClientRouter:
    def __init__(
        self,
        teacher_model_configs: dict[str, DistillationTeacherModelConfig],
        teacher_client: dict[str, LLMServerClient],
        teacher_key: str,
    ) -> None:
        expected_keys = set(teacher_model_configs)
        if set(teacher_client.keys()) != expected_keys:
            raise ValueError(
                f"teacher client keys {sorted(teacher_client.keys())} "
                f"do not match teacher routing keys {sorted(expected_keys)}."
            )
        self.teacher_model_configs = dict(teacher_model_configs)
        self.teacher_key = teacher_key
        self.routes = {
            key: TeacherClientRoute(key=key, model_config=model_config, client=teacher_client[key])
            for key, model_config in self.teacher_model_configs.items()
        }

    def select(self, routing_key: Optional[str]) -> TeacherClientRoute:
        if len(self.routes) == 1:
            return next(iter(self.routes.values()))
        if routing_key is None:
            raise ValueError(
                f"Routing key is required for multi-teacher distillation "
                f"(configured via distillation.teacher_key={self.teacher_key!r})."
            )
        if routing_key not in self.routes:
            raise ValueError(
                f"No teacher configured for routing key {routing_key!r}. "
                f"Configured teachers: {sorted(self.teacher_model_configs)}."
            )
        return self.routes[routing_key]

    def route_keys(self) -> frozenset[str]:
        return frozenset(self.routes)


@dataclass(frozen=True)
class OmniOPDTeacherContinuationRequest:
    route_key: str | None
    teacher_route: TeacherClientRoute | None
    prefix_contexts: tuple[OmniOPDTeacherPrefixContext, ...]
    rollout_count: int
    max_tokens: int
    temperature: float
    top_p: float
    ignore_eos: bool
    require_exact_length: bool
    request_timeout: float
    max_attempts: int
    retry_delay: float
    multi_modal_data: Optional[dict[str, Any]]
    mm_processor_kwargs: Optional[dict[str, Any]]
    started_at: float = field(default_factory=time.perf_counter, compare=False, repr=False)
    batch_failed: asyncio.Event | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class OmniOPDTeacherSemaphoreSet:
    loop: asyncio.AbstractEventLoop
    global_semaphore: asyncio.Semaphore
    route_semaphores: Mapping[str, asyncio.Semaphore]


@dataclass(frozen=True)
class TeacherMultimodalPayload:
    image_data: list[Any] | None
    video_data: list[Any] | None
    audio_data: list[Any] | None


class OmniOPDTeacherContinuationBatch(TypedDict):
    texts: list[list[str]]
    generated_token_count: int | None
    generated_token_counts: NotRequired[list[list[int]]]
    prefix_token_count: NotRequired[int]
    max_tokens_enforced: bool
    usage: NotRequired[dict[str, OmniOPDProviderUsageValue]]
    metrics: NotRequired[OmniOPDTeacherMetrics]


class OmniOPDTeacherContinuationProvider(Protocol):
    async def generate_batch(
        self,
        request: OmniOPDTeacherContinuationRequest,
    ) -> OmniOPDTeacherContinuationBatch: ...


def make_teacher_rollout_sampling_params(
    max_tokens: int,
    temperature: float,
    top_p: float,
    ignore_eos: bool,
    require_exact_length: bool = False,
) -> dict[str, Any]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than 0")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
        raise ValueError("top_p must be in (0.0, 1.0]")

    sampling_params: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "ignore_eos": ignore_eos,
    }
    if ignore_eos or require_exact_length:
        sampling_params["min_tokens"] = max_tokens
    return sampling_params


async def call_teacher_generate_with_retry(
    teacher_runtime: OmniOPDTeacherRuntime,
    request_id: str,
    prompt_ids: list[int],
    sampling_params: Mapping[str, object],
    timeout: float,
    max_attempts: int,
    retry_delay: float,
    multi_modal_data: Optional[dict[str, Any]] = None,
    mm_processor_kwargs: Optional[dict[str, Any]] = None,
    video_features: list[dict[str, object]] | None = None,
) -> tuple[list[int], OmniOPDTeacherMetrics]:
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("teacher_rollout.request_timeout must be greater than 0")
    if max_attempts <= 0:
        raise ValueError("teacher_rollout.max_attempts must be greater than 0")
    if not math.isfinite(retry_delay) or retry_delay < 0.0:
        raise ValueError("teacher_rollout.retry_delay must be non-negative")

    metrics = empty_teacher_metrics()
    retryable_errors = (asyncio.TimeoutError, TimeoutError, ConnectionError)
    multimodal_payload = extract_teacher_multimodal_payload(multi_modal_data)
    processor_options: dict[str, object] = {}
    if video_features is not None:
        processor_options["mm_processor_output"] = video_features

    for attempt_index in range(max_attempts):
        if attempt_index > 0:
            metrics["retry_count"] += 1
        metrics["request_count"] += 1
        start_time = time.perf_counter()
        try:
            output = await asyncio.wait_for(
                teacher_runtime.client.generate(
                    request_id=request_id,
                    prompt_ids=list(prompt_ids),
                    sampling_params=dict(sampling_params),
                    image_data=multimodal_payload.image_data,
                    video_data=multimodal_payload.video_data,
                    audio_data=multimodal_payload.audio_data,
                    mm_processor_kwargs=mm_processor_kwargs,
                    **processor_options,
                ),
                timeout=timeout,
            )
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
            if output.stop_reason in {"abort", "aborted", "cancelled", "error"}:
                raise ValueError(f"teacher rollout did not complete: {output.stop_reason}")
            if not output.token_ids and output.stop_reason not in {"completed", "stop", "eos", "end_turn"}:
                raise ValueError("empty teacher rollout without a natural stop")
            return list(output.token_ids), metrics

    raise RuntimeError("omniopd teacher attempts exhausted without result")


def extract_teacher_multimodal_payload(multi_modal_data: Mapping[str, Any] | None) -> TeacherMultimodalPayload:
    if multi_modal_data is None:
        multimodal_data: Mapping[str, Any] = {}
    elif not isinstance(multi_modal_data, Mapping):
        raise TypeError("teacher multi_modal_data must be a mapping")
    else:
        multimodal_data = multi_modal_data
    return TeacherMultimodalPayload(
        image_data=select_teacher_multimodal_value(multimodal_data, "image", "images"),
        video_data=select_teacher_multimodal_value(multimodal_data, "video", "videos"),
        audio_data=select_teacher_multimodal_value(multimodal_data, "audio", "audios"),
    )


def select_teacher_multimodal_value(
    multi_modal_data: Mapping[str, Any],
    canonical_key: str,
    legacy_key: str,
) -> list[Any] | None:
    has_canonical_key = canonical_key in multi_modal_data
    has_legacy_key = legacy_key in multi_modal_data
    if has_canonical_key and has_legacy_key:
        raise ValueError(f"multi_modal_data must not contain both {canonical_key!r} and {legacy_key!r}")
    if has_canonical_key:
        return validate_teacher_multimodal_value(multi_modal_data[canonical_key])
    if has_legacy_key:
        return validate_teacher_multimodal_value(multi_modal_data[legacy_key])
    return None


def validate_teacher_multimodal_value(value: object) -> list[Any] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError("teacher multi_modal_data values must be lists")
    return value


def prepare_teacher_prefixes(
    runtime: OmniOPDTeacherRuntime,
    cache: OmniOPDTeacherPrefixCache,
    request: OmniOPDTeacherContinuationRequest,
) -> list[tuple[list[int], list[dict[str, object]] | None]]:
    media = extract_teacher_multimodal_payload(request.multi_modal_data)
    if not (media.image_data or media.video_data or media.audio_data):
        ids = render_teacher_prefix_ids(runtime, cache, request.prefix_contexts, max_new_tokens=request.max_tokens)
        return [(prefix, None) for prefix in ids]
    processor = runtime.processing_class
    if not callable(processor) or not hasattr(processor, "tokenizer"):
        raise ValueError("multimodal teacher replay requires a teacher processor")
    backend = runtime.model_config.inference.name
    if backend == "sglang" and media.audio_data:
        raise ValueError("SGLang teacher replay does not support audio")
    prefixes: list[tuple[list[int], list[dict[str, object]] | None]] = []
    for context in request.prefix_contexts:
        processed = build_multimodal_processor_inputs(
            processor,
            text=[render_teacher_text(runtime, context)],
            images=media.image_data or None,
            videos=media.video_data or None,
            audio=media.audio_data or None,
            mm_processor_kwargs={**(request.mm_processor_kwargs or {}), "add_special_tokens": False},
        )
        prefix = normalize_token_ids(processed["input_ids"])
        validate_prefix_ids(runtime, prefix, context, request.max_tokens)
        features = None
        if backend == "sglang" and media.video_data:
            features = AgentLoopBase.build_sglang_video_payload(media.video_data, processed)
            if not features:
                raise ValueError("SGLang video replay requires teacher video processor features")
        prefixes.append((prefix, features))
    return prefixes


def get_teacher_semaphore_set(
    semaphore_sets: MutableMapping[asyncio.AbstractEventLoop, OmniOPDTeacherSemaphoreSet],
    teacher_concurrency: int,
    teacher_concurrency_by_key: Mapping[str, int],
) -> OmniOPDTeacherSemaphoreSet:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as error:
        raise RuntimeError("omniopd teacher semaphores require a running event loop") from error
    if teacher_concurrency <= 0:
        raise ValueError("teacher_rollout.concurrency must be greater than 0")
    if any(value <= 0 for value in teacher_concurrency_by_key.values()):
        raise ValueError("teacher_rollout.concurrency_by_key values must be greater than 0")
    if loop in semaphore_sets:
        return semaphore_sets[loop]

    semaphore_set = OmniOPDTeacherSemaphoreSet(
        loop=loop,
        global_semaphore=asyncio.Semaphore(teacher_concurrency),
        route_semaphores={
            route_key: asyncio.Semaphore(route_concurrency)
            for route_key, route_concurrency in teacher_concurrency_by_key.items()
        },
    )
    semaphore_sets[loop] = semaphore_set
    return semaphore_set


class DefaultVerlTeacherContinuationProvider:
    def __init__(
        self,
        teacher_concurrency: int,
        teacher_concurrency_by_key: Mapping[str, int],
        teacher_route_keys: AbstractSet[str],
        prefix_cache_max_entries: int,
        apply_chat_template_kwargs: Mapping[str, object],
    ) -> None:
        if teacher_concurrency <= 0:
            raise ValueError("teacher_rollout.concurrency must be greater than 0")
        if any(value <= 0 for value in teacher_concurrency_by_key.values()):
            raise ValueError("teacher_rollout.concurrency_by_key values must be greater than 0")
        unknown_route_keys = set(teacher_concurrency_by_key) - set(teacher_route_keys)
        if unknown_route_keys:
            raise ValueError("teacher_rollout.concurrency_by_key contains unknown teacher route")
        if prefix_cache_max_entries <= 0:
            raise ValueError("teacher_rollout.prefix_cache_max_entries must be greater than 0")

        self.teacher_concurrency = teacher_concurrency
        self.teacher_concurrency_by_key = dict(teacher_concurrency_by_key)
        self.runtime_cache = OmniOPDTeacherRuntimeCache(apply_chat_template_kwargs)
        self.prefix_cache = OmniOPDTeacherPrefixCache(prefix_cache_max_entries)
        self.semaphore_sets: dict[asyncio.AbstractEventLoop, OmniOPDTeacherSemaphoreSet] = {}

    async def generate_batch(
        self,
        request: OmniOPDTeacherContinuationRequest,
    ) -> OmniOPDTeacherContinuationBatch:
        if request.teacher_route is None:
            raise ValueError("default teacher provider requires a verl teacher route")

        route_key = request.teacher_route.key
        effective_concurrency = self.teacher_concurrency_by_key.get(route_key, self.teacher_concurrency)
        max_connections = getattr(request.teacher_route.model_config.inference.server, "max_connections", None)
        if max_connections is not None and effective_concurrency > max_connections:
            raise ValueError("teacher_rollout concurrency exceeds teacher inference server max_connections")

        teacher_runtime = self.runtime_cache.get_runtime(request.teacher_route)
        prefixes = prepare_teacher_prefixes(teacher_runtime, self.prefix_cache, request)
        sampling_params = make_teacher_rollout_sampling_params(
            request.max_tokens,
            request.temperature,
            request.top_p,
            request.ignore_eos,
            request.require_exact_length,
        )
        semaphore_set = get_teacher_semaphore_set(
            self.semaphore_sets,
            self.teacher_concurrency,
            self.teacher_concurrency_by_key,
        )

        request_id_prefix = uuid4().hex
        tasks = [
            asyncio.create_task(
                self.generate_one_rollout(
                    semaphore_set,
                    teacher_runtime,
                    route_key,
                    request_id_prefix,
                    chunk_index,
                    rollout_index,
                    prefix_ids,
                    sampling_params,
                    request,
                    video_features,
                )
            )
            for chunk_index, (prefix_ids, video_features) in enumerate(prefixes)
            for rollout_index in range(request.rollout_count)
        ]
        gathered = await gather_teacher_tasks(tasks, request.batch_failed)

        generated_ids_by_chunk: list[list[list[int]]] = [
            [[] for rollout_index in range(request.rollout_count)] for chunk_index in prefixes
        ]
        generated_lengths_by_chunk: list[list[int]] = [
            [0 for rollout_index in range(request.rollout_count)] for chunk_index in prefixes
        ]
        metrics_items: list[OmniOPDTeacherMetrics] = []
        for chunk_index, rollout_index, generated_ids, metrics in gathered:
            validate_generated_ids(generated_ids, request)
            generated_ids_by_chunk[chunk_index][rollout_index] = generated_ids
            generated_lengths_by_chunk[chunk_index][rollout_index] = len(generated_ids)
            metrics["prefix_token_lengths"].append(len(prefixes[chunk_index][0]))
            metrics["generated_token_count"] = len(generated_ids)
            metrics["projected_generated_token_count"] = request.max_tokens
            metrics["generated_token_count_is_measured"] = True
            metrics["max_tokens_enforced"] = True
            metrics_items.append(metrics)

        merged_metrics = merge_teacher_metrics(metrics_items)
        teacher_texts_by_chunk = decode_teacher_rollout_texts(teacher_runtime, generated_ids_by_chunk)
        return {
            "texts": teacher_texts_by_chunk,
            "generated_token_count": merged_metrics["generated_token_count"],
            "generated_token_counts": generated_lengths_by_chunk,
            "max_tokens_enforced": True,
            "usage": {},
            "metrics": merged_metrics,
        }

    async def generate_one_rollout(
        self,
        semaphore_set: OmniOPDTeacherSemaphoreSet,
        teacher_runtime: OmniOPDTeacherRuntime,
        route_key: str,
        request_id_prefix: str,
        chunk_index: int,
        rollout_index: int,
        prefix_ids: list[int],
        sampling_params: Mapping[str, object],
        request: OmniOPDTeacherContinuationRequest,
        video_features: list[dict[str, object]] | None = None,
    ) -> tuple[int, int, list[int], OmniOPDTeacherMetrics]:
        route_semaphore = semaphore_set.route_semaphores.get(route_key)
        async with maybe_acquire_teacher_semaphore(route_semaphore):
            async with semaphore_set.global_semaphore:
                generated_ids, metrics = await call_teacher_generate_with_retry(
                    teacher_runtime=teacher_runtime,
                    request_id=f"omniopd:{request_id_prefix}:{route_key}:{chunk_index}:{rollout_index}",
                    prompt_ids=prefix_ids,
                    sampling_params=sampling_params,
                    timeout=request.request_timeout,
                    max_attempts=request.max_attempts,
                    retry_delay=request.retry_delay,
                    multi_modal_data=request.multi_modal_data,
                    mm_processor_kwargs=request.mm_processor_kwargs,
                    video_features=video_features,
                )
        return chunk_index, rollout_index, generated_ids, metrics


@asynccontextmanager
async def maybe_acquire_teacher_semaphore(semaphore: asyncio.Semaphore | None) -> AsyncIterator[None]:
    if semaphore is None:
        yield
        return
    async with semaphore:
        yield


def decode_teacher_rollout_texts(
    teacher_runtime: OmniOPDTeacherRuntime,
    generated_ids_by_chunk: Sequence[Sequence[Sequence[int]]],
) -> list[list[str]]:
    decoded_texts: list[list[str]] = []
    for generated_ids_by_rollout in generated_ids_by_chunk:
        chunk_texts: list[str] = []
        for generated_ids in generated_ids_by_rollout:
            if not generated_ids:
                chunk_texts.append("")
                continue
            if hasattr(teacher_runtime.processing_class, "decode"):
                decoded_text = teacher_runtime.processing_class.decode(list(generated_ids), skip_special_tokens=True)
            else:
                tokenizer = teacher_runtime.processing_class.tokenizer
                decoded_text = tokenizer.decode(list(generated_ids), skip_special_tokens=True)
            chunk_texts.append(prepare_omniopd_scoring_text(decoded_text))
        decoded_texts.append(chunk_texts)
    return decoded_texts


def validate_generated_ids(generated_ids: Sequence[int], request: OmniOPDTeacherContinuationRequest) -> None:
    if len(generated_ids) > request.max_tokens:
        raise ValueError("teacher rollout length exceeds chunk_token_count")
    if (request.ignore_eos or request.require_exact_length) and len(generated_ids) != request.max_tokens:
        raise ValueError("teacher rollout length must equal chunk_token_count")


def is_async_callable(callable_object: object) -> bool:
    while isinstance(callable_object, functools.partial):
        callable_object = callable_object.func
    callable_object = inspect.unwrap(callable_object)
    if inspect.iscoroutinefunction(callable_object):
        return True
    return inspect.iscoroutinefunction(type(callable_object).__call__)


def load_teacher_continuation_provider(
    provider_path: Optional[str],
    provider_name: str,
    provider_kwargs: Mapping[str, object],
    teacher_concurrency: int,
    teacher_concurrency_by_key: Mapping[str, int],
    teacher_route_keys: AbstractSet[str] | None,
    prefix_cache_max_entries: int,
    apply_chat_template_kwargs: Mapping[str, object],
) -> OmniOPDTeacherContinuationProvider:
    if not provider_name:
        raise ValueError("teacher_rollout.continuation_provider_name must not be empty")
    if provider_path is None:
        if provider_name != "DefaultVerlTeacherContinuationProvider":
            raise ValueError(
                "teacher_rollout.continuation_provider_name must be DefaultVerlTeacherContinuationProvider"
            )
        if not teacher_route_keys:
            raise ValueError("default teacher provider requires teacher route keys")
        return DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=teacher_concurrency,
            teacher_concurrency_by_key=teacher_concurrency_by_key,
            teacher_route_keys=teacher_route_keys,
            prefix_cache_max_entries=prefix_cache_max_entries,
            apply_chat_template_kwargs=apply_chat_template_kwargs,
        )

    provider_factory = load_extern_object(module_path=provider_path, object_name=provider_name)
    if callable(provider_factory):
        provider = provider_factory(**dict(provider_kwargs))
    else:
        provider = provider_factory
    generate_batch = getattr(provider, "generate_batch", None)
    if not callable(generate_batch):
        raise TypeError("teacher continuation provider must implement generate_batch")
    if not is_async_callable(generate_batch):
        raise TypeError("teacher continuation provider generate_batch must be async")
    return provider
