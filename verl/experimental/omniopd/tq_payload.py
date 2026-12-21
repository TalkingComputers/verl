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

import asyncio
import threading
from collections.abc import Coroutine, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack
from transfer_queue import KVBatchMeta

from verl.experimental.omniopd.rollout import OmniOPDRolloutBuilder
from verl.experimental.omniopd.teacher_metrics import empty_teacher_metrics
from verl.experimental.omniopd.teacher_prefix import Message
from verl.experimental.omniopd.verification import empty_verifier_metrics
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

OMNIOPD_TENSOR_KEYS: tuple[str, str, str] = (
    "omniopd_chunk_ids",
    "omniopd_chunk_targets",
    "omniopd_audited_mask",
)

OmniOPDMetadataValue = str | int | float | bool | None
T = TypeVar("T")


@dataclass(frozen=True)
class OmniOPDMetadata:
    data_source: str
    raw_prompt: Sequence[Message]
    extra_info: Mapping[str, object]
    agent_name: str | None
    teacher_routing_key: str | None
    assistant_turn_spans: object = None
    message_snapshots: object = None
    assistant_messages: object = None
    tool_result_messages: object = None
    active_tool_schemas: object = None
    all_tool_schemas: object = None
    response_role_mask: object = None
    multi_modal_data: object = None
    mm_processor_kwargs: object = None

    @classmethod
    def from_tq_row(
        cls,
        tq_data: TensorDict,
        row_index: int,
        teacher_key: str | None,
        required_metadata_keys: Sequence[str],
    ) -> "OmniOPDMetadata":
        for key in required_metadata_keys:
            if key not in tq_data.keys():
                raise KeyError(f"omniopd metadata field is missing: {key}")
        data_source = unwrap_tq_row_value(tq_data, "data_source", row_index)
        raw_prompt_value = unwrap_tq_row_value(tq_data, "raw_prompt", row_index)
        extra_info = unwrap_tq_row_value(tq_data, "extra_info", row_index)
        agent_name = unwrap_tq_row_value(tq_data, "agent_name", row_index)
        if teacher_key:
            teacher_routing_value = unwrap_tq_row_value(tq_data, teacher_key, row_index)
            teacher_routing_key = str(teacher_routing_value) if teacher_routing_value is not None else None
        else:
            teacher_routing_key = None
        if not isinstance(raw_prompt_value, Sequence) or isinstance(raw_prompt_value, str | bytes):
            raise ValueError("omniopd raw_prompt must be a sequence of messages")
        raw_prompt = tuple(
            message if isinstance(message, Message) else Message.model_validate(message) for message in raw_prompt_value
        )
        if not isinstance(extra_info, Mapping):
            raise ValueError("omniopd extra_info must be a mapping")
        return cls(
            data_source=str(data_source),
            raw_prompt=raw_prompt,
            extra_info=dict(extra_info),
            agent_name=str(agent_name) if agent_name is not None else None,
            teacher_routing_key=teacher_routing_key,
            assistant_turn_spans=unwrap_optional_tq_row_value(tq_data, "omniopd_assistant_turn_spans", row_index),
            message_snapshots=unwrap_optional_tq_row_value(tq_data, "omniopd_message_snapshots", row_index),
            assistant_messages=unwrap_optional_tq_row_value(tq_data, "omniopd_assistant_messages", row_index),
            tool_result_messages=unwrap_optional_tq_row_value(tq_data, "omniopd_tool_result_messages", row_index),
            active_tool_schemas=unwrap_optional_tq_row_value(tq_data, "omniopd_active_tool_schemas", row_index),
            all_tool_schemas=unwrap_optional_tq_row_value(tq_data, "omniopd_all_tool_schemas", row_index),
            response_role_mask=unwrap_optional_tq_row_value(tq_data, "omniopd_response_role_mask", row_index),
            multi_modal_data=unwrap_optional_tq_row_value(tq_data, "multi_modal_data", row_index),
            mm_processor_kwargs=unwrap_optional_tq_row_value(tq_data, "mm_processor_kwargs", row_index),
        )


class OmniOPDAsyncRunner:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.closed = False
        self.thread = threading.Thread(target=self.run_loop, name="omniopd async runner", daemon=True)
        self.thread.start()

    def run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(
        self,
        coroutine: Coroutine[object, object, T],
    ) -> T:
        if self.closed:
            raise RuntimeError("omniopd async runner is closed")
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self.loop:
            raise RuntimeError("omniopd async runner cannot be called from its own event loop")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


def unwrap_tq_row_value(tq_data: TensorDict, key: str, row_index: int) -> object:
    value = tq_data[key]
    return unwrap_row_value(value, row_index)


def unwrap_optional_tq_row_value(tq_data: TensorDict, key: str, row_index: int, default: object = None) -> object:
    if key not in tq_data.keys():
        return default
    value = unwrap_tq_row_value(tq_data, key, row_index)
    return default if value is None else value


def unwrap_row_value(value: object, row_index: int) -> object:
    if isinstance(value, NonTensorData):
        return value.data
    if isinstance(value, NonTensorStack):
        return unwrap_row_value(value[row_index], row_index)
    if isinstance(value, torch.Tensor):
        item = value[row_index] if value.ndim > 0 else value
        return item.item() if item.ndim == 0 else item
    if isinstance(value, np.ndarray):
        item = value[row_index] if value.ndim > 0 else value
        return item.tolist() if isinstance(item, np.ndarray | np.generic) else item
    if isinstance(value, list | tuple):
        return value[row_index]
    if hasattr(value, "data") and not isinstance(value, bytes | str):
        return value.data
    return value


def trim_response_row(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    student_log_probs: torch.Tensor,
    token_entropies: torch.Tensor,
) -> tuple[list[int], list[int], list[float], list[float]]:
    if any(tensor.ndim != 1 for tensor in (responses, response_mask, student_log_probs, token_entropies)):
        raise ValueError("omniopd response tensors must be one-dimensional")
    if not (responses.shape == response_mask.shape == student_log_probs.shape == token_entropies.shape):
        raise ValueError("omniopd response tensors must have matching shapes")
    generated_positions = torch.nonzero(response_mask.bool(), as_tuple=False).flatten()
    if generated_positions.numel() == 0:
        raise ValueError("omniopd response row has no generated tokens")
    end_index = int(generated_positions[-1].item()) + 1
    return (
        [int(value) for value in responses[:end_index].tolist()],
        [int(value) for value in response_mask[:end_index].tolist()],
        [float(value) for value in student_log_probs[:end_index].tolist()],
        [float(value) for value in token_entropies[:end_index].tolist()],
    )


async def build_omniopd_tensors_for_batch(
    builder: OmniOPDRolloutBuilder | None,
    batch_tags: Sequence[Mapping[str, object]],
    teacher_key: str | None,
    prompts: torch.Tensor,
    prompt_mask: torch.Tensor,
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    student_log_probs: torch.Tensor,
    token_entropies: torch.Tensor,
    tq_data: TensorDict,
    required_metadata_keys: Sequence[str],
) -> tuple[dict[str, torch.Tensor], list[dict[str, object]]]:
    if builder is None:
        raise ValueError("omniopd builder is required")
    tensors = (prompts, prompt_mask, responses, response_mask, student_log_probs, token_entropies)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("omniopd batch tensors must be two-dimensional")
    batch_size = responses.shape[0]
    if any(tensor.shape[0] != batch_size for tensor in tensors):
        raise ValueError("omniopd batch tensor sizes must match")
    if len(batch_tags) != batch_size:
        raise ValueError("omniopd batch tag count must match batch size")

    response_width = responses.shape[1]
    results: list[dict[str, object] | None] = [None] * batch_size
    non_padding_indices: list[int] = []
    empty_response_indices: set[int] = set()
    coroutines = []
    for row_index, tag in enumerate(batch_tags):
        if tag.get("is_padding", False):
            continue
        if not bool(response_mask[row_index].bool().any()):
            empty_response_indices.add(row_index)
            continue
        response_ids, mask, log_probs, entropies = trim_response_row(
            responses[row_index],
            response_mask[row_index],
            student_log_probs[row_index],
            token_entropies[row_index],
        )
        prompt_ids = [int(value) for value in prompts[row_index][prompt_mask[row_index].bool()].tolist()]
        metadata = OmniOPDMetadata.from_tq_row(
            tq_data,
            row_index,
            teacher_key=teacher_key,
            required_metadata_keys=required_metadata_keys,
        )
        non_padding_indices.append(row_index)
        coroutines.append(
            builder.build_sample(
                data_source=metadata.data_source,
                raw_prompt=metadata.raw_prompt,
                extra_info=metadata.extra_info,
                agent_name=metadata.agent_name,
                teacher_routing_key=metadata.teacher_routing_key,
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=mask,
                student_log_probs=log_probs,
                token_entropies=entropies,
                assistant_turn_spans=metadata.assistant_turn_spans,
                message_snapshots=metadata.message_snapshots,
                assistant_messages=metadata.assistant_messages,
                tool_result_messages=metadata.tool_result_messages,
                active_tool_schemas=metadata.active_tool_schemas,
                all_tool_schemas=metadata.all_tool_schemas,
                response_role_mask=metadata.response_role_mask,
                multi_modal_data=metadata.multi_modal_data,
                mm_processor_kwargs=metadata.mm_processor_kwargs,
            )
        )

    gathered_results = await asyncio.gather(*coroutines) if coroutines else []
    if hasattr(builder, "omniopd_config"):
        max_chunks = int(builder.omniopd_config.chunking.max_chunks)
    else:
        max_chunks = 0
    for row_index, result in zip(non_padding_indices, gathered_results, strict=True):
        results[row_index] = result
        max_chunks = max(max_chunks, int(result["tensors"]["omniopd_chunk_targets"].shape[0]))
    if max_chunks <= 0:
        raise ValueError("omniopd max_chunks must be greater than 0")

    diagnostics: list[dict[str, object]] = []
    per_key_values: dict[str, list[torch.Tensor]] = {key: [] for key in OMNIOPD_TENSOR_KEYS}
    for row_index, result in enumerate(results):
        if result is None:
            sample_tensors = make_noop_tensors(response_width, max_chunks)
            if row_index in empty_response_indices:
                diagnostics.append(make_empty_response_diagnostics())
            else:
                diagnostics.append({"is_padding": True, "audited_chunk_count": 0})
        else:
            sample_tensors = pad_sample_tensors(result["tensors"], response_width)
            diagnostics.append(dict(result["diagnostics"]))
        for key in OMNIOPD_TENSOR_KEYS:
            per_key_values[key].append(sample_tensors[key])

    return {key: torch.stack(values, dim=0) for key, values in per_key_values.items()}, diagnostics


def make_noop_tensors(response_width: int, max_chunks: int) -> dict[str, torch.Tensor]:
    return {
        "omniopd_chunk_ids": torch.full((response_width,), -1, dtype=torch.long),
        "omniopd_chunk_targets": torch.zeros((max_chunks,), dtype=torch.float32),
        "omniopd_audited_mask": torch.zeros((response_width,), dtype=torch.bool),
    }


def make_empty_response_diagnostics() -> dict[str, object]:
    return {
        "is_padding": False,
        "empty_response": True,
        "audited_chunk_count": 0,
        "chunk_budget_insufficient": True,
        "omniopd_chunk_scores": [],
        "omniopd_chunks": [],
        "omniopd_chunk_priors": [],
        "omniopd_token_entropies": [],
        "omniopd_teacher_metrics": empty_teacher_metrics(),
        "omniopd_verifier_metrics": empty_verifier_metrics(),
    }


def pad_sample_tensors(sample_tensors: Mapping[str, torch.Tensor], response_width: int) -> dict[str, torch.Tensor]:
    chunk_ids = pad_vector(sample_tensors["omniopd_chunk_ids"], response_width, -1)
    audited_mask = pad_vector(sample_tensors["omniopd_audited_mask"], response_width, False)
    return {
        "omniopd_chunk_ids": chunk_ids.long(),
        "omniopd_chunk_targets": sample_tensors["omniopd_chunk_targets"].float(),
        "omniopd_audited_mask": audited_mask.bool(),
    }


def pad_vector(tensor: torch.Tensor, response_width: int, value: int | bool) -> torch.Tensor:
    if tensor.ndim != 1:
        raise ValueError("omniopd sample tensors must be one-dimensional")
    if tensor.shape[0] > response_width:
        raise ValueError("omniopd sample tensor length exceeds response width")
    if tensor.shape[0] == response_width:
        return tensor
    pad_shape = (response_width - tensor.shape[0],)
    return torch.cat([tensor, torch.full(pad_shape, value, dtype=tensor.dtype, device=tensor.device)])


def run_omniopd_tensors_for_batch(
    builder: OmniOPDRolloutBuilder | None,
    async_runner: OmniOPDAsyncRunner | None,
    batch_tags: Sequence[Mapping[str, object]],
    teacher_key: str | None,
    prompts: torch.Tensor,
    prompt_mask: torch.Tensor,
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    student_log_probs: torch.Tensor,
    token_entropies: torch.Tensor,
    tq_data: TensorDict,
    required_metadata_keys: Sequence[str],
) -> tuple[dict[str, torch.Tensor], list[dict[str, object]]]:
    if async_runner is None:
        raise ValueError("omniopd async runner is required")
    coroutine = build_omniopd_tensors_for_batch(
        builder=builder,
        batch_tags=batch_tags,
        teacher_key=teacher_key,
        prompts=prompts,
        prompt_mask=prompt_mask,
        responses=responses,
        response_mask=response_mask,
        student_log_probs=student_log_probs,
        token_entropies=token_entropies,
        tq_data=tq_data,
        required_metadata_keys=required_metadata_keys,
    )
    return async_runner.run(coroutine)


def put_omniopd_tensors_to_tq(
    keys: Sequence[str],
    partition_id: str,
    tensors: Mapping[str, torch.Tensor],
    diagnostics: Sequence[Mapping[str, object]],
) -> None:
    key_count = len(keys)
    if any(tensors[key].shape[0] != key_count for key in OMNIOPD_TENSOR_KEYS):
        raise ValueError("omniopd tensors must match TransferQueue key count")
    if len(diagnostics) != key_count:
        raise ValueError("omniopd diagnostics length must match TransferQueue key count")
    fields = []
    for row_index, diagnostic in enumerate(diagnostics):
        field = {key: tensors[key][row_index] for key in OMNIOPD_TENSOR_KEYS}
        field["omniopd_diagnostics"] = dict(diagnostic)
        fields.append(field)
    tq.kv_batch_put(keys=list(keys), partition_id=partition_id, fields=list_of_dict_to_tensordict(fields))


def add_omniopd_runtime_metrics(
    metrics: dict[str, object],
    diagnostics: Sequence[Mapping[str, object]],
) -> None:
    active_diagnostics = [diagnostic for diagnostic in diagnostics if not diagnostic.get("is_padding", False)]
    if not active_diagnostics:
        return
    teacher_totals: MutableMapping[str, object] = {
        "request_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
        "failure_count": 0,
        "empty_continuation_count": 0,
        "generated_token_count": 0,
        "projected_generated_token_count": 0,
        "generated_token_count_is_measured": True,
        "max_tokens_enforced": True,
        "latency_seconds": [],
        "prefix_token_lengths": [],
    }
    verifier_totals: MutableMapping[str, object] = {
        "request_count": 0,
        "retry_count": 0,
        "timeout_count": 0,
        "failure_count": 0,
        "latency_seconds": [],
    }
    chunk_counts = []
    insufficient_count = 0
    for diagnostic in active_diagnostics:
        teacher_metrics = diagnostic["omniopd_teacher_metrics"]
        verifier_metrics = diagnostic["omniopd_verifier_metrics"]
        for key in (
            "request_count",
            "retry_count",
            "timeout_count",
            "failure_count",
            "empty_continuation_count",
            "generated_token_count",
            "projected_generated_token_count",
        ):
            teacher_totals[key] = int(teacher_totals[key]) + int(teacher_metrics[key])
        teacher_totals["generated_token_count_is_measured"] = bool(
            teacher_totals["generated_token_count_is_measured"]
        ) and bool(teacher_metrics["generated_token_count_is_measured"])
        teacher_totals["max_tokens_enforced"] = bool(teacher_totals["max_tokens_enforced"]) and bool(
            teacher_metrics["max_tokens_enforced"]
        )
        teacher_totals["latency_seconds"].extend(teacher_metrics["latency_seconds"])
        teacher_totals["prefix_token_lengths"].extend(teacher_metrics["prefix_token_lengths"])
        for key in ("request_count", "retry_count", "timeout_count", "failure_count"):
            verifier_totals[key] = int(verifier_totals[key]) + int(verifier_metrics[key])
        verifier_totals["latency_seconds"].extend(verifier_metrics["latency_seconds"])
        chunk_counts.append(int(diagnostic.get("audited_chunk_count", len(diagnostic.get("omniopd_chunks", [])))))
        insufficient_count += int(bool(diagnostic.get("chunk_budget_insufficient", False)))

    metrics["omniopd/teacher/requests"] = teacher_totals["request_count"]
    metrics["omniopd/teacher/retries"] = teacher_totals["retry_count"]
    metrics["omniopd/teacher/timeouts"] = teacher_totals["timeout_count"]
    metrics["omniopd/teacher/failures"] = teacher_totals["failure_count"]
    metrics["omniopd/teacher/empty_continuations"] = teacher_totals["empty_continuation_count"]
    metrics["omniopd/teacher/generated_tokens"] = teacher_totals["generated_token_count"]
    metrics["omniopd/teacher/projected_generated_tokens"] = teacher_totals["projected_generated_token_count"]
    metrics["omniopd/teacher/generated_tokens_measured"] = teacher_totals["generated_token_count_is_measured"]
    metrics["omniopd/teacher/max_tokens_enforced"] = teacher_totals["max_tokens_enforced"]
    add_sequence_metrics(metrics, "omniopd/teacher/latency_seconds", teacher_totals["latency_seconds"])
    add_sequence_metrics(metrics, "omniopd/teacher/prefix_tokens", teacher_totals["prefix_token_lengths"])
    if teacher_totals["generated_token_count_is_measured"] and sum(teacher_totals["latency_seconds"]) > 0.0:
        metrics["omniopd/teacher/tokens_per_second"] = teacher_totals["generated_token_count"] / sum(
            teacher_totals["latency_seconds"]
        )
    metrics["omniopd/verifier/requests"] = verifier_totals["request_count"]
    metrics["omniopd/verifier/retries"] = verifier_totals["retry_count"]
    metrics["omniopd/verifier/timeouts"] = verifier_totals["timeout_count"]
    metrics["omniopd/verifier/failures"] = verifier_totals["failure_count"]
    add_sequence_metrics(metrics, "omniopd/verifier/latency_seconds", verifier_totals["latency_seconds"])
    metrics["omniopd/chunks_per_sample_mean"] = float(np.mean(chunk_counts))
    metrics["omniopd/chunks_per_sample_max"] = int(max(chunk_counts))
    metrics["omniopd/chunk_budget_insufficient_count"] = insufficient_count
    metrics["omniopd/unsupported_prefill_count"] = sum(
        int(diagnostic.get("unsupported_prefill_count", 0)) for diagnostic in active_diagnostics
    )
    metrics["omniopd/empty_response_count"] = sum(
        1 for diagnostic in active_diagnostics if diagnostic.get("empty_response", False)
    )


def add_sequence_metrics(metrics: dict[str, object], prefix: str, values: Sequence[float | int]) -> None:
    if not values:
        return
    metrics[f"{prefix}_mean"] = float(np.mean(values))
    metrics[f"{prefix}_max"] = float(max(values))


def compute_omniopd_fields(
    rollout_builder: OmniOPDRolloutBuilder,
    async_runner: OmniOPDAsyncRunner | None,
    batch: KVBatchMeta,
    metrics: dict[str, object],
    teacher_key: str | None,
    required_metadata_keys: Sequence[str],
) -> KVBatchMeta:
    if rollout_builder is None:
        raise ValueError("omniopd builder is required")
    if async_runner is None:
        raise ValueError("omniopd async runner is required")
    fields = [
        "prompts",
        "responses",
        "response_mask",
        "old_log_probs",
        "entropy",
        *required_metadata_keys,
    ]
    if teacher_key:
        fields.append(teacher_key)
    tq_data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=deduplicate(fields))
    optional_defaults = {
        "extra_info": {},
        "agent_name": None,
        "omniopd_assistant_turn_spans": None,
        "omniopd_message_snapshots": None,
        "omniopd_assistant_messages": None,
        "omniopd_tool_result_messages": None,
        "omniopd_active_tool_schemas": None,
        "omniopd_all_tool_schemas": None,
        "omniopd_response_role_mask": None,
        "multi_modal_data": None,
        "mm_processor_kwargs": None,
    }
    for optional_field, default_value in optional_defaults.items():
        try:
            optional_data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=[optional_field],
            )
        except (KeyError, ValueError) as error:
            if isinstance(error, ValueError) and optional_field not in str(error):
                raise
            tq_data[optional_field] = make_optional_metadata_stack(default_value, batch.keys)
            continue
        if optional_field in optional_data.keys():
            tq_data[optional_field] = wrap_optional_metadata_value(
                optional_data[optional_field], optional_field, batch.keys
            )
        else:
            tq_data[optional_field] = make_optional_metadata_stack(default_value, batch.keys)
    prompt_lengths = get_nested_lengths(tq_data["prompts"])
    padded_data = tq_data.select("prompts", "responses", "response_mask", "old_log_probs", "entropy").to_padded_tensor()
    prompts = padded_data["prompts"]
    prompt_mask = build_length_mask(prompt_lengths, prompts.shape[1], prompts.device)
    tensors, diagnostics = run_omniopd_tensors_for_batch(
        builder=rollout_builder,
        async_runner=async_runner,
        batch_tags=batch.tags,
        teacher_key=teacher_key,
        prompts=prompts,
        prompt_mask=prompt_mask,
        responses=padded_data["responses"],
        response_mask=padded_data["response_mask"],
        student_log_probs=padded_data["old_log_probs"],
        token_entropies=padded_data["entropy"],
        tq_data=tq_data,
        required_metadata_keys=required_metadata_keys,
    )
    put_omniopd_tensors_to_tq(batch.keys, batch.partition_id, tensors, diagnostics)
    extend_batch_fields_with_omniopd_tensors(batch)
    add_omniopd_runtime_metrics(metrics, diagnostics)
    add_omniopd_tensor_metrics(metrics, tensors, diagnostics, padded_data["response_mask"])
    return batch


def extend_batch_fields_with_omniopd_tensors(batch: KVBatchMeta) -> None:
    # Downstream worker calls (e.g. update_actor) fetch TQ rows through the batch
    # meta's field selection, which earlier trainer stages materialize as a
    # concrete field list. The omniopd tensors are written through a raw
    # kv_batch_put, so the selection must be extended or the actor loss never
    # sees them. Diagnostics stay out of the selection on purpose: they are heavy
    # non-tensor payloads the actor does not need.
    if batch.fields is None:
        return
    field_names = [batch.fields] if isinstance(batch.fields, str) else list(batch.fields)
    for key in OMNIOPD_TENSOR_KEYS:
        if key not in field_names:
            field_names.append(key)
    batch.fields = field_names


def compute_omniopd_metrics(
    batch: KVBatchMeta,
    metrics: dict[str, object],
    global_steps: int,
    epoch: int | None,
) -> None:
    data = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["response_mask", *OMNIOPD_TENSOR_KEYS, "entropy"],
    ).to_padded_tensor()
    response_mask = data["response_mask"].bool()
    non_padding_mask = torch.tensor(
        [not tag.get("is_padding", False) for tag in batch.tags],
        dtype=torch.bool,
        device=response_mask.device,
    )
    response_lengths = response_mask[non_padding_mask].sum(dim=1).float()
    audited_mask = data["omniopd_audited_mask"].bool()[non_padding_mask]
    target_values = collect_target_values(
        data["omniopd_chunk_ids"][non_padding_mask],
        data["omniopd_chunk_targets"][non_padding_mask],
    )
    metrics["training/global_step"] = global_steps
    if epoch is not None:
        metrics["training/epoch"] = epoch
    if response_lengths.numel() > 0:
        metrics["training/response_length/mean"] = response_lengths.mean().item()
        metrics["training/response_length/max"] = response_lengths.max().item()
        valid_audited_tokens = (audited_mask & response_mask[non_padding_mask]).sum()
        valid_response_tokens = response_mask[non_padding_mask].sum()
        if valid_response_tokens > 0:
            metrics["training/omniopd_audited_token_ratio"] = (valid_audited_tokens / valid_response_tokens).item()
            metrics["actor/entropy"] = data["entropy"][non_padding_mask][response_mask[non_padding_mask]].mean().item()
    if target_values.numel() == 0:
        metrics["training/omniopd_target_count"] = 0
    else:
        metrics["training/omniopd_target_count"] = int(target_values.numel())
        metrics["training/omniopd_target_mean"] = target_values.mean().item()
        metrics["training/omniopd_target_min"] = target_values.min().item()
        metrics["training/omniopd_target_max"] = target_values.max().item()


def add_omniopd_tensor_metrics(
    metrics: dict[str, object],
    tensors: Mapping[str, torch.Tensor],
    diagnostics: Sequence[Mapping[str, object]],
    response_mask: torch.Tensor,
) -> None:
    active_rows = [
        row_index for row_index, diagnostic in enumerate(diagnostics) if not diagnostic.get("is_padding", False)
    ]
    if not active_rows:
        return
    row_tensor = torch.tensor(active_rows, dtype=torch.long, device=tensors["omniopd_audited_mask"].device)
    audited_mask = tensors["omniopd_audited_mask"][row_tensor]
    active_response_mask = response_mask.to(audited_mask.device).bool()[row_tensor]
    if active_response_mask.any():
        metrics["omniopd/audited_token_ratio"] = (
            (audited_mask & active_response_mask).sum() / active_response_mask.sum()
        ).item()
    target_values = collect_target_values(
        tensors["omniopd_chunk_ids"][row_tensor],
        tensors["omniopd_chunk_targets"][row_tensor],
    )
    if target_values.numel() > 0:
        metrics["omniopd/target_mean"] = target_values.mean().item()


def collect_target_values(chunk_ids: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
    values = []
    for row_index in range(chunk_ids.shape[0]):
        row_chunk_ids = chunk_ids[row_index][chunk_ids[row_index] >= 0].unique(sorted=True)
        if row_chunk_ids.numel() > 0:
            values.append(chunk_targets[row_index, row_chunk_ids])
    if not values:
        return torch.empty(0, dtype=chunk_targets.dtype, device=chunk_targets.device)
    return torch.cat(values)


def make_optional_metadata_stack(default_value: object, keys: Sequence[str]) -> NonTensorStack:
    values_by_key = {key: dict(default_value) if isinstance(default_value, dict) else default_value for key in keys}
    return NonTensorStack.from_list([NonTensorData(values_by_key[key]) for key in keys])


def wrap_optional_metadata_value(value: object, field_name: str, keys: Sequence[str]) -> object:
    """Wrap raw per-row TQ payloads so TensorDict does not shape-check them.

    kv_batch_get can return non-tensor row payloads (lists of spans, role masks,
    message snapshots) as plain Python lists. Assigning a bare list to a
    TensorDict triggers tensor shape validation and fails, so re-wrap row values
    into a NonTensorStack. Tensor and already-wrapped values pass through.
    """
    if isinstance(value, torch.Tensor | NonTensorData | NonTensorStack):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list | tuple):
        if len(value) != len(keys):
            raise ValueError(f"omniopd optional metadata {field_name!r} row count must match TransferQueue key count")
        return NonTensorStack.from_list(
            [item if isinstance(item, NonTensorData) else NonTensorData(item) for item in value]
        )
    raise ValueError(f"omniopd optional metadata {field_name!r} has unsupported payload type {type(value)!r}")


def deduplicate(values: Sequence[str]) -> list[str]:
    seen = set()
    output = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def get_nested_lengths(value: object) -> torch.Tensor:
    offsets = getattr(value, "offsets", None)
    if callable(offsets):
        return offsets().diff().to(torch.long)
    if isinstance(value, torch.Tensor):
        return torch.full((value.shape[0],), value.shape[1], dtype=torch.long, device=value.device)
    raise ValueError("omniopd prompts must be tensor-like")


def build_length_mask(lengths: torch.Tensor, width: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(width, device=device).unsqueeze(0)
    return positions < lengths.to(device).unsqueeze(1)
