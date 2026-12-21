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

import math
from collections.abc import Sequence
from typing import Any, Optional

from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.experimental.omniopd.teacher_metrics import OmniOPDTeacherMetrics, validate_teacher_continuation_batch
from verl.experimental.omniopd.teacher_prefix import build_teacher_prefix_contexts
from verl.experimental.omniopd.teacher_provider import (
    DefaultVerlTeacherContinuationProvider,
    OmniOPDTeacherContinuationProvider,
    OmniOPDTeacherContinuationRequest,
    TeacherClientRouter,
    make_teacher_rollout_sampling_params,
)
from verl.workers.rollout.schemas import Message


class OmniOPDTeacherRolloutManager:
    def __init__(
        self,
        router: TeacherClientRouter | None,
        continuation_provider: OmniOPDTeacherContinuationProvider,
        request_timeout: float,
        max_attempts: int,
        retry_delay: float,
    ) -> None:
        if not math.isfinite(request_timeout) or request_timeout <= 0.0:
            raise ValueError("teacher_rollout.request_timeout must be greater than 0")
        if max_attempts <= 0:
            raise ValueError("teacher_rollout.max_attempts must be greater than 0")
        if not math.isfinite(retry_delay) or retry_delay < 0.0:
            raise ValueError("teacher_rollout.retry_delay must be non-negative")
        if router is None and isinstance(continuation_provider, DefaultVerlTeacherContinuationProvider):
            raise ValueError("default teacher provider requires TeacherClientRouter")

        self.router = router
        self.continuation_provider = continuation_provider
        self.request_timeout = request_timeout
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay

    async def generate_rollouts_for_prefixes(
        self,
        raw_prompt: Sequence[Message],
        response_ids: Sequence[int],
        chunks: Sequence[OmniOPDChunk],
        student_tokenizer: PreTrainedTokenizerBase,
        agent_name: str | None,
        rollout_count: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        ignore_eos: bool,
        require_exact_length: bool,
        assistant_turn_spans: object = None,
        message_snapshots: object = None,
        assistant_messages: object = None,
        tool_result_messages: object = None,
        active_tool_schemas: object = None,
        all_tool_schemas: object = None,
        response_role_mask: object = None,
        tool_schema_policy: str = "none",
        max_prefix_messages: Optional[int] = None,
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        routing_key: Optional[str] = None,
        prefix_contexts: Optional[Sequence[object]] = None,
    ) -> tuple[list[list[str]], OmniOPDTeacherMetrics]:
        if rollout_count <= 0:
            raise ValueError("rollout_count must be greater than 0")
        make_teacher_rollout_sampling_params(max_tokens, temperature, top_p, ignore_eos, require_exact_length)
        if self.router is not None:
            teacher_route = self.router.select(routing_key)
            route_key = teacher_route.key
        else:
            teacher_route = None
            route_key = routing_key

        if prefix_contexts is None:
            prefix_contexts = build_teacher_prefix_contexts(
                raw_prompt=raw_prompt,
                response_ids=response_ids,
                chunks=chunks,
                student_tokenizer=student_tokenizer,
                agent_name=agent_name,
                assistant_turn_spans=assistant_turn_spans,
                message_snapshots=message_snapshots,
                assistant_messages=assistant_messages,
                tool_result_messages=tool_result_messages,
                active_tool_schemas=active_tool_schemas,
                all_tool_schemas=all_tool_schemas,
                response_role_mask=response_role_mask,
                tool_schema_policy=tool_schema_policy,
                max_prefix_messages=max_prefix_messages,
            )
        request = OmniOPDTeacherContinuationRequest(
            route_key=route_key,
            teacher_route=teacher_route,
            prefix_contexts=tuple(prefix_contexts),
            rollout_count=rollout_count,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            ignore_eos=ignore_eos,
            require_exact_length=require_exact_length,
            request_timeout=self.request_timeout,
            max_attempts=self.max_attempts,
            retry_delay=self.retry_delay,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        batch = await self.continuation_provider.generate_batch(request)
        return validate_teacher_continuation_batch(request, batch)
