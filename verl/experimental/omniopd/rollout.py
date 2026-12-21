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
import math
from collections.abc import Mapping, Sequence
from typing import TypedDict

from omegaconf import DictConfig
from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.chunking import (
    OmniOPDSampleTensors,
    build_sample_tensors,
    pick_audit_chunks,
    score_verified_chunks,
)
from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text
from verl.experimental.omniopd.teacher_metrics import empty_teacher_metrics
from verl.experimental.omniopd.teacher_prefix import Message, OmniOPDTeacherPrefixContext, build_teacher_prefix_contexts
from verl.experimental.omniopd.teacher_rollout import OmniOPDTeacherRolloutManager
from verl.experimental.omniopd.verification import empty_verifier_metrics, load_omniopd_verifier, verify_omniopd_chunks


class OmniOPDRolloutResult(TypedDict):
    tensors: OmniOPDSampleTensors
    diagnostics: dict[str, object]


def has_contiguous_generated_response(response_mask: Sequence[int]) -> bool:
    return all(bool(mask_value) for mask_value in response_mask)


class OmniOPDRolloutBuilder:
    def __init__(
        self,
        config: DictConfig,
        tokenizer: PreTrainedTokenizerBase,
        teacher_rollout_manager: OmniOPDTeacherRolloutManager,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.teacher_rollout_manager = teacher_rollout_manager
        self.omniopd_config = config.distillation.omniopd
        verifier_config = self.omniopd_config.verifier
        if not verifier_config.path:
            raise ValueError("distillation.omniopd.verifier.path must be set for omniopd_chunk")
        self.verifier = load_omniopd_verifier(verifier_config.path, verifier_config.name)
        self.verifier_kwargs = dict(verifier_config.kwargs)

    async def build_sample(
        self,
        data_source: str,
        raw_prompt: Sequence[Message],
        extra_info: Mapping[str, object],
        agent_name: str | None,
        teacher_routing_key: str | None,
        prompt_ids: list[int],
        response_ids: list[int],
        response_mask: list[int],
        student_log_probs: list[float],
        token_entropies: list[float],
        assistant_turn_spans: object = None,
        message_snapshots: object = None,
        assistant_messages: object = None,
        tool_result_messages: object = None,
        active_tool_schemas: object = None,
        all_tool_schemas: object = None,
        response_role_mask: object = None,
        multi_modal_data: object = None,
        mm_processor_kwargs: object = None,
        batch_failed: asyncio.Event | None = None,
    ) -> OmniOPDRolloutResult:
        if len(response_ids) != len(response_mask):
            raise ValueError("response_ids and response_mask must have the same length")
        if len(response_ids) != len(student_log_probs):
            raise ValueError("response_ids and student_log_probs must have the same length")
        if len(response_ids) != len(token_entropies):
            raise ValueError("response_ids and token_entropies must have the same length")
        if not token_entropies:
            raise ValueError("omniopd requires predictive entropy")
        if not any(response_mask):
            raise ValueError("response_mask must contain at least one generated token")
        agent_context = self.omniopd_config.agent_context
        self.validate_agent_context(
            agent_name=agent_name,
            response_mask=response_mask,
            assistant_turn_spans=assistant_turn_spans,
            message_snapshots=message_snapshots,
            response_role_mask=response_role_mask,
        )
        audit_mask = self.build_audit_mask(response_mask, response_role_mask, agent_context)

        response_text = prepare_omniopd_scoring_text(self.tokenizer.decode(response_ids, skip_special_tokens=True))
        chunking_config = self.omniopd_config.chunking
        chunks = []
        if any(audit_mask):
            chunks = pick_audit_chunks(
                response_ids=response_ids,
                response_mask=audit_mask,
                token_entropies=token_entropies,
                max_chunks=chunking_config.max_chunks,
                chunk_token_count=chunking_config.token_count,
                tokenizer=self.tokenizer,
            )
        selected_count = len(chunks)
        prefix_contexts: list[OmniOPDTeacherPrefixContext] = []
        if chunks:
            prefix_contexts = build_teacher_prefix_contexts(
                raw_prompt=raw_prompt,
                response_ids=response_ids,
                chunks=chunks,
                student_tokenizer=self.tokenizer,
                agent_name=agent_name,
                assistant_turn_spans=assistant_turn_spans,
                message_snapshots=message_snapshots,
                assistant_messages=assistant_messages,
                tool_result_messages=tool_result_messages,
                active_tool_schemas=active_tool_schemas,
                all_tool_schemas=all_tool_schemas,
                response_role_mask=response_role_mask,
                tool_schema_policy=str(agent_context.tool_schema_policy),
                max_prefix_messages=int(agent_context.max_prefix_messages),
                include_tool_results=bool(agent_context.include_tool_results),
            )
            provider = getattr(self.teacher_rollout_manager, "continuation_provider", None)
            if getattr(provider, "requires_non_whitespace_prefill", False):
                prefix_contexts = [
                    context for context in prefix_contexts if not context.partial_assistant_text[-1:].isspace()
                ]
                chunks = [context.chunk for context in prefix_contexts]
        student_priors = [
            math.exp(
                sum(student_log_probs[chunk["start_token"] : chunk["end_token"]])
                / (chunk["end_token"] - chunk["start_token"])
            )
            for chunk in chunks
        ]
        if chunks:
            teacher_config = self.omniopd_config.teacher_rollout
            teacher_texts_by_chunk, teacher_metrics = await self.teacher_rollout_manager.generate_rollouts_for_prefixes(
                raw_prompt=raw_prompt,
                response_ids=response_ids,
                chunks=chunks,
                student_tokenizer=self.tokenizer,
                agent_name=agent_name,
                assistant_turn_spans=assistant_turn_spans,
                message_snapshots=message_snapshots,
                assistant_messages=assistant_messages,
                tool_result_messages=tool_result_messages,
                active_tool_schemas=active_tool_schemas,
                all_tool_schemas=all_tool_schemas,
                response_role_mask=response_role_mask,
                tool_schema_policy=str(agent_context.tool_schema_policy),
                max_prefix_messages=int(agent_context.max_prefix_messages),
                multi_modal_data=multi_modal_data if bool(agent_context.include_multimodal_context) else None,
                mm_processor_kwargs=mm_processor_kwargs if bool(agent_context.include_multimodal_context) else None,
                routing_key=teacher_routing_key,
                rollout_count=teacher_config.rollouts_per_chunk,
                max_tokens=chunking_config.token_count,
                temperature=teacher_config.temperature,
                top_p=teacher_config.top_p,
                ignore_eos=teacher_config.ignore_eos,
                require_exact_length=teacher_config.require_exact_length,
                prefix_contexts=prefix_contexts,
                batch_failed=batch_failed,
            )
            verifier_config = self.omniopd_config.verifier
            verifier_results, verifier_metrics = await verify_omniopd_chunks(
                verifier=self.verifier,
                verifier_kwargs=self.verifier_kwargs,
                verifier_timeout=verifier_config.timeout,
                verifier_max_attempts=verifier_config.max_attempts,
                verifier_retry_delay=verifier_config.retry_delay,
                data_source=data_source,
                raw_prompt=raw_prompt,
                extra_info=extra_info,
                agent_name=agent_name,
                teacher_routing_key=teacher_routing_key,
                tokenizer=self.tokenizer,
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=response_mask,
                response_text=response_text,
                chunks=chunks,
                teacher_texts_by_chunk=teacher_texts_by_chunk,
                teacher_rollout_count=teacher_config.rollouts_per_chunk,
                prefix_contexts=prefix_contexts,
            )
            chunk_scores = score_verified_chunks(
                verifier_results=verifier_results,
                student_priors=student_priors,
                teacher_rollout_count=teacher_config.rollouts_per_chunk,
                alpha=self.omniopd_config.scoring.smoothing_alpha,
            )
        else:
            teacher_metrics = empty_teacher_metrics()
            verifier_metrics = empty_verifier_metrics()
            chunk_scores = []

        tensors = build_sample_tensors(
            chunks=chunks,
            scores=chunk_scores,
            response_length=len(response_ids),
            max_chunks=chunking_config.max_chunks,
        )
        diagnostics: dict[str, object] = {
            "omniopd_chunk_scores": chunk_scores,
            "omniopd_chunks": chunks,
            "omniopd_chunk_priors": student_priors,
            "omniopd_token_entropies": token_entropies,
            "omniopd_teacher_metrics": teacher_metrics,
            "omniopd_verifier_metrics": verifier_metrics,
            "unsupported_prefill_count": selected_count - len(chunks),
            "audited_chunk_count": len(chunks),
            "chunk_budget_insufficient": len(chunks) < chunking_config.max_chunks,
        }
        return {"tensors": tensors, "diagnostics": diagnostics}

    def validate_agent_context(
        self,
        agent_name: str | None,
        response_mask: list[int],
        assistant_turn_spans: object,
        message_snapshots: object,
        response_role_mask: object,
    ) -> None:
        agent_context = self.omniopd_config.agent_context
        mode = str(agent_context.mode)
        allowed_agent_names = list(agent_context.allowed_agent_names)
        effective_agent_name = agent_name or "single_turn_agent"
        if effective_agent_name not in allowed_agent_names:
            raise ValueError(f"omniopd_chunk does not allow agent_name={effective_agent_name!r}")
        if effective_agent_name == "tool_agent" and mode != "message_spans":
            raise ValueError("omniopd_chunk tool_agent requires agent_context.mode=message_spans")
        if bool(assistant_turn_spans) != bool(message_snapshots):
            raise ValueError("omniopd assistant_turn_spans and message_snapshots must be captured together")
        has_message_span_context = bool(assistant_turn_spans) and bool(message_snapshots)
        if mode != "message_spans":
            if has_message_span_context or response_role_mask is not None:
                raise ValueError("omniopd_chunk received message-span context but agent_context.mode=single_turn")
            if not has_contiguous_generated_response(response_mask):
                raise ValueError(
                    "omniopd_chunk single_turn mode requires contiguous generated responses; "
                    "use agent_context.mode=message_spans for multi-turn rollouts"
                )
            return
        if has_message_span_context:
            if response_role_mask is None:
                raise ValueError("omniopd_chunk message_spans requires response_role_mask with captured spans")
            return
        # Only genuine single-turn rows may fall back to single-turn prefix building.
        # Multi-turn agents must always capture spans, even when the trimmed response
        # happens to be fully generated (e.g. a single assistant turn with no tool calls).
        if effective_agent_name != "single_turn_agent":
            raise ValueError(
                f"omniopd_chunk message_spans requires captured prefix spans for agent_name={effective_agent_name!r}"
            )
        if not has_contiguous_generated_response(response_mask):
            raise ValueError("omniopd_chunk message_spans requires captured prefix spans")

    def build_audit_mask(
        self,
        response_mask: list[int],
        response_role_mask: object,
        agent_context: Mapping[str, object],
    ) -> list[int]:
        mode = str(agent_context["mode"])
        if mode != "message_spans" or response_role_mask is None:
            return list(response_mask)
        roles = list(response_role_mask)
        # The captured role mask is full response-length, but the response row is
        # trimmed to the last generated (mask=1) token. Trailing trimmed tokens are
        # always non-audited (mask=0 beyond the last assistant token), so truncating
        # the role mask to the trimmed length is lossless. A role mask shorter than
        # the trimmed response is a genuine capture error and still fails closed.
        if len(roles) < len(response_mask):
            raise ValueError("omniopd response_role_mask is shorter than response_mask")
        if len(roles) > len(response_mask):
            roles = roles[: len(response_mask)]
        audit_roles = set(agent_context["audit_token_roles"])
        return [int(mask_value and role in audit_roles) for mask_value, role in zip(response_mask, roles, strict=True)]
