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

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.experimental.omniopd import rollout


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in token_ids)


class FakeTeacherRolloutManager:
    def __init__(self):
        self.calls = []

    async def generate_rollouts_for_prefixes(self, **kwargs):
        self.calls.append(kwargs)
        chunk_count = len(kwargs["chunks"])
        rollout_count = kwargs["rollout_count"]
        texts = [
            [f"teacher-{chunk_index}-{rollout_index}" for rollout_index in range(rollout_count)]
            for chunk_index in range(chunk_count)
        ]
        metrics = {
            "request_count": chunk_count * rollout_count,
            "retry_count": 1,
            "timeout_count": 0,
            "failure_count": 0,
            "empty_continuation_count": 0,
            "generated_token_count": chunk_count * rollout_count * kwargs["max_tokens"],
            "generated_token_count_is_measured": True,
            "projected_generated_token_count": chunk_count * rollout_count * kwargs["max_tokens"],
            "max_tokens_enforced": True,
            "latency_seconds": [0.25],
            "prefix_token_lengths": [3, 5],
            "usage": {},
        }
        return texts, metrics


def make_config(agent_context=None):
    default_agent_context = {
        "mode": "single_turn",
        "allowed_agent_names": ["single_turn_agent"],
        "include_tool_results": True,
        "require_prefix_spans": False,
        "audit_token_roles": ["assistant_text"],
        "max_prefix_messages": 64,
        "tool_schema_policy": "none",
        "include_multimodal_context": False,
    }
    agent_context = {**default_agent_context, **(agent_context or {})}
    return OmegaConf.create(
        {
            "distillation": {
                "teacher_key": "data_source",
                "omniopd": {
                    "agent_context": agent_context,
                    "chunking": {"max_chunks": 2, "token_count": 2},
                    "teacher_rollout": {
                        "rollouts_per_chunk": 2,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "ignore_eos": True,
                        "require_exact_length": True,
                    },
                    "verifier": {
                        "path": "tests.fake_verifier",
                        "name": "verify_omniopd_chunk",
                        "timeout": 1.0,
                        "max_attempts": 1,
                        "retry_delay": 0.0,
                        "kwargs": {"metric": "edit"},
                    },
                    "scoring": {"smoothing_alpha": 1.0},
                },
            }
        }
    )


@pytest.mark.asyncio
async def test_rollout_builder_constructs_verified_sample_tensors(monkeypatch):
    verifier_inputs = []

    async def verifier(scoring_input, verifier_kwargs):
        verifier_inputs.append((scoring_input, verifier_kwargs))
        return {"phi_values": [1.0, 0.0], "reason": "ok"}

    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: verifier)
    teacher_manager = FakeTeacherRolloutManager()
    builder = rollout.OmniOPDRolloutBuilder(make_config(), FakeTokenizer(), teacher_manager)

    result = await builder.build_sample(
        data_source="math",
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={"difficulty": "easy"},
        agent_name="single_turn_agent",
        teacher_routing_key="math",
        prompt_ids=[10, 11],
        response_ids=[1, 2, 3, 4],
        response_mask=[1, 1, 1, 1],
        student_log_probs=[-0.1, -0.2, -0.3, -0.4],
        token_entropies=[0.1, 0.9, 0.2, 0.8],
    )

    assert set(result["tensors"]) == {"omniopd_chunk_ids", "omniopd_chunk_targets", "omniopd_audited_mask"}
    assert result["tensors"]["omniopd_chunk_ids"].shape == (4,)
    assert result["tensors"]["omniopd_chunk_targets"].shape == (2,)
    assert result["tensors"]["omniopd_audited_mask"].sum().item() == 4
    assert len(verifier_inputs) == 2
    assert "student_priors" not in verifier_inputs[0][0]
    assert verifier_inputs[0][1] == {"metric": "edit"}
    assert teacher_manager.calls[0]["routing_key"] == "math"
    assert result["diagnostics"]["omniopd_teacher_metrics"]["request_count"] == 4
    assert len(result["diagnostics"]["omniopd_chunk_priors"]) == 2


@pytest.mark.asyncio
async def test_rollout_builder_rejects_tool_agent_without_message_spans(monkeypatch):
    async def verifier(scoring_input, verifier_kwargs):
        return {"phi_values": [1.0], "reason": "ok"}

    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: verifier)
    builder = rollout.OmniOPDRolloutBuilder(make_config(), FakeTokenizer(), FakeTeacherRolloutManager())

    with pytest.raises(ValueError, match="does not allow agent_name='tool_agent'"):
        await builder.build_sample(
            data_source="math",
            raw_prompt=[{"role": "user", "content": "solve"}],
            extra_info={},
            agent_name="tool_agent",
            teacher_routing_key="math",
            prompt_ids=[10],
            response_ids=[1, 2],
            response_mask=[1, 1],
            student_log_probs=[-0.1, -0.2],
            token_entropies=[0.1, 0.2],
        )


@pytest.mark.asyncio
async def test_rollout_builder_rejects_multi_turn_agent_missing_spans_with_contiguous_mask(monkeypatch):
    async def verifier(scoring_input, verifier_kwargs):
        return {"phi_values": [1.0], "reason": "ok"}

    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: verifier)
    builder = rollout.OmniOPDRolloutBuilder(
        make_config(
            {
                "mode": "message_spans",
                "allowed_agent_names": ["tool_agent"],
                "require_prefix_spans": True,
            }
        ),
        FakeTokenizer(),
        FakeTeacherRolloutManager(),
    )

    # A tool_agent turn with no tool calls yields a fully generated response mask;
    # missing span capture must still fail closed instead of falling back to the
    # single-turn prefix path.
    with pytest.raises(ValueError, match="requires captured prefix spans for agent_name='tool_agent'"):
        await builder.build_sample(
            data_source="math",
            raw_prompt=[{"role": "user", "content": "solve"}],
            extra_info={},
            agent_name="tool_agent",
            teacher_routing_key="math",
            prompt_ids=[10],
            response_ids=[1, 2, 3, 4],
            response_mask=[1, 1, 1, 1],
            student_log_probs=[-0.1, -0.2, -0.3, -0.4],
            token_entropies=[0.1, 0.9, 1.0, 0.8],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("include_results", [True, False])
async def test_rollout_builder_accepts_tool_agent_with_message_spans(
    monkeypatch: pytest.MonkeyPatch, include_results: bool
) -> None:
    verifier_inputs = []

    async def verifier(scoring_input, verifier_kwargs):
        verifier_inputs.append(scoring_input)
        return {"phi_values": [1.0, 0.0], "reason": "ok"}

    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: verifier)
    teacher_manager = FakeTeacherRolloutManager()
    builder = rollout.OmniOPDRolloutBuilder(
        make_config(
            {
                "mode": "message_spans",
                "allowed_agent_names": ["tool_agent"],
                "require_prefix_spans": True,
                "audit_token_roles": ["assistant_text"],
                "include_multimodal_context": False,
                "tool_schema_policy": "active",
                "include_tool_results": include_results,
            }
        ),
        FakeTokenizer(),
        teacher_manager,
    )

    result = await builder.build_sample(
        data_source="math",
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={},
        agent_name="tool_agent",
        teacher_routing_key="math",
        prompt_ids=[10],
        response_ids=[1, 2, 3, 4],
        response_mask=[1, 1, 0, 1],
        student_log_probs=[-0.1, -0.2, -0.3, -0.4],
        token_entropies=[0.1, 0.9, 1.0, 0.8],
        assistant_turn_spans=[{"start_token": 0, "end_token": 2, "role": "assistant_text"}],
        message_snapshots=[[{"role": "user", "content": "solve"}]],
        assistant_messages=[{"role": "assistant", "content": "1 2"}],
        tool_result_messages=[],
        active_tool_schemas=[{"type": "function", "function": {"name": "search"}}],
        response_role_mask=["assistant_text", "assistant_text", "tool_response", "assistant_tool_call"],
    )

    assert result["tensors"]["omniopd_audited_mask"].tolist() == [True, True, False, False]
    assert len(verifier_inputs) == 1
    assert verifier_inputs[0]["prefix_messages"][-1]["role"] == "user"
    assert verifier_inputs[0]["tool_schemas"] == ({"type": "function", "function": {"name": "search"}},)
    assert verifier_inputs[0]["chunk_role"] == "assistant_text"
    assert teacher_manager.calls[0]["agent_name"] == "tool_agent"
    assert teacher_manager.calls[0]["prefix_contexts"][0].assistant_turn_index == 0
    assert teacher_manager.calls[0]["prefix_contexts"][0].include_tool_results is include_results


@pytest.mark.asyncio
async def test_tool_only_row_keeps_reference_anchor_without_teacher_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: pytest.fail)
    teacher = FakeTeacherRolloutManager()
    config = make_config({"mode": "message_spans", "allowed_agent_names": ["tool_agent"], "require_prefix_spans": True})
    builder = rollout.OmniOPDRolloutBuilder(config, FakeTokenizer(), teacher)
    result = await builder.build_sample(
        data_source="math",
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={},
        agent_name="tool_agent",
        teacher_routing_key=None,
        prompt_ids=[10],
        response_ids=[1, 2],
        response_mask=[1, 1],
        student_log_probs=[-0.1, -0.2],
        token_entropies=[0.1, 0.9],
        assistant_turn_spans=[{"start_token": 0, "end_token": 2, "role": "assistant_tool_call"}],
        message_snapshots=[[{"role": "user", "content": "solve"}]],
        response_role_mask=["assistant_tool_call", "assistant_tool_call"],
    )
    assert teacher.calls == []
    assert result["tensors"]["omniopd_audited_mask"].tolist() == [False, False]
    assert result["tensors"]["omniopd_chunk_ids"].tolist() == [-1, -1]


@pytest.mark.asyncio
async def test_unsupported_prefill_keeps_original_chunk_under_kl(monkeypatch: pytest.MonkeyPatch) -> None:
    class WhitespaceTokenizer(FakeTokenizer):
        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(token) for token in token_ids)

    monkeypatch.setattr(rollout, "load_omniopd_verifier", lambda path, name: pytest.fail)
    teacher = FakeTeacherRolloutManager()
    monkeypatch.setattr(
        teacher, "continuation_provider", SimpleNamespace(requires_non_whitespace_prefill=True), raising=False
    )
    builder = rollout.OmniOPDRolloutBuilder(make_config(), WhitespaceTokenizer(), teacher)
    result = await builder.build_sample(
        data_source="math",
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={},
        agent_name="single_turn_agent",
        teacher_routing_key=None,
        prompt_ids=[10],
        response_ids=[32, 65, 66],
        response_mask=[1, 1, 1],
        student_log_probs=[-0.1, -0.2, -0.3],
        token_entropies=[0.1, 0.2, 0.9],
    )
    assert teacher.calls == []
    assert result["diagnostics"]["unsupported_prefill_count"] == 1
    assert not result["tensors"]["omniopd_audited_mask"].any()


def test_build_audit_mask_truncates_full_length_role_mask_to_trimmed_response():
    # The captured role mask is full response-length; the trainer trims the
    # response row to the last generated (mask=1) token. A trailing tool-response
    # token (mask=0) is dropped from the response, so the role mask is longer.
    builder = rollout.OmniOPDRolloutBuilder.__new__(rollout.OmniOPDRolloutBuilder)
    agent_context = {"mode": "message_spans", "audit_token_roles": ["assistant_text"]}
    trimmed_response_mask = [1, 1, 0, 0, 1]
    full_role_mask = [
        "assistant_text",
        "assistant_text",
        "tool_response",
        "tool_response",
        "assistant_text",
        "tool_response",
    ]
    audit_mask = builder.build_audit_mask(trimmed_response_mask, full_role_mask, agent_context)
    assert audit_mask == [1, 1, 0, 0, 1]


def test_build_audit_mask_rejects_role_mask_shorter_than_response():
    builder = rollout.OmniOPDRolloutBuilder.__new__(rollout.OmniOPDRolloutBuilder)
    agent_context = {"mode": "message_spans", "audit_token_roles": ["assistant_text"]}
    with pytest.raises(ValueError, match="shorter than response_mask"):
        builder.build_audit_mask([1, 1, 1], ["assistant_text", "assistant_text"], agent_context)
