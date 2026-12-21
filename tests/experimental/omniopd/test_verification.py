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
import importlib.util
import types
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.experimental.omniopd.teacher_metrics import validate_teacher_continuation_batch
from verl.experimental.omniopd.teacher_prefix import OmniOPDTeacherPrefixContext
from verl.experimental.omniopd.teacher_provider import (
    OmniOPDTeacherContinuationProvider,
    OmniOPDTeacherContinuationRequest,
    gather_teacher_tasks,
)
from verl.experimental.omniopd.verification import (
    OmniOPDScoringInput,
    OmniOPDVerifier,
    OmniOPDVerifierMetrics,
    OmniOPDVerifierResult,
    call_omniopd_verifier,
    load_omniopd_verifier,
    verify_omniopd_chunks,
)


class SimpleTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


def make_chunk(chunk_id: int) -> OmniOPDChunk:
    return {
        "chunk_id": chunk_id,
        "start_token": chunk_id,
        "end_token": chunk_id + 1,
        "text": f"chunk {chunk_id}",
        "reason": "high_entropy",
    }


def make_scoring_input(chunk_id: int = 0, teacher_rollout_count: int = 2) -> OmniOPDScoringInput:
    return {
        "data_source": "unit",
        "raw_prompt": [],
        "tokenizer": SimpleTokenizer(),
        "prompt_ids": [1, 2],
        "response_ids": [3, 4],
        "response_mask": [1, 1],
        "response_text": "answer",
        "chunk": make_chunk(chunk_id),
        "teacher_texts": ["teacher a", "teacher b"],
        "teacher_rollout_count": teacher_rollout_count,
        "extra_info": {"row": 1},
        "agent_name": None,
        "teacher_routing_key": None,
    }


def load_generic_verifier_module() -> types.ModuleType:
    module_path = Path(__file__).resolve().parents[3] / "examples/on_policy_distillation_trainer/omniopd_verifier.py"
    module_spec = importlib.util.spec_from_file_location("generic_omniopd_verifier", module_path)
    assert module_spec is not None
    assert module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


async def run_verification(
    verifier: OmniOPDVerifier,
    chunks: list[OmniOPDChunk],
    teacher_texts_by_chunk: list[list[str]],
    teacher_rollout_count: int = 2,
) -> tuple[list[OmniOPDVerifierResult], OmniOPDVerifierMetrics]:
    return await verify_omniopd_chunks(
        verifier=verifier,
        verifier_kwargs={"threshold": 0.5},
        verifier_timeout=1.0,
        verifier_max_attempts=2,
        verifier_retry_delay=0.0,
        data_source="unit",
        raw_prompt=[],
        extra_info={"row": 1},
        agent_name=None,
        teacher_routing_key=None,
        tokenizer=SimpleTokenizer(),
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        response_mask=[1, 1],
        response_text="answer",
        chunks=chunks,
        teacher_texts_by_chunk=teacher_texts_by_chunk,
        teacher_rollout_count=teacher_rollout_count,
    )


def test_load_omniopd_verifier_rejects_non_callable(tmp_path: Path) -> None:
    verifier_file = tmp_path / "verifier_module.py"
    verifier_file.write_text(
        "async def sample_verifier(scoring_input, verifier_kwargs):\n"
        "    return {'phi_values': [1.0], 'reason': 'ok'}\n"
        "\n"
        "not_callable = 1\n"
    )

    loaded_verifier = load_omniopd_verifier(str(verifier_file), "sample_verifier")
    assert callable(loaded_verifier)
    with pytest.raises(TypeError, match="omniopd verifier 'not_callable' is not callable"):
        load_omniopd_verifier(str(verifier_file), "not_callable")


def test_call_omniopd_verifier_retries_connection_errors() -> None:
    async def run_test() -> None:
        attempts: list[int] = []

        async def flaky_verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            attempts.append(scoring_input["chunk"]["chunk_id"])
            if len(attempts) == 1:
                raise ConnectionError("try again")
            return {"phi_values": [1.0, 0.0], "reason": "retried"}

        result, metrics = await call_omniopd_verifier(
            verifier=flaky_verifier,
            scoring_input=make_scoring_input(),
            verifier_kwargs={},
            timeout=1.0,
            max_attempts=2,
            retry_delay=0.0,
        )

        assert result == {"phi_values": [1.0, 0.0], "reason": "retried"}
        assert attempts == [0, 0]
        assert metrics["request_count"] == 2
        assert metrics["retry_count"] == 1
        assert metrics["timeout_count"] == 0
        assert metrics["failure_count"] == 0
        assert len(metrics["latency_seconds"]) == 2

    asyncio.run(run_test())


def test_call_omniopd_verifier_validates_retry_settings() -> None:
    async def run_test() -> None:
        async def verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            return {"phi_values": [1.0], "reason": "ok"}

        with pytest.raises(ValueError, match="verifier_timeout must be greater than 0"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, 0.0, 1, 0.0)
        with pytest.raises(ValueError, match="verifier_timeout must be greater than 0"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, float("inf"), 1, 0.0)
        with pytest.raises(ValueError, match="verifier_max_attempts must be greater than 0"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, 1.0, 0, 0.0)
        with pytest.raises(ValueError, match="verifier_retry_delay must be non-negative"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, 1.0, 1, -0.1)
        with pytest.raises(ValueError, match="verifier_retry_delay must be non-negative"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, 1.0, 1, float("nan"))
        with pytest.raises(ValueError, match="verifier_retry_delay must be non-negative"):
            await call_omniopd_verifier(verifier, make_scoring_input(), {}, 1.0, 1, float("inf"))

    asyncio.run(run_test())


def test_verify_omniopd_chunks_runs_chunk_calls_concurrently_and_preserves_order() -> None:
    async def run_test() -> None:
        chunks = [make_chunk(0), make_chunk(1)]
        ready_count = 0
        ready_event = asyncio.Event()
        release_event = asyncio.Event()

        async def verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            nonlocal ready_count
            ready_count += 1
            if ready_count == len(chunks):
                ready_event.set()
            await release_event.wait()
            chunk_id = scoring_input["chunk"]["chunk_id"]
            return {"phi_values": [float(chunk_id), 1.0], "reason": f"chunk-{chunk_id}"}

        verification_task = asyncio.create_task(run_verification(verifier, chunks, [["a", "b"], ["c", "d"]]))
        await asyncio.wait_for(ready_event.wait(), timeout=1.0)
        release_event.set()
        results, metrics = await verification_task

        assert results == [
            {"phi_values": [0.0, 1.0], "reason": "chunk-0"},
            {"phi_values": [1.0, 1.0], "reason": "chunk-1"},
        ]
        assert metrics["request_count"] == 2
        assert metrics["retry_count"] == 0
        assert metrics["timeout_count"] == 0
        assert metrics["failure_count"] == 0
        assert len(metrics["latency_seconds"]) == 2

    asyncio.run(run_test())


def test_verify_omniopd_chunks_validates_alignment_and_phi_values() -> None:
    async def run_test() -> None:
        async def valid_verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            return {"phi_values": [1.0], "reason": "ok"}

        async def bad_range_verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            return {"phi_values": [1.5], "reason": "bad"}

        async def bad_finite_verifier(
            scoring_input: OmniOPDScoringInput, verifier_kwargs: Mapping[str, object]
        ) -> OmniOPDVerifierResult:
            return {"phi_values": [float("nan")], "reason": "bad"}

        with pytest.raises(ValueError, match="chunks and teacher_texts_by_chunk must have the same length"):
            await run_verification(valid_verifier, [make_chunk(0)], [], teacher_rollout_count=1)
        with pytest.raises(ValueError, match="teacher_rollout_count must be greater than 0"):
            await run_verification(valid_verifier, [make_chunk(0)], [[]], teacher_rollout_count=0)
        with pytest.raises(ValueError, match="teacher_texts length must equal teacher_rollout_count"):
            await run_verification(valid_verifier, [make_chunk(0)], [["a"]], teacher_rollout_count=2)
        with pytest.raises(ValueError, match="verifier phi_values length must equal teacher_rollout_count"):
            await run_verification(valid_verifier, [make_chunk(0)], [["a", "b"]], teacher_rollout_count=2)
        with pytest.raises(ValueError, match="verifier phi_values must be in"):
            await run_verification(bad_range_verifier, [make_chunk(0)], [["a"]], teacher_rollout_count=1)
        with pytest.raises(ValueError, match="verifier phi_values must be in"):
            await run_verification(bad_finite_verifier, [make_chunk(0)], [["a"]], teacher_rollout_count=1)

    asyncio.run(run_test())


def test_generic_verifier_semantic_metrics_are_bounded() -> None:
    generic_verifier = load_generic_verifier_module()

    async def run_test() -> None:
        scoring_input = make_scoring_input()
        scoring_input["chunk"]["text"] = "the cat sat"
        scoring_input["teacher_texts"] = ["the cat sat", "the cat sat on mat"]

        default_result = await generic_verifier.verify_omniopd_chunk(scoring_input, {})
        rouge_result = await generic_verifier.verify_omniopd_chunk(
            scoring_input,
            {"semantic_metric": "rouge1_unigram_overlap"},
        )

        assert default_result["reason"] == "normalized_edit_distance"
        assert default_result["phi_values"][0] == 1.0
        assert all(0.0 <= phi_value <= 1.0 for phi_value in default_result["phi_values"])
        assert rouge_result["reason"] == "rouge1_unigram_overlap"
        assert rouge_result["phi_values"] == [1.0, pytest.approx(0.75)]
        assert all(0.0 <= phi_value <= 1.0 for phi_value in rouge_result["phi_values"])

    asyncio.run(run_test())


def test_generic_verifier_rejects_empty_inputs_and_unit_test_exact_match_metrics() -> None:
    generic_verifier = load_generic_verifier_module()

    async def run_test() -> None:
        scoring_input = make_scoring_input()
        scoring_input["chunk"]["text"] = "chunk"
        scoring_input["teacher_texts"] = []
        with pytest.raises(ValueError, match="teacher_texts must not be empty"):
            await generic_verifier.verify_omniopd_chunk(scoring_input, {})

        scoring_input["teacher_texts"] = ["teacher"]
        scoring_input["chunk"]["text"] = " "
        with pytest.raises(ValueError, match="chunk text must not be empty"):
            await generic_verifier.verify_omniopd_chunk(scoring_input, {})

        scoring_input["chunk"]["text"] = "chunk"
        for semantic_metric in ("exact_match", "casefold_exact_match", "unknown"):
            with pytest.raises(ValueError, match=f"unsupported omniopd semantic_metric: {semantic_metric}"):
                await generic_verifier.verify_omniopd_chunk(scoring_input, {"semantic_metric": semantic_metric})

    asyncio.run(run_test())


def test_generic_verifier_edit_distance_and_rouge_helpers() -> None:
    generic_verifier = load_generic_verifier_module()

    assert generic_verifier.compute_normalized_edit_distance_similarity("kitten", "sitting") == pytest.approx(4 / 7)
    assert generic_verifier.compute_normalized_edit_distance_similarity("", "") == 1.0
    assert generic_verifier.compute_normalized_edit_distance_similarity("", "x") == 0.0
    assert generic_verifier.compute_rouge1_unigram_overlap("a a b", "a b b") == pytest.approx(2 / 3)
    assert generic_verifier.compute_rouge1_unigram_overlap("", "") == 1.0
    assert generic_verifier.compute_rouge1_unigram_overlap("", "x") == 0.0
    with pytest.raises(TypeError, match="normalized edit distance inputs must be str"):
        generic_verifier.compute_normalized_edit_distance_similarity(1, "x")
    with pytest.raises(TypeError, match="rouge1 inputs must be str"):
        generic_verifier.compute_rouge1_unigram_overlap("x", 1)


MockTeacher = tuple[OmniOPDTeacherContinuationProvider, AsyncMock]


def make_anthropic_teacher(monkeypatch: pytest.MonkeyPatch, max_concurrency: int) -> MockTeacher:
    anthropic = pytest.importorskip("anthropic")
    from examples.on_policy_distillation_trainer.anthropic_teacher_provider import AnthropicTeacherContinuationProvider

    usage = types.SimpleNamespace(
        input_tokens=7, output_tokens=2, cache_read_input_tokens=5, cache_creation_input_tokens=3
    )
    create = AsyncMock(return_value=types.SimpleNamespace(content=[], stop_reason="end_turn", usage=usage))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with patch.object(anthropic, "AsyncAnthropic") as client:
        client.return_value.messages.create = create
        return AnthropicTeacherContinuationProvider("offline", max_concurrency), create


@pytest.fixture
def anthropic_teacher(monkeypatch: pytest.MonkeyPatch) -> MockTeacher:
    return make_anthropic_teacher(monkeypatch, 1)


def anthropic_request(
    *history: Mapping[str, object], tools: tuple[Mapping[str, object], ...] = (), prefill: str = ""
) -> OmniOPDTeacherContinuationRequest:
    messages: list[Mapping[str, object]] = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": " question "},
        *history,
    ]
    if prefill:
        messages.append({"role": "assistant", "content": prefill})
    context = OmniOPDTeacherPrefixContext(
        chunk=make_chunk(0),
        raw_prompt=(),
        response_prefix_ids=(),
        messages=tuple(messages),
        partial_assistant_text=prefill,
        tool_schemas=tools,
    )
    return OmniOPDTeacherContinuationRequest(
        route_key=None,
        teacher_route=None,
        prefix_contexts=(context,),
        rollout_count=1,
        max_tokens=8,
        temperature=0.5,
        top_p=1.0,
        ignore_eos=False,
        require_exact_length=False,
        request_timeout=1.0,
        max_attempts=3,
        retry_delay=0.0,
        multi_modal_data=None,
        mm_processor_kwargs=None,
    )


def tool_call(call_id: str | None = None, arguments: object = "{}") -> dict[str, object]:
    call: dict[str, object] = {"type": "function", "function": {"name": "lookup", "arguments": arguments}}
    if call_id is not None:
        call["id"] = call_id
    return call


@pytest.mark.asyncio
async def test_anthropic_parallel_tools_and_cached_result(anthropic_teacher: MockTeacher) -> None:
    teacher, create = anthropic_teacher
    parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    schema = {"type": "function", "function": {"name": "lookup", "description": "Find n", "parameters": parameters}}
    calls = [tool_call("a", {"n": 1}), tool_call("b", '{"n":2}'), tool_call(), tool_call()]
    request = anthropic_request(
        {"role": "assistant", "content": "Checking ", "tool_calls": calls},
        {"role": "tool", "content": "two", "tool_call_id": "b"},
        {"role": "tool", "content": "one", "tool_call_id": "a"},
        {"role": "tool", "content": "three"},
        {"role": "tool", "content": "four"},
        tools=(schema,),
    )
    create.return_value.stop_reason = "max_tokens"
    create.return_value.content = [types.SimpleNamespace(type="text", text=part) for part in ("the ", "answer")]
    assert (await teacher.generate_batch(request))["texts"] == [["the answer"]]
    await teacher.generate_batch(request)
    assert create.await_args_list[0] == create.await_args_list[1]
    payload = create.await_args_list[0].kwargs
    assert payload["tools"] == [{"name": "lookup", "description": "Find n", "input_schema": parameters}]
    user, assistant, results = payload["messages"]
    assert user == {"role": "user", "content": " question "}
    assert assistant["role"] == "assistant"
    assert assistant["content"][:3] == [
        {"type": "text", "text": "Checking "},
        {"type": "tool_use", "id": "a", "name": "lookup", "input": {"n": 1}},
        {"type": "tool_use", "id": "b", "name": "lookup", "input": {"n": 2}},
    ]
    first, second = (block["id"] for block in assistant["content"][3:])
    assert first and second and first != second
    assert results == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "two"},
            {"type": "tool_result", "tool_use_id": "a", "content": "one"},
            {"type": "tool_result", "tool_use_id": first, "content": "three"},
            {"type": "tool_result", "tool_use_id": second, "content": "four", "cache_control": {"type": "ephemeral"}},
        ],
    }


@pytest.mark.asyncio
async def test_anthropic_marks_omitted_results_without_disclosing_outputs(anthropic_teacher: MockTeacher) -> None:
    teacher, create = anthropic_teacher
    request = anthropic_request(
        {"role": "assistant", "content": "Checking", "tool_calls": [tool_call("a", '{"n":1}'), tool_call()]},
        prefill="next",
    )
    context = replace(
        request.prefix_contexts[0],
        include_tool_results=False,
        tool_result_messages=({"role": "tool", "tool_call_id": "a", "content": "private output"},),
    )
    await teacher.generate_batch(replace(request, prefix_contexts=(context,)))
    payload = create.await_args_list[0].kwargs
    assert "private output" not in str(payload)
    user, assistant, results, prefill = payload["messages"]
    assert user == {"role": "user", "content": " question "}
    anonymous_id = assistant["content"][2]["id"]
    assert assistant == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking"},
            {"type": "tool_use", "id": "a", "name": "lookup", "input": {"n": 1}},
            {"type": "tool_use", "id": anonymous_id, "name": "lookup", "input": {}},
        ],
    }
    assert results == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": "[Tool result omitted by configuration]"}
            for call_id in ("a", anonymous_id)
        ],
    }
    assert prefill == {
        "role": "assistant",
        "content": [{"type": "text", "text": "next", "cache_control": {"type": "ephemeral"}}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("calls", "result_ids", "error"),
    [
        ([tool_call("a"), tool_call("a")], [], "duplicate tool call"),
        ([tool_call("a"), tool_call("b")], ["a", "a"], "duplicate"),
        ([tool_call("a")], ["a", "a"], "duplicate"),
        ([tool_call("a")], [None], "mismatched"),
        ([tool_call()], ["x"], "mismatched"),
        ([tool_call("a")], ["x"], "mismatched"),
        ([tool_call()], [], "missing tool result"),
        ([tool_call(arguments="[]")], [None], "JSON object"),
        ([tool_call(arguments="invalid")], [None], "JSON object"),
    ],
)
async def test_anthropic_rejects_invalid_history(
    anthropic_teacher: MockTeacher, calls: list[dict[str, object]], result_ids: list[str | None], error: str
) -> None:
    teacher, create = anthropic_teacher
    request = anthropic_request(
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": result_id, "content": "x"} for result_id in result_ids),
        prefill="next",
    )
    with pytest.raises(ValueError, match=error):
        await teacher.generate_batch(request)
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_anthropic_preserves_text_and_counts_empty_end_turn_once(anthropic_teacher: MockTeacher) -> None:
    teacher, create = anthropic_teacher
    request = anthropic_request({"role": "user", "content": " next "}, prefill="  answer")
    batch = await teacher.generate_batch(request)
    create.assert_awaited_once()
    payload = create.await_args_list[0].kwargs
    assert "tools" not in payload
    assert payload["system"] == "instructions"
    assert payload["extra_body"] == {"temperature": 0.5}
    assert payload["extra_headers"] == {"anthropic-version": "2023-06-01"}
    assert payload["messages"] == [
        {"role": "user", "content": " question \n next "},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "  answer", "cache_control": {"type": "ephemeral"}}],
        },
    ]
    texts, metrics = validate_teacher_continuation_batch(request, batch)
    assert texts == [[""]]
    assert metrics["empty_continuation_count"] == 1
    assert metrics["retry_count"] == 0
    assert metrics["prefix_token_lengths"] == [15]
    assert metrics["generated_token_count"] == 2


@pytest.mark.asyncio
async def test_anthropic_rejects_trailing_prefill_whitespace_before_request(anthropic_teacher: MockTeacher) -> None:
    teacher, create = anthropic_teacher
    for prefix in ("answer ", "answer\n", "\t"):
        with pytest.raises(ValueError, match="trailing whitespace.*chunk boundary"):
            await teacher.generate_batch(anthropic_request(prefill=prefix))
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "block_type", "text"),
    [
        ("tool_use", "tool_use", ""),
        ("refusal", "text", "no"),
        ("error", "text", ""),
        ("max_tokens", "text", " "),
        ("stop_sequence", "text", ""),
        ("end_turn", "tool_use", ""),
    ],
)
async def test_anthropic_rejects_noncontinuations(
    anthropic_teacher: MockTeacher, reason: str, block_type: str, text: str
) -> None:
    teacher, create = anthropic_teacher
    create.return_value.stop_reason = reason
    create.return_value.content = [types.SimpleNamespace(type=block_type, text=text)]
    with pytest.raises(ValueError, match="stop reason|without natural end_turn|text-only"):
        await teacher.generate_batch(anthropic_request())
    create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("chunks", "successful_calls"), [(1, 1), (2, 0)])
async def test_anthropic_stops_queued_rollouts_after_invalid_response(
    anthropic_teacher: MockTeacher, chunks: int, successful_calls: int
) -> None:
    teacher, create = anthropic_teacher
    request = anthropic_request()
    request = replace(request, prefix_contexts=request.prefix_contexts * chunks, rollout_count=4)
    create.side_effect = [create.return_value] * successful_calls + [types.SimpleNamespace(stop_reason="refusal")]
    with pytest.raises(ValueError, match="stop reason.*refusal"):
        await teacher.generate_batch(request)
    assert create.await_count == successful_calls + 1


@pytest.mark.asyncio
async def test_anthropic_stops_queued_requests_from_other_rows(anthropic_teacher: MockTeacher) -> None:
    teacher, create = anthropic_teacher
    failed = asyncio.Event()
    request = replace(anthropic_request(), batch_failed=failed)
    create.side_effect = [types.SimpleNamespace(stop_reason="refusal"), create.return_value]
    results = await asyncio.gather(
        teacher.generate_batch(request), teacher.generate_batch(request), return_exceptions=True
    )
    assert isinstance(results[0], ValueError)
    assert isinstance(results[1], asyncio.CancelledError)
    assert failed.is_set()
    create.assert_awaited_once()
    await teacher.generate_batch(anthropic_request())
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_refusal_survives_cross_row_cancellation_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    teacher, create = make_anthropic_teacher(monkeypatch, 2)
    failed = asyncio.Event()
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    cleaned = asyncio.Event()
    request = anthropic_request()
    request = replace(request, prefix_contexts=request.prefix_contexts * 2, batch_failed=failed, rollout_count=2)

    async def respond(**kwargs: object) -> types.SimpleNamespace:
        if create.await_count == 1:
            await started.wait()
            return types.SimpleNamespace(stop_reason="refusal")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            cleaned.set()
        return create.return_value

    create.side_effect = respond
    rows = [asyncio.create_task(teacher.generate_batch(request)) for row in range(2)]
    batch = asyncio.create_task(gather_teacher_tasks(rows, failed))
    try:
        await asyncio.wait_for(cleaning.wait(), timeout=2)
        await asyncio.wait_for(asyncio.wait([rows[1]]), timeout=2)
        assert not batch.done()
    finally:
        release.set()
    with pytest.raises(ValueError, match="stop reason.*refusal"):
        await asyncio.wait_for(batch, timeout=2)
    assert cleaned.is_set() and all(row.done() for row in rows)
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_anthropic_cancels_and_drains_parallel_rollouts_after_primer(monkeypatch: pytest.MonkeyPatch) -> None:
    teacher, create = make_anthropic_teacher(monkeypatch, 2)
    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    release = asyncio.Event()

    async def respond(**kwargs: object) -> types.SimpleNamespace:
        if create.await_count == 1:
            await asyncio.sleep(0)
            assert create.await_count == 1
            return create.return_value
        if create.await_count == 2:
            await sibling_started.wait()
            raise RuntimeError("request failed")
        sibling_started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            sibling_cancelled.set()
            raise
        return create.return_value

    create.side_effect = respond
    try:
        with pytest.raises(RuntimeError, match="request failed"):
            await teacher.generate_batch(replace(anthropic_request(), rollout_count=4))
        assert sibling_cancelled.is_set()
        assert create.await_count == 3
    finally:
        release.set()
