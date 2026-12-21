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
from pathlib import Path

import pytest

from verl.experimental.omniopd.chunking import OmniOPDChunk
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
