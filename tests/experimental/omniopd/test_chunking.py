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

import pytest
import torch

from verl.experimental.omniopd.chunking import (
    OmniOPDChunk,
    build_sample_tensors,
    compute_bayesian_target,
    pick_audit_chunks,
    score_verified_chunks,
)
from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text


class SimpleTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


def test_prepare_omniopd_scoring_text_normalizes_line_endings_and_strips() -> None:
    assert prepare_omniopd_scoring_text(" \r\nalpha\rbeta\n ") == "alpha\nbeta"


def test_prepare_omniopd_scoring_text_rejects_non_string() -> None:
    with pytest.raises(TypeError, match="omniopd scoring text must be str"):
        prepare_omniopd_scoring_text(7)


def test_pick_audit_chunks_selects_high_entropy_non_overlapping_chunks() -> None:
    chunks = pick_audit_chunks(
        response_ids=[10, 11, 12, 13, 14, 15, 16, 17],
        response_mask=[1, 1, 1, 1, 0, 1, 1, 1],
        token_entropies=[0.1, 0.9, 0.2, 0.8, 0.0, 0.7, 0.6, 0.5],
        max_chunks=2,
        chunk_token_count=2,
        tokenizer=SimpleTokenizer(),
    )

    assert chunks == [
        {"chunk_id": 0, "start_token": 0, "end_token": 2, "text": "10 11", "reason": "high_entropy"},
        {"chunk_id": 1, "start_token": 2, "end_token": 4, "text": "12 13", "reason": "high_entropy"},
    ]


def test_pick_audit_chunks_skips_non_generated_mask_gaps() -> None:
    chunks = pick_audit_chunks(
        response_ids=[1, 2, 3, 4, 5],
        response_mask=[1, 0, 1, 1, 1],
        token_entropies=[0.9, 1.0, 0.8, 0.7, 0.6],
        max_chunks=1,
        chunk_token_count=2,
        tokenizer=SimpleTokenizer(),
    )

    assert chunks == [{"chunk_id": 0, "start_token": 2, "end_token": 4, "text": "3 4", "reason": "high_entropy"}]


def test_pick_audit_chunks_uses_full_budget_when_possible() -> None:
    chunks = pick_audit_chunks(
        response_ids=[1, 2, 3, 4, 5, 6],
        response_mask=[1, 1, 1, 1, 1, 1],
        token_entropies=[0.1, 0.1, 1.0, 0.1, 0.9, 0.1],
        max_chunks=3,
        chunk_token_count=2,
        tokenizer=SimpleTokenizer(),
    )

    assert [(chunk["start_token"], chunk["end_token"]) for chunk in chunks] == [(0, 2), (2, 4), (4, 6)]


def test_pick_audit_chunks_returns_empty_when_generated_spans_are_short() -> None:
    assert (
        pick_audit_chunks(
            response_ids=[1, 2, 3],
            response_mask=[1, 0, 1],
            token_entropies=[0.3, 0.0, 0.4],
            max_chunks=1,
            chunk_token_count=2,
            tokenizer=SimpleTokenizer(),
        )
        == []
    )


def test_pick_audit_chunks_validates_inputs() -> None:
    with pytest.raises(ValueError, match="response_ids and token_entropies must have the same length"):
        pick_audit_chunks([1], [1], [0.1, 0.2], 1, 1, SimpleTokenizer())
    with pytest.raises(ValueError, match="response_ids and response_mask must have the same length"):
        pick_audit_chunks([1], [1, 1], [0.1], 1, 1, SimpleTokenizer())
    with pytest.raises(ValueError, match="max_chunks must be greater than 0"):
        pick_audit_chunks([1], [1], [0.1], 0, 1, SimpleTokenizer())
    with pytest.raises(ValueError, match="chunk_token_count must be greater than 0"):
        pick_audit_chunks([1], [1], [0.1], 1, 0, SimpleTokenizer())
    with pytest.raises(ValueError, match="token_entropies must be finite"):
        pick_audit_chunks([1], [1], [float("nan")], 1, 1, SimpleTokenizer())
    with pytest.raises(ValueError, match="token_entropies must be finite"):
        pick_audit_chunks([1], [1], [float("inf")], 1, 1, SimpleTokenizer())
    with pytest.raises(ValueError, match="response_mask must contain at least one generated token"):
        pick_audit_chunks([1], [0], [0.1], 1, 1, SimpleTokenizer())


def test_compute_bayesian_target_matches_eq5() -> None:
    assert compute_bayesian_target(semantic_evidence=1.5, teacher_rollout_count=3, student_prior=0.25, alpha=2.0) == 0.4


@pytest.mark.parametrize(
    ("semantic_evidence", "teacher_rollout_count", "student_prior", "alpha", "message"),
    [
        (-0.1, 3, 0.5, 1.0, "semantic_evidence must be in"),
        (3.1, 3, 0.5, 1.0, "semantic_evidence must be in"),
        (float("nan"), 3, 0.5, 1.0, "semantic_evidence must be in"),
        (float("inf"), 3, 0.5, 1.0, "semantic_evidence must be in"),
        (0.0, 0, 0.5, 1.0, "teacher_rollout_count must be greater than 0"),
        (0.0, 3, 0.0, 1.0, "student_prior must be in"),
        (0.0, 3, 1.1, 1.0, "student_prior must be in"),
        (0.0, 3, float("nan"), 1.0, "student_prior must be in"),
        (0.0, 3, float("inf"), 1.0, "student_prior must be in"),
        (0.0, 3, 0.5, 0.0, "alpha must be greater than 0"),
        (0.0, 3, 0.5, float("nan"), "alpha must be greater than 0"),
        (0.0, 3, 0.5, float("inf"), "alpha must be greater than 0"),
    ],
)
def test_compute_bayesian_target_validates_inputs(
    semantic_evidence: float,
    teacher_rollout_count: int,
    student_prior: float,
    alpha: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_bayesian_target(semantic_evidence, teacher_rollout_count, student_prior, alpha)


def test_score_verified_chunks_computes_eq3_and_eq5() -> None:
    scores = score_verified_chunks(
        verifier_results=[
            {"phi_values": [1.0, 0.5, 0.0], "reason": "partial"},
            {"phi_values": [0.0, 1.0, 1.0], "reason": "strong"},
        ],
        student_priors=[0.25, 0.5],
        teacher_rollout_count=3,
        alpha=2.0,
    )

    assert scores == [
        {"target": 0.4, "semantic_evidence": 1.5, "reason": "partial"},
        {"target": 0.6, "semantic_evidence": 2.0, "reason": "strong"},
    ]


def test_score_verified_chunks_validates_verifier_alignment_and_range() -> None:
    with pytest.raises(ValueError, match="verifier_results and student_priors must have the same length"):
        score_verified_chunks([{"phi_values": [1.0], "reason": "ok"}], [], 1, 1.0)
    with pytest.raises(ValueError, match="verifier phi_values length must equal teacher_rollout_count"):
        score_verified_chunks([{"phi_values": [1.0], "reason": "ok"}], [0.5], 2, 1.0)
    with pytest.raises(ValueError, match="verifier phi_values must be in"):
        score_verified_chunks([{"phi_values": [1.2], "reason": "bad"}], [0.5], 1, 1.0)
    with pytest.raises(ValueError, match="verifier phi_values must be in"):
        score_verified_chunks([{"phi_values": [float("nan")], "reason": "bad"}], [0.5], 1, 1.0)
    with pytest.raises(ValueError, match="verifier phi_values must be in"):
        score_verified_chunks([{"phi_values": [float("inf")], "reason": "bad"}], [0.5], 1, 1.0)


def test_build_sample_tensors_creates_response_shaped_payload() -> None:
    chunks: list[OmniOPDChunk] = [
        {"chunk_id": 0, "start_token": 1, "end_token": 3, "text": "a", "reason": "high_entropy"},
        {"chunk_id": 1, "start_token": 4, "end_token": 6, "text": "b", "reason": "entropy_tie"},
    ]
    tensors = build_sample_tensors(
        chunks=chunks,
        scores=[
            {"target": 0.25, "semantic_evidence": 0.5, "reason": "a"},
            {"target": 0.75, "semantic_evidence": 1.5, "reason": "b"},
        ],
        response_length=7,
        max_chunks=3,
    )

    assert torch.equal(
        tensors["omniopd_chunk_ids"],
        torch.tensor([-1, 0, 0, -1, 1, 1, -1], dtype=torch.int64),
    )
    assert torch.allclose(tensors["omniopd_chunk_targets"], torch.tensor([0.25, 0.75, 0.0], dtype=torch.float32))
    assert torch.equal(
        tensors["omniopd_audited_mask"],
        torch.tensor([False, True, True, False, True, True, False]),
    )


def test_build_sample_tensors_validates_shapes_and_ids() -> None:
    chunk: OmniOPDChunk = {
        "chunk_id": 1,
        "start_token": 0,
        "end_token": 1,
        "text": "a",
        "reason": "high_entropy",
    }
    score = {"target": 0.5, "semantic_evidence": 1.0, "reason": "ok"}

    with pytest.raises(ValueError, match="chunks and scores must have the same length"):
        build_sample_tensors([chunk], [], 1, 1)
    with pytest.raises(ValueError, match="response_length must be greater than 0"):
        build_sample_tensors([chunk], [score], 0, 2)
    with pytest.raises(ValueError, match="max_chunks must be greater than 0"):
        build_sample_tensors([chunk], [score], 1, 0)
    with pytest.raises(ValueError, match="chunk_id exceeds max_chunks"):
        build_sample_tensors([chunk], [score], 1, 1)
    with pytest.raises(ValueError, match="chunk span is outside response length"):
        build_sample_tensors(
            [{"chunk_id": 0, "start_token": 0, "end_token": 2, "text": "a", "reason": "high_entropy"}],
            [score],
            1,
            1,
        )
