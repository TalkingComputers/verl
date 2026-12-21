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

import math
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text

if TYPE_CHECKING:
    from verl.experimental.omniopd.verification import OmniOPDVerifierResult


class OmniOPDChunk(TypedDict):
    chunk_id: int
    start_token: int
    end_token: int
    text: str
    reason: Literal["high_entropy", "entropy_tie"]


class OmniOPDChunkScore(TypedDict):
    target: float
    semantic_evidence: float
    reason: str


class OmniOPDSampleTensors(TypedDict):
    omniopd_chunk_ids: torch.Tensor
    omniopd_chunk_targets: torch.Tensor
    omniopd_audited_mask: torch.Tensor


GeneratedSpan = tuple[int, int]
AcceptedWindow = tuple[int, int, Literal["high_entropy", "entropy_tie"]]


def pick_audit_chunks(
    response_ids: list[int],
    response_mask: list[int],
    token_entropies: list[float],
    max_chunks: int,
    chunk_token_count: int,
    tokenizer: PreTrainedTokenizerBase,
) -> list[OmniOPDChunk]:
    validate_chunk_inputs(response_ids, response_mask, token_entropies, max_chunks, chunk_token_count)

    spans = collect_eligible_spans(response_mask, chunk_token_count)
    if not spans:
        return []

    target_chunk_count = min(max_chunks, count_available_windows(spans, [], chunk_token_count))
    accepted_windows: list[AcceptedWindow] = []
    anchors = [
        (index, token_entropies[index], span_start, span_end)
        for span_start, span_end in spans
        for index in range(span_start, span_end)
    ]
    anchors.sort(key=lambda anchor: (-anchor[1], anchor[0]))

    for anchor in anchors:
        if len(accepted_windows) >= target_chunk_count:
            break

        anchor_index = anchor[0]
        span_start = anchor[2]
        span_end = anchor[3]
        for window_start in shifted_starts(anchor_index, span_start, span_end, chunk_token_count):
            window_end = window_start + chunk_token_count
            if not window_overlaps(window_start, window_end, accepted_windows) and preserves_chunk_budget(
                window_start,
                window_end,
                accepted_windows,
                spans,
                target_chunk_count,
                chunk_token_count,
            ):
                accepted_windows.append((window_start, window_end, "high_entropy"))
                break

    if len(accepted_windows) < target_chunk_count:
        fill_entropy_tie_windows(accepted_windows, spans, token_entropies, target_chunk_count, chunk_token_count)

    accepted_windows.sort(key=lambda window: window[0])
    chunks: list[OmniOPDChunk] = []
    for chunk_id, (start_token, end_token, reason) in enumerate(accepted_windows[:max_chunks]):
        decoded_text = tokenizer.decode(response_ids[start_token:end_token], skip_special_tokens=True)
        chunks.append(
            {
                "chunk_id": chunk_id,
                "start_token": start_token,
                "end_token": end_token,
                "text": prepare_omniopd_scoring_text(decoded_text),
                "reason": reason,
            }
        )

    return chunks


def compute_bayesian_target(
    semantic_evidence: float,
    teacher_rollout_count: int,
    student_prior: float,
    alpha: float,
) -> float:
    if teacher_rollout_count <= 0:
        raise ValueError("teacher_rollout_count must be greater than 0")
    if not math.isfinite(semantic_evidence) or semantic_evidence < 0.0 or semantic_evidence > teacher_rollout_count:
        raise ValueError("semantic_evidence must be in [0.0, teacher_rollout_count]")
    if not math.isfinite(student_prior) or student_prior <= 0.0 or student_prior > 1.0:
        raise ValueError("student_prior must be in (0.0, 1.0]")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be greater than 0")

    return (semantic_evidence + alpha * student_prior) / (teacher_rollout_count + alpha)


def score_verified_chunks(
    verifier_results: list[OmniOPDVerifierResult],
    student_priors: list[float],
    teacher_rollout_count: int,
    alpha: float,
) -> list[OmniOPDChunkScore]:
    if len(verifier_results) != len(student_priors):
        raise ValueError("verifier_results and student_priors must have the same length")

    scores: list[OmniOPDChunkScore] = []
    for verifier_result, student_prior in zip(verifier_results, student_priors, strict=True):
        phi_values = verifier_result["phi_values"]
        if len(phi_values) != teacher_rollout_count:
            raise ValueError("verifier phi_values length must equal teacher_rollout_count")
        if any(not math.isfinite(phi_value) or phi_value < 0.0 or phi_value > 1.0 for phi_value in phi_values):
            raise ValueError("verifier phi_values must be in [0.0, 1.0]")

        semantic_evidence = sum(phi_values)
        scores.append(
            {
                "target": compute_bayesian_target(semantic_evidence, teacher_rollout_count, student_prior, alpha),
                "semantic_evidence": semantic_evidence,
                "reason": verifier_result["reason"],
            }
        )

    return scores


def build_sample_tensors(
    chunks: list[OmniOPDChunk],
    scores: list[OmniOPDChunkScore],
    response_length: int,
    max_chunks: int,
) -> OmniOPDSampleTensors:
    if len(chunks) != len(scores):
        raise ValueError("chunks and scores must have the same length")
    if response_length <= 0:
        raise ValueError("response_length must be greater than 0")
    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than 0")

    chunk_ids = torch.full((response_length,), -1, dtype=torch.int64)
    chunk_targets = torch.zeros((max_chunks,), dtype=torch.float32)
    audited_mask = torch.zeros((response_length,), dtype=torch.bool)

    for chunk, score in zip(chunks, scores, strict=True):
        chunk_id = chunk["chunk_id"]
        start_token = chunk["start_token"]
        end_token = chunk["end_token"]
        if chunk_id < 0 or chunk_id >= max_chunks:
            raise ValueError("chunk_id exceeds max_chunks")
        if start_token < 0 or end_token > response_length or start_token >= end_token:
            raise ValueError("chunk span is outside response length")

        chunk_ids[start_token:end_token] = chunk_id
        chunk_targets[chunk_id] = score["target"]
        audited_mask[start_token:end_token] = True

    return {
        "omniopd_chunk_ids": chunk_ids,
        "omniopd_chunk_targets": chunk_targets,
        "omniopd_audited_mask": audited_mask,
    }


def validate_chunk_inputs(
    response_ids: list[int],
    response_mask: list[int],
    token_entropies: list[float],
    max_chunks: int,
    chunk_token_count: int,
) -> None:
    if len(response_ids) != len(token_entropies):
        raise ValueError("response_ids and token_entropies must have the same length")
    if len(response_ids) != len(response_mask):
        raise ValueError("response_ids and response_mask must have the same length")
    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than 0")
    if chunk_token_count <= 0:
        raise ValueError("chunk_token_count must be greater than 0")
    if any(not math.isfinite(token_entropy) for token_entropy in token_entropies):
        raise ValueError("token_entropies must be finite")
    if not any(response_mask):
        raise ValueError("response_mask must contain at least one generated token")


def collect_eligible_spans(response_mask: list[int], chunk_token_count: int) -> list[GeneratedSpan]:
    spans: list[GeneratedSpan] = []
    span_start: int | None = None
    for index, mask_value in enumerate(response_mask):
        if mask_value and span_start is None:
            span_start = index
        elif not mask_value and span_start is not None:
            if index - span_start >= chunk_token_count:
                spans.append((span_start, index))
            span_start = None

    if span_start is not None and len(response_mask) - span_start >= chunk_token_count:
        spans.append((span_start, len(response_mask)))

    return spans


def shifted_starts(anchor_index: int, span_start: int, span_end: int, chunk_token_count: int) -> list[int]:
    left_budget = anchor_index - span_start
    left_width = min(chunk_token_count // 2, left_budget)
    preferred_start = anchor_index - left_width
    if preferred_start + chunk_token_count > span_end:
        preferred_start = span_end - chunk_token_count
    if preferred_start < span_start:
        preferred_start = span_start

    first_start = max(span_start, anchor_index - chunk_token_count + 1)
    last_start = min(anchor_index, span_end - chunk_token_count)
    return sorted(range(first_start, last_start + 1), key=lambda start: (abs(start - preferred_start), start))


def window_overlaps(start_token: int, end_token: int, accepted_windows: list[AcceptedWindow]) -> bool:
    return any(start_token < window[1] and end_token > window[0] for window in accepted_windows)


def count_available_windows(
    spans: list[GeneratedSpan],
    accepted_windows: list[AcceptedWindow],
    chunk_token_count: int,
) -> int:
    available_count = 0
    sorted_windows = sorted(accepted_windows, key=lambda window: window[0])
    for span_start, span_end in spans:
        cursor = span_start
        for window in sorted_windows:
            window_start = window[0]
            window_end = window[1]
            if window_end <= span_start or window_start >= span_end:
                continue
            if cursor < window_start:
                available_count += (window_start - cursor) // chunk_token_count
            cursor = max(cursor, window_end)
        if cursor < span_end:
            available_count += (span_end - cursor) // chunk_token_count

    return available_count


def preserves_chunk_budget(
    start_token: int,
    end_token: int,
    accepted_windows: list[AcceptedWindow],
    spans: list[GeneratedSpan],
    target_chunk_count: int,
    chunk_token_count: int,
) -> bool:
    candidate_windows = [*accepted_windows, (start_token, end_token, "entropy_tie")]
    return (
        len(candidate_windows) + count_available_windows(spans, candidate_windows, chunk_token_count)
        >= target_chunk_count
    )


def fill_entropy_tie_windows(
    accepted_windows: list[AcceptedWindow],
    spans: list[GeneratedSpan],
    token_entropies: list[float],
    target_chunk_count: int,
    chunk_token_count: int,
) -> None:
    candidate_windows = []
    for span_start, span_end in spans:
        for start_token in range(span_start, span_end - chunk_token_count + 1):
            end_token = start_token + chunk_token_count
            window_entropy = max(token_entropies[start_token:end_token])
            candidate_windows.append((start_token, end_token, window_entropy))

    candidate_windows.sort(key=lambda window: (-window[2], window[0]))
    for candidate_window in candidate_windows:
        if len(accepted_windows) >= target_chunk_count:
            return
        start_token = candidate_window[0]
        end_token = candidate_window[1]
        if not window_overlaps(start_token, end_token, accepted_windows) and preserves_chunk_budget(
            start_token,
            end_token,
            accepted_windows,
            spans,
            target_chunk_count,
            chunk_token_count,
        ):
            accepted_windows.append((start_token, end_token, "entropy_tie"))
