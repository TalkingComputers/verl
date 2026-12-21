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

from collections import Counter
from collections.abc import Mapping

from verl.experimental.omniopd.scoring_text import prepare_omniopd_scoring_text
from verl.experimental.omniopd.verification import OmniOPDScoringInput, OmniOPDVerifierResult

SemanticMetric = str

NORMALIZED_EDIT_DISTANCE: SemanticMetric = "normalized_edit_distance"
ROUGE1_UNIGRAM_OVERLAP: SemanticMetric = "rouge1_unigram_overlap"
SUPPORTED_SEMANTIC_METRICS: frozenset[SemanticMetric] = frozenset({NORMALIZED_EDIT_DISTANCE, ROUGE1_UNIGRAM_OVERLAP})


async def verify_omniopd_chunk(
    scoring_input: OmniOPDScoringInput,
    verifier_kwargs: Mapping[str, object],
) -> OmniOPDVerifierResult:
    teacher_texts = scoring_input["teacher_texts"]
    if not teacher_texts:
        raise ValueError("teacher_texts must not be empty")

    chunk_text = prepare_omniopd_scoring_text(scoring_input["chunk"]["text"])
    if not chunk_text:
        raise ValueError("chunk text must not be empty")

    semantic_metric_object = verifier_kwargs.get("semantic_metric", NORMALIZED_EDIT_DISTANCE)
    if not isinstance(semantic_metric_object, str):
        raise ValueError(f"unsupported omniopd semantic_metric: {semantic_metric_object}")
    semantic_metric = semantic_metric_object

    phi_values = [
        compute_semantic_similarity(
            semantic_metric=semantic_metric,
            left=chunk_text,
            right=prepare_omniopd_scoring_text(teacher_text),
        )
        for teacher_text in teacher_texts
    ]
    if any(phi_value < 0.0 or phi_value > 1.0 for phi_value in phi_values):
        raise ValueError("semantic metric phi values must be in [0.0, 1.0]")

    return {"phi_values": phi_values, "reason": semantic_metric}


def compute_semantic_similarity(semantic_metric: str, left: str, right: str) -> float:
    match semantic_metric:
        case "normalized_edit_distance":
            return compute_normalized_edit_distance_similarity(left, right)
        case "rouge1_unigram_overlap":
            return compute_rouge1_unigram_overlap(left, right)
        case _:
            raise ValueError(f"unsupported omniopd semantic_metric: {semantic_metric}")


def compute_normalized_edit_distance_similarity(
    left: str,
    right: str,
) -> float:
    if not isinstance(left, str) or not isinstance(right, str):
        raise TypeError("normalized edit distance inputs must be str")
    if left == "" and right == "":
        return 1.0
    if left == "" or right == "":
        return 0.0

    previous_row = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current_row = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            insertion_cost = current_row[right_index - 1] + 1
            deletion_cost = previous_row[right_index] + 1
            substitution_cost = previous_row[right_index - 1] + int(left_character != right_character)
            current_row.append(min(insertion_cost, deletion_cost, substitution_cost))
        previous_row = current_row

    distance = previous_row[-1]
    return 1.0 - distance / max(len(left), len(right))


def compute_rouge1_unigram_overlap(
    left: str,
    right: str,
) -> float:
    if not isinstance(left, str) or not isinstance(right, str):
        raise TypeError("rouge1 inputs must be str")

    left_tokens = left.split()
    right_tokens = right.split()
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0

    overlap_count = sum((Counter(left_tokens) & Counter(right_tokens)).values())
    precision = overlap_count / len(right_tokens)
    recall = overlap_count / len(left_tokens)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)
