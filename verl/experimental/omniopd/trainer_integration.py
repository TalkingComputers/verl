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

from verl.experimental.omniopd.rollout import OmniOPDRolloutBuilder, OmniOPDRolloutResult
from verl.experimental.omniopd.tq_payload import (
    OMNIOPD_TENSOR_KEYS,
    OmniOPDAsyncRunner,
    OmniOPDMetadata,
    build_omniopd_tensors_for_batch,
    compute_omniopd_fields,
    compute_omniopd_metrics,
    put_omniopd_tensors_to_tq,
    run_omniopd_tensors_for_batch,
    trim_response_row,
)
from verl.experimental.omniopd.trainer_branch import (
    build_omniopd_required_metadata_keys,
    create_omniopd_rollout_builder,
    run_omniopd_after_sample,
    validate_omniopd_same_policy_samples,
)
from verl.experimental.omniopd.trainer_validation import (
    is_omniopd_enabled,
    load_omniopd_checkpoint_metadata,
    prove_omniopd_initial_reference_policy,
    validate_omniopd_trainer_config,
    write_omniopd_checkpoint_metadata,
)

__all__ = [
    "OMNIOPD_TENSOR_KEYS",
    "OmniOPDAsyncRunner",
    "OmniOPDMetadata",
    "OmniOPDRolloutBuilder",
    "OmniOPDRolloutResult",
    "build_omniopd_required_metadata_keys",
    "build_omniopd_tensors_for_batch",
    "compute_omniopd_fields",
    "compute_omniopd_metrics",
    "create_omniopd_rollout_builder",
    "is_omniopd_enabled",
    "load_omniopd_checkpoint_metadata",
    "prove_omniopd_initial_reference_policy",
    "put_omniopd_tensors_to_tq",
    "run_omniopd_after_sample",
    "run_omniopd_tensors_for_batch",
    "trim_response_row",
    "validate_omniopd_same_policy_samples",
    "validate_omniopd_trainer_config",
    "write_omniopd_checkpoint_metadata",
]
