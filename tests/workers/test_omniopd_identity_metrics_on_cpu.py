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

from verl.workers.engine_workers import compute_sampled_forward_kl


def test_omniopd_identity_kl_uses_sampled_logprob_ratio():
    actor_log_probs = torch.log(torch.tensor([0.5, 0.25]))
    ref_log_probs = torch.log(torch.tensor([0.25, 0.25]))

    sampled_forward_kl = compute_sampled_forward_kl(actor_log_probs, ref_log_probs)

    assert sampled_forward_kl.item() == pytest.approx(0.09657359)
