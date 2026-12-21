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
"""Regression guard for the qwen3_5 no-padding M-RoPE position-id crash.

M-RoPE rows are stored per sample as (channels, seq) and collated into a
jagged nested tensor with ragged_idx=2. TensorDict slicing of such NJTs can
scramble the shape metadata while the flat ``values()`` buffer stays correct,
so ``prepare_model_inputs`` dispatching on ``position_ids.dim()`` misrouted the
buffer: the model then built cos/sin tables over the channel axis and crashed
inside ``apply_rotary_pos_emb`` with a seq-vs-channels size mismatch.
"""

import pytest
import torch

from verl.workers.engine.fsdp.transformer_impl import orient_position_ids_rmpad

CHANNELS, TOTAL_NNZ = 4, 11


def test_channels_first_buffer_keeps_layout():
    values = torch.arange(CHANNELS * TOTAL_NNZ).reshape(CHANNELS, TOTAL_NNZ)
    oriented = orient_position_ids_rmpad(values, TOTAL_NNZ)
    assert oriented.shape == (CHANNELS, 1, TOTAL_NNZ)
    assert torch.equal(oriented.squeeze(1), values)


def test_channels_last_buffer_is_transposed():
    values = torch.arange(CHANNELS * TOTAL_NNZ).reshape(CHANNELS, TOTAL_NNZ)
    oriented = orient_position_ids_rmpad(values.transpose(0, 1).contiguous(), TOTAL_NNZ)
    assert oriented.shape == (CHANNELS, 1, TOTAL_NNZ)
    assert torch.equal(oriented.squeeze(1), values)


def test_text_only_1d_buffer_gets_batch_dim():
    values = torch.arange(TOTAL_NNZ)
    oriented = orient_position_ids_rmpad(values, TOTAL_NNZ)
    assert oriented.shape == (1, TOTAL_NNZ)
    assert torch.equal(oriented.squeeze(0), values)


def test_misaligned_buffer_raises():
    values = torch.arange(CHANNELS * TOTAL_NNZ).reshape(CHANNELS, TOTAL_NNZ)
    with pytest.raises(ValueError, match="does not align"):
        orient_position_ids_rmpad(values, TOTAL_NNZ + 1)


def test_ambiguous_square_buffer_prefers_channels_first():
    values = torch.arange(CHANNELS * CHANNELS).reshape(CHANNELS, CHANNELS)
    oriented = orient_position_ids_rmpad(values, CHANNELS)
    assert oriented.shape == (CHANNELS, 1, CHANNELS)
    assert torch.equal(oriented.squeeze(1), values)


def test_nested_jagged_collation_roundtrip():
    rows = [torch.arange(CHANNELS * s).reshape(CHANNELS, s) for s in (3, 5, 7)]
    nt = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
    total = sum(r.shape[1] for r in rows)
    oriented = orient_position_ids_rmpad(nt.values(), total)
    assert oriented.shape == (CHANNELS, 1, total)
    assert torch.equal(oriented.squeeze(1), torch.cat(rows, dim=1))
