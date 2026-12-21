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

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

from verl.experimental.omniopd.reference_kl import (
    OMNIOPD_REFERENCE_KL_KEY,
    OmniOPDReferenceKLLoss,
    OmniOPDReferenceKLProcessor,
    compute_reference_forward_kl_full_vocab,
    compute_reference_forward_kl_vocab_parallel,
    ensure_omniopd_reference_kl_strategy_supported,
    get_distillation_logits_mode,
)
from verl.utils.tensor import tensordict_utils as tu


def test_distillation_logits_mode_resolves_legacy_and_explicit_modes() -> None:
    data = TensorDict({}, batch_size=[])
    assert get_distillation_logits_mode(data) == "none"
    tu.assign_non_tensor(data, distillation_use_topk=True)
    assert get_distillation_logits_mode(data, use_fused_kernels=True) == "topk_logprobs"
    tu.assign_non_tensor(data, distillation_use_topk=False, distillation_logits_mode="topk_logprobs")
    assert get_distillation_logits_mode(data, use_fused_kernels=True) == "topk_logprobs"
    tu.assign_non_tensor(data, distillation_logits_mode="reference_kl")
    assert get_distillation_logits_mode(data) == "reference_kl"
    with pytest.raises(ValueError, match="omniopd reference KL requires unfused logits"):
        get_distillation_logits_mode(data, use_fused_kernels=True)
    tu.assign_non_tensor(data, distillation_logits_mode="invalid")
    with pytest.raises(ValueError, match="Unsupported distillation_logits_mode='invalid'"):
        get_distillation_logits_mode(data)


def test_reference_kl_strategy_guard_rejects_unqualified_backends_and_allows_fsdp():
    for strategy in ("fsdp2", "veomni", "megatron", "torchtitan", "automodel", "mindspeed", None):
        with pytest.raises(ValueError, match="supports only"):
            ensure_omniopd_reference_kl_strategy_supported(strategy)
    ensure_omniopd_reference_kl_strategy_supported("fsdp")
    ensure_omniopd_reference_kl_strategy_supported("megatron", allow_megatron=True)


def test_reference_forward_kl_full_vocab_matches_formula_and_keeps_only_student_grad():
    torch.manual_seed(3)
    student_logits = torch.randn(2, 3, 7, requires_grad=True)
    reference_logits = torch.randn(2, 3, 7, requires_grad=True)

    actual = compute_reference_forward_kl_full_vocab(student_logits, reference_logits, token_chunk_size=2)
    expected = (
        F.log_softmax(reference_logits.detach(), dim=-1).exp()
        * (F.log_softmax(reference_logits.detach(), dim=-1) - F.log_softmax(student_logits, dim=-1))
    ).sum(dim=-1)

    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert student_logits.grad is not None
    assert reference_logits.grad is None


def test_reference_forward_kl_full_vocab_gradient_matches_naive_autograd():
    torch.manual_seed(11)
    student_logits = torch.randn(3, 5, 13, requires_grad=True)
    reference_logits = torch.randn(3, 5, 13)
    upstream = torch.randn(3, 5)

    actual = compute_reference_forward_kl_full_vocab(student_logits, reference_logits, token_chunk_size=4)
    (actual * upstream).sum().backward()
    recompute_grad = student_logits.grad.clone()

    student_logits.grad = None
    naive_student = student_logits.detach().clone().requires_grad_(True)
    reference_log_probs = F.log_softmax(reference_logits, dim=-1)
    naive_kl = (reference_log_probs.exp() * (reference_log_probs - F.log_softmax(naive_student.float(), dim=-1))).sum(
        dim=-1
    )
    (naive_kl * upstream).sum().backward()

    torch.testing.assert_close(recompute_grad, naive_student.grad)


def test_reference_forward_kl_full_vocab_keeps_fp32_output_for_low_precision_logits():
    student_logits = torch.randn(2, 3, 7, dtype=torch.bfloat16, requires_grad=True)
    reference_logits = torch.randn(2, 3, 7, dtype=torch.bfloat16, requires_grad=True)

    actual = compute_reference_forward_kl_full_vocab(student_logits, reference_logits, token_chunk_size=2)

    assert actual.dtype == torch.float32


def test_reference_forward_kl_vocab_parallel_matches_full_vocab_without_tp_group():
    torch.manual_seed(7)
    student_logits = torch.randn(2, 3, 7, requires_grad=True)
    reference_logits = torch.randn(2, 3, 7, requires_grad=True)

    actual = compute_reference_forward_kl_vocab_parallel(student_logits, reference_logits, token_chunk_size=2)
    expected = compute_reference_forward_kl_full_vocab(student_logits, reference_logits, token_chunk_size=2)

    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert student_logits.grad is not None
    assert reference_logits.grad is None


def run_vocab_parallel_tp_grad_worker(rank: int, world_size: int, rendezvous_file: str, results_path: str) -> None:
    import json

    import torch.distributed as dist

    from verl.experimental.omniopd import reference_kl

    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world_size)
    # Real tensor-parallel group: shards of one vocab spread across ranks.
    reference_kl.get_megatron_tensor_model_parallel_group = lambda: dist.group.WORLD

    vocab_size = 8
    token_count = 4
    shard = vocab_size // world_size
    torch.manual_seed(0)
    full_student = torch.randn(token_count, vocab_size)
    full_reference = torch.randn(token_count, vocab_size)

    # Full-vocab autograd ground truth for KL(pi_ref || pi_theta).
    ground_student = full_student.detach().clone().requires_grad_(True)
    ground_kl = compute_reference_forward_kl_full_vocab(ground_student, full_reference, token_chunk_size=2)
    ground_kl.sum().backward()

    shard_start = rank * shard
    shard_end = shard_start + shard
    local_student = full_student[:, shard_start:shard_end].detach().clone().requires_grad_(True)
    local_reference = full_reference[:, shard_start:shard_end].detach().clone()
    parallel_kl = compute_reference_forward_kl_vocab_parallel(local_student, local_reference, token_chunk_size=2)
    parallel_kl.sum().backward()

    forward_diff = float((parallel_kl.detach() - ground_kl.detach()).abs().max())
    grad_diff = float((local_student.grad - ground_student.grad[:, shard_start:shard_end]).abs().max())
    if rank == 0:
        with open(results_path, "w") as handle:
            json.dump({"forward_diff": forward_diff, "grad_diff": grad_diff}, handle)
    dist.barrier()
    dist.destroy_process_group()


def test_reference_forward_kl_vocab_parallel_gradient_correct_across_tp_ranks(tmp_path):
    import json

    import torch.multiprocessing as mp

    world_size = 2
    rendezvous_file = str(tmp_path / "rdzv_vocab_parallel_tp")
    results_path = str(tmp_path / "vocab_parallel_tp_result.json")
    mp.spawn(
        run_vocab_parallel_tp_grad_worker,
        args=(world_size, rendezvous_file, results_path),
        nprocs=world_size,
    )
    with open(results_path) as handle:
        metrics = json.load(handle)
    # Forward KL and, critically, the student-logit gradient must both match the
    # full-vocab reference when the vocabulary is sharded across a real TP group.
    assert metrics["forward_diff"] < 1e-4
    assert metrics["grad_diff"] < 1e-4


def test_omniopd_reference_kl_wrapper_runs_nested_reference_without_logit_payload() -> None:
    prepare_batch = Mock()

    class FakeReferenceWorker:
        def __init__(self, reference_logits: torch.Tensor) -> None:
            self.reference_logits = reference_logits
            self.loss_fn: OmniOPDReferenceKLProcessor | None = None
            self.prepare_batch_fn: Callable[..., object] | None = prepare_batch
            self.model_config = {"use_remove_padding": True}
            self.engine_config = SimpleNamespace(
                use_dynamic_bsz=False,
                infer_max_token_len_per_gpu=123,
                infer_micro_batch_size_per_gpu=4,
                use_fused_kernels=False,
            )
            self.seen_data: TensorDict | None = None

        def set_loss_fn(
            self, loss_fn: OmniOPDReferenceKLProcessor | None, prepare_batch_fn: Callable[..., object] | None = None
        ) -> None:
            self.loss_fn = loss_fn
            self.prepare_batch_fn = prepare_batch_fn

        def infer_batch(self, data: TensorDict) -> None:
            self.seen_data = data
            assert self.loss_fn is not None
            with torch.no_grad():
                self.loss_fn(student_logits=self.reference_logits, data=data)

    def final_loss(
        model_output: dict[str, torch.Tensor], data: TensorDict, dp_group: torch.distributed.ProcessGroup | None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return model_output[OMNIOPD_REFERENCE_KL_KEY].sum(), {}

    actor_logits = torch.randn(1, 4, 6, requires_grad=True)
    reference_logits = torch.randn(1, 4, 6, requires_grad=True)
    reference_worker = FakeReferenceWorker(reference_logits)
    wrapper = OmniOPDReferenceKLLoss(
        actor_loss_fn=final_loss,
        reference_worker=reference_worker,
        distillation_config=SimpleNamespace(omniopd=SimpleNamespace(reference_kl=SimpleNamespace(token_chunk_size=2))),
    )

    data = TensorDict({"input_ids": torch.ones(1, 4, dtype=torch.long)}, batch_size=[1])
    data["max_token_len_per_gpu"] = NonTensorData(999)
    tu.assign_non_tensor(data, compute_loss=False, disable_auto_offload=True)
    output = wrapper(student_logits=actor_logits, data=data)
    assert set(output) == {OMNIOPD_REFERENCE_KL_KEY}
    assert output[OMNIOPD_REFERENCE_KL_KEY].shape == actor_logits.shape[:2]
    assert reference_worker.seen_data is not None
    assert reference_worker.seen_data["compute_loss"] is True
    assert reference_worker.seen_data["disable_auto_offload"] is False
    assert data["disable_auto_offload"] is True
    assert reference_worker.seen_data["distillation_logits_mode"] == "reference_kl"
    assert reference_worker.seen_data["max_token_len_per_gpu"] == 123
    assert reference_worker.seen_data["use_dynamic_bsz"] is False
    assert reference_worker.seen_data["micro_batch_size_per_gpu"] == 1
    assert reference_worker.loss_fn is None
    assert reference_worker.prepare_batch_fn is prepare_batch
    assert data["compute_loss"] is False
    assert data["max_token_len_per_gpu"] == 999
    loss, metrics = wrapper(model_output=output, data=TensorDict({}, batch_size=[]), dp_group=None)
    loss.backward()
    assert actor_logits.grad is not None
    assert reference_logits.grad is None
    assert metrics["omniopd/reference_kl_seconds"] >= 0.0
