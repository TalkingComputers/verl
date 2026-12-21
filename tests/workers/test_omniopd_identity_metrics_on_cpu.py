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

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.experimental.omniopd.reference_kl import OMNIOPD_REFERENCE_KL_KEY
from verl.workers.config import DistillationConfig
from verl.workers.engine_workers import ActorRolloutRefWorker, compute_sampled_forward_kl

KL_MAX = "omniopd_reference_identity_max_kl"
LOGPROB_MAX = "omniopd_reference_identity_max_logprob_diff"


def test_omniopd_identity_kl_uses_sampled_logprob_ratio() -> None:
    actor_log_probs = torch.log(torch.tensor([0.5, 0.25]))
    ref_log_probs = torch.log(torch.tensor([0.25, 0.25]))

    sampled_forward_kl = compute_sampled_forward_kl(actor_log_probs, ref_log_probs)

    assert sampled_forward_kl.item() == pytest.approx(0.09657359)


@pytest.fixture
def worker() -> Mock:
    return Mock(
        spec=ActorRolloutRefWorker,
        actor=Mock(engine=Mock(is_param_offload_enabled=False)),
        ref=Mock(engine=Mock(is_param_offload_enabled=False)),
        enable_routing_replay=False,
        profiler=None,
        distillation_config=DistillationConfig(),
    )


@pytest.fixture
def batch() -> TensorDict:
    return TensorDict(
        {
            "prompts": torch.tensor([[1]]),
            "responses": torch.tensor([[2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "response_mask": torch.tensor([[True, True, False]]),
        },
        batch_size=[1],
    )


def output(key: str, first: float, second: float) -> TensorDict:
    return TensorDict({key: torch.tensor([first, second, torch.nan, torch.nan])}, batch_size=[])


@pytest.fixture
def collective(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr("verl.workers.engine_workers.get_device_name", lambda: "cpu")
    reduce = Mock()
    monkeypatch.setattr(dist, "all_reduce", reduce)
    return reduce


@pytest.mark.parametrize("output_rank", [False, True])
def test_identity_all_ranks_reduce_before_dispatch(
    worker: Mock, batch: TensorDict, collective: Mock, output_rank: bool
) -> None:
    worker.actor.engine.is_mp_src_rank_with_outputs.return_value = output_rank
    worker.actor.infer_batch.side_effect = (
        [output(OMNIOPD_REFERENCE_KL_KEY, 0.25, 0.125), output("log_probs", -0.75, -0.5)]
        if output_rank
        else [None, None]
    )
    worker.ref.infer_batch.return_value = output("log_probs", -0.25, -0.5) if output_rank else None

    def reduce(values: torch.Tensor, op: dist.ReduceOp) -> None:
        assert op == dist.ReduceOp.MAX
        expected = [0.25, 0.5] if output_rank else [-torch.inf, -torch.inf]
        torch.testing.assert_close(values, torch.tensor(expected, dtype=torch.float32))
        values.copy_(torch.maximum(values, torch.tensor([0.75, 0.25])))

    collective.side_effect = reduce
    result = ActorRolloutRefWorker.compute_omniopd_reference_identity_metrics(worker, batch)
    collective.assert_called_once()
    assert worker.actor.infer_batch.call_count == 2
    worker.ref.infer_batch.assert_called_once()
    assert "compute_loss" not in batch
    if output_rank:
        assert result is not None and result.batch_size == torch.Size([])
        torch.testing.assert_close(result[KL_MAX], torch.tensor(0.75))
        torch.testing.assert_close(result[LOGPROB_MAX], torch.tensor(0.5))
    else:
        assert result is None


@pytest.mark.parametrize("bad_value", [torch.nan, torch.inf, -torch.inf])
@pytest.mark.parametrize("source", ["kl", "actor", "reference"])
def test_identity_nonfinite_tokens_fail_before_max(
    worker: Mock, batch: TensorDict, collective: Mock, source: str, bad_value: float
) -> None:
    worker.actor.engine.is_mp_src_rank_with_outputs.return_value = True
    worker.actor.infer_batch.side_effect = [
        output(OMNIOPD_REFERENCE_KL_KEY, bad_value if source == "kl" else 0.0, 0.25),
        output("log_probs", bad_value if source == "actor" else -0.5, -0.25),
    ]
    worker.ref.infer_batch.return_value = output("log_probs", bad_value if source == "reference" else -0.5, -0.5)

    def reduce(values: torch.Tensor, op: dist.ReduceOp) -> None:
        assert op == dist.ReduceOp.MAX
        values.copy_(torch.fmax(values, torch.zeros_like(values)))

    collective.side_effect = reduce
    result = ActorRolloutRefWorker.compute_omniopd_reference_identity_metrics(worker, batch)
    assert result is not None
    assert result[KL_MAX].item() == (torch.inf if source == "kl" else 0.25)
    assert result[LOGPROB_MAX].item() == (0.25 if source == "kl" else torch.inf)


@pytest.mark.parametrize("missing_reference", [False, True])
def test_identity_missing_or_empty_evidence_fails(
    worker: Mock, batch: TensorDict, collective: Mock, missing_reference: bool
) -> None:
    worker.actor.engine.is_mp_src_rank_with_outputs.return_value = True
    worker.actor.infer_batch.side_effect = [output(OMNIOPD_REFERENCE_KL_KEY, 0.0, 0.0), output("log_probs", -0.5, -0.5)]
    worker.ref.infer_batch.return_value = None if missing_reference else output("log_probs", -0.5, -0.5)
    if not missing_reference:
        batch["response_mask"].zero_()

    def reduce_with_healthy_peer(values: torch.Tensor, op: dist.ReduceOp) -> None:
        assert op == dist.ReduceOp.MAX
        values.copy_(torch.maximum(values, torch.zeros_like(values)))

    collective.side_effect = reduce_with_healthy_peer
    result = ActorRolloutRefWorker.compute_omniopd_reference_identity_metrics(worker, batch)
    collective.assert_called_once()
    assert result is not None
    assert result[KL_MAX].item() == result[LOGPROB_MAX].item() == torch.inf


def wrapped(module: torch.nn.Module) -> torch.nn.Module:
    wrapper = torch.nn.Module()
    wrapper.add_module("module", module)
    return wrapper


def test_policy_fingerprint_preserves_single_module_resume_digest(worker: Mock) -> None:
    module = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(module.weight)
    worker.ref.engine.module = wrapped(module)
    worker.ref.engine_config.strategy = "fsdp"
    local_digest = hashlib.sha256(b"module.weighttorch.float32(1, 2)" + bytes(8)).hexdigest()
    expected = hashlib.sha256(f"0{local_digest}".encode()).hexdigest()
    assert ActorRolloutRefWorker.compute_omniopd_policy_fingerprint(worker, "reference") == expected


@pytest.mark.parametrize("policy", ["actor", "reference"])
def test_megatron_fingerprint_materializes_offloaded_chunks(worker: Mock, policy: str) -> None:
    engine = (worker.actor if policy == "actor" else worker.ref).engine
    chunk = torch.nn.Linear(2, 1, bias=False)
    engine.module = [chunk]
    fingerprint = ActorRolloutRefWorker.compute_omniopd_policy_fingerprint
    expected = fingerprint(worker, policy)
    engine.eval_mode.assert_not_called()
    resident = chunk.weight
    offloaded = torch.nn.Parameter(torch.empty_like(resident, device="meta"))
    chunk.weight = offloaded

    @contextmanager
    def materialize() -> Iterator[None]:
        chunk.weight = resident
        try:
            yield
        finally:
            chunk.weight = offloaded

    engine.is_param_offload_enabled = True
    engine.eval_mode.side_effect = materialize
    assert fingerprint(worker, policy) == expected
    engine.eval_mode.assert_called_once_with()
    assert chunk.weight is offloaded


def test_megatron_fingerprint_tracks_all_chunks_and_ignores_wrapper_depth(worker: Mock) -> None:
    first = torch.nn.Linear(2, 3, bias=False)
    second = torch.nn.Linear(2, 3, bias=False)
    second.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).t())
    worker.actor.engine_config.strategy = worker.ref.engine_config.strategy = "megatron"
    worker.actor.engine.module = [wrapped(wrapped(first)), wrapped(wrapped(second))]
    worker.ref.engine.module = (wrapped(first), wrapped(second))
    fingerprint = ActorRolloutRefWorker.compute_omniopd_policy_fingerprint
    initial = fingerprint(worker, "actor")
    assert initial == fingerprint(worker, "reference")
    worker.ref.engine.module = (second, first)
    assert initial != fingerprint(worker, "reference")
    with torch.no_grad():
        second.weight[0, 0].add_(1)
    assert initial != fingerprint(worker, "actor")
    worker.actor.engine.module = wrapped(wrapped(first))
    worker.ref.engine.module = (wrapped(first),)
    assert fingerprint(worker, "actor") == fingerprint(worker, "reference")
    worker.actor.engine.module = []
    with pytest.raises(ValueError, match="loaded policy module"):
        fingerprint(worker, "actor")
