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

import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, Qwen3Config

from verl import DataProto
from verl.experimental.omniopd.reference_kl import (
    OMNIOPD_REFERENCE_KL_KEY,
    OmniOPDReferenceKLLoss,
    OmniOPDReferenceKLProcessor,
    compute_reference_forward_kl_full_vocab,
)
from verl.trainer.distillation import distillation_ppo_loss
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import logprobs_from_logits
from verl.workers.config import (
    ActorConfig,
    CheckpointConfig,
    DistillationConfig,
    DistillationLossConfig,
    FSDPEngineConfig,
    FSDPOptimizerConfig,
    HFModelConfig,
    OmniOPDConfig,
    OmniOPDReferenceKLConfig,
    OmniOPDTeacherRolloutConfig,
    OmniOPDVerifierConfig,
    TrainingWorkerConfig,
)
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

FORBIDDEN_ENGINE_METHODS = (
    "compute_omniopd_reference_kl",
    "get_logits_for_loss_processor",
    "get_distillation_logits_layout",
)
VOCAB_SIZE = 128


def make_distillation_config() -> DistillationConfig:
    return DistillationConfig(
        enabled=True,
        distillation_loss=DistillationLossConfig(
            loss_mode="omniopd_chunk", use_policy_gradient=False, use_task_rewards=False, reference_kl_coef=0.1
        ),
        omniopd=OmniOPDConfig(
            teacher_rollout=OmniOPDTeacherRolloutConfig(continuation_provider_path="tests.fake_provider"),
            verifier=OmniOPDVerifierConfig(path="tests.fake_verifier"),
            reference_kl=OmniOPDReferenceKLConfig(token_chunk_size=2),
        ),
    )


def add_chunk_fields(data: TensorDict) -> None:
    chunk_ids = torch.full_like(data["responses"], -1)
    chunk_ids[:, :2] = 0
    data["omniopd_chunk_ids"] = chunk_ids
    data["omniopd_audited_mask"] = chunk_ids == 0
    data["omniopd_chunk_targets"] = torch.full((chunk_ids.shape[0], 1), 0.5)


def combined_loss(
    distillation_config: DistillationConfig,
    model_output: dict[str, torch.Tensor],
    data: TensorDict,
    dp_group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    assert model_output["log_probs"].requires_grad
    assert model_output[OMNIOPD_REFERENCE_KL_KEY].requires_grad
    result = distillation_ppo_loss(
        config=ActorConfig(strategy="fsdp", rollout_n=1, loss_agg_mode="seq-mean-token-sum"),
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
        dp_group=dp_group,
    )
    assert isinstance(result, tuple)
    return result


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


def snapshot_trainable_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [local_tensor(param).detach().float().cpu().clone() for param in module.parameters() if param.requires_grad]


def trainable_param_delta(module: torch.nn.Module, before: list[torch.Tensor]) -> torch.Tensor:
    device = torch.device("cuda", torch.cuda.current_device())
    total = torch.zeros((), device=device)
    params = [param for param in module.parameters() if param.requires_grad]
    for param, param_before in zip(params, before, strict=True):
        param_local = local_tensor(param).detach().float()
        total += (param_local - param_before.to(param_local.device)).pow(2).sum()
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return total.sqrt()


def any_grad(module: torch.nn.Module) -> bool:
    device = torch.device("cuda", torch.cuda.current_device())
    found = torch.tensor(
        int(any(param.grad is not None for param in module.parameters())),
        device=device,
    )
    dist.all_reduce(found, op=dist.ReduceOp.SUM)
    return found.item() > 0


def make_training_worker(
    model_path: str, strategy: str, world_size: int
) -> tuple[TrainingWorker, HFModelConfig, FSDPEngineConfig]:
    model_config = HFModelConfig(
        path=model_path,
        load_tokenizer=False,
        override_config={"attn_implementation": "sdpa"},
        use_remove_padding=True,
        use_fused_kernels=False,
    )
    engine_config = FSDPEngineConfig(
        forward_only=False,
        fsdp_size=world_size,
        strategy=strategy,
        ulysses_sequence_parallel_size=1,
        use_remove_padding=True,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        infer_micro_batch_size_per_gpu=1,
        max_token_len_per_gpu=128,
        infer_max_token_len_per_gpu=128,
        use_fused_kernels=False,
        use_torch_compile=False,
    )
    worker_config = TrainingWorkerConfig(
        model_type="language_model",
        model_config=model_config,
        engine_config=engine_config,
        optimizer_config=FSDPOptimizerConfig(lr=1e-3, lr_scheduler_type="constant"),
        checkpoint_config=CheckpointConfig(),
    )
    worker = TrainingWorker(config=worker_config)
    worker.reset()
    return worker, model_config, engine_config


def make_batch(model_config: HFModelConfig, engine_config: FSDPEngineConfig, world_size: int) -> TensorDict:
    batch_size = 2
    seq_len = 8
    response_length = 4
    input_ids = torch.arange(batch_size * seq_len, dtype=torch.long).reshape(batch_size, seq_len)
    input_ids = input_ids.remainder(model_config.hf_config.vocab_size)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(seq_len, dtype=torch.long).expand(batch_size, seq_len)
    responses = input_ids[:, -response_length:]
    offsets = torch.arange(0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int64)
    response_mask = torch.ones_like(responses)
    data = DataProto.from_single_dict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(input_ids.reshape(-1), offsets=offsets),
            "prompts": input_ids[:, : seq_len - response_length],
            "attention_mask": attention_mask,
            "position_ids": torch.nested.nested_tensor_from_jagged(position_ids.reshape(-1), offsets=offsets),
            "responses": responses,
            "response_mask": response_mask,
            "loss_mask": response_mask,
        },
        meta_info={"temperature": 1.0},
    )
    data_td = data.to_tensordict()
    add_chunk_fields(data_td)
    tu.assign_non_tensor(
        data_td,
        global_batch_size=batch_size * world_size,
        use_remove_padding=model_config.use_remove_padding,
        use_dynamic_bsz=engine_config.use_dynamic_bsz,
        max_token_len_per_gpu=engine_config.max_token_len_per_gpu,
        micro_batch_size_per_gpu=engine_config.micro_batch_size_per_gpu,
        use_fused_kernels=engine_config.use_fused_kernels,
        distillation_logits_mode="reference_kl",
    )
    return data_td


def create_tiny_actor_model(tmp_path, config: Qwen3Config) -> str:
    model = AutoModelForCausalLM.from_config(config)
    path = os.path.join(tmp_path, "test_model")
    model.save_pretrained(path)
    config.save_pretrained(path)
    return path


def assert_no_full_vocab_payload(output: TensorDict, vocab_size: int) -> None:
    for value in output.values():
        if torch.is_tensor(value):
            tensor = value.values() if value.is_nested else value
            assert not (tensor.dim() >= 2 and tensor.shape[-1] == vocab_size)
    metrics = tu.get(output, "metrics")
    for value in metrics.values():
        if torch.is_tensor(value):
            assert not (value.dim() >= 2 and value.shape[-1] == vocab_size)


def fsdp_reference_kl_integration_worker(
    rank: int, world_size: int, rendezvous_file: str, model_path: str, strategy: str
) -> None:
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29575"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    torch.manual_seed(7)
    torch.cuda.reset_peak_memory_stats()
    actor_worker, model_config, engine_config = make_training_worker(model_path, strategy, world_size)
    ref_worker = make_training_worker(model_path, strategy, world_size)[0]
    colocated_worker = object.__new__(ActorRolloutRefWorker)
    colocated_worker.actor = actor_worker
    colocated_worker.ref = ref_worker
    colocated_worker.enable_routing_replay = False
    colocated_worker.distillation_config = make_distillation_config()
    batch = make_batch(model_config, engine_config, world_size)
    identity_metrics = ActorRolloutRefWorker.compute_omniopd_reference_identity_metrics(colocated_worker, batch)
    assert identity_metrics is not None
    assert identity_metrics["omniopd_reference_identity_max_kl"].item() <= 1.0e-6
    assert identity_metrics["omniopd_reference_identity_max_logprob_diff"].item() <= 1.0e-5
    actor_before = snapshot_trainable_params(actor_worker.engine.module)
    ref_before = snapshot_trainable_params(ref_worker.engine.module)
    loss = OmniOPDReferenceKLLoss(
        actor_loss_fn=partial(combined_loss, colocated_worker.distillation_config),
        reference_worker=ref_worker,
        distillation_config=colocated_worker.distillation_config,
    )
    ActorRolloutRefWorker.set_loss_fn(colocated_worker, loss)
    tu.assign_non_tensor(batch, mini_batch_size=world_size, global_batch_size=world_size, epochs=1)
    start = time.perf_counter()
    output = ActorRolloutRefWorker.update_actor(colocated_worker, batch)
    actor_seconds = time.perf_counter() - start
    assert output is not None
    assert loss.reference_kl_seconds > 0.0
    assert actor_seconds > 0.0
    assert torch.cuda.max_memory_allocated() >= 0
    assert torch.cuda.max_memory_reserved() >= 0
    assert trainable_param_delta(actor_worker.engine.module, actor_before).item() > 0.0
    assert not any_grad(ref_worker.engine.module)
    assert trainable_param_delta(ref_worker.engine.module, ref_before).item() == pytest.approx(0.0, abs=0.0)
    assert_no_full_vocab_payload(output, vocab_size=model_config.hf_config.vocab_size)
    metrics = tu.get(output, "metrics")
    assert "omniopd/reference_kl_seconds" in metrics
    assert min(metrics["omniopd/audited_loss_mean"]) > 0.0
    assert max(metrics["omniopd/reference_kl_mean"]) > 0.0
    assert max(metrics["omniopd/reference_kl_anchor_loss_mean"]) > 0.0
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("pad_size", [0, 3])
def test_reference_kl_loss_callback_uses_current_engine_layout(pad_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_DISABLE_FLASH_ATTN_CE", "1")
    total_nnz = 5
    packed_length = total_nnz + pad_size
    vocab_size = 11
    input_ids = torch.arange(total_nnz, dtype=torch.long)
    offsets = torch.tensor([0, total_nnz], dtype=torch.int64)
    micro_batch = TensorDict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(input_ids, offsets=offsets),
            "prompts": input_ids[:1].unsqueeze(0),
            "responses": input_ids[1:].unsqueeze(0),
            "attention_mask": torch.ones(1, total_nnz, dtype=torch.long),
            "response_mask": torch.ones(1, total_nnz - 1, dtype=torch.bool),
        },
        batch_size=[1],
    )
    add_chunk_fields(micro_batch)
    tu.assign_non_tensor(
        micro_batch,
        dp_size=1,
        global_batch_size=1,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=False,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        distillation_logits_mode="reference_kl",
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.pad_to_length = pad_size > 0
    engine.engine_config = FSDPEngineConfig(pad_to_length=engine.pad_to_length)
    output = SimpleNamespace(logits=torch.randn(1, packed_length, vocab_size, requires_grad=True))
    reference_logits = torch.randn_like(output.logits, requires_grad=True)
    output_args = {
        "input_ids_rmpad_rolled": torch.arange(packed_length, dtype=torch.long).remainder(vocab_size),
        "temperature_rmpad": torch.ones(packed_length),
        "pad_size": pad_size,
    }

    def callback(student_logits: torch.Tensor, data: TensorDict) -> dict[str, torch.Tensor]:
        assert student_logits.shape == (1, packed_length, vocab_size)
        assert data is micro_batch
        return {OMNIOPD_REFERENCE_KL_KEY: compute_reference_forward_kl_full_vocab(student_logits, reference_logits, 2)}

    with patch(
        "verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits",
        wraps=logprobs_from_logits,
    ) as logprobs:
        model_output = FSDPEngineWithLMHead.prepare_model_outputs(
            engine,
            output=output,
            output_args=output_args,
            micro_batch=micro_batch,
            logits_processor_func=callback,
        )

    assert logprobs.call_args.kwargs["inplace_backward"] is False
    assert model_output[OMNIOPD_REFERENCE_KL_KEY].is_nested
    expected = compute_reference_forward_kl_full_vocab(
        output.logits.detach()[0, :total_nnz], reference_logits[0, :total_nnz], token_chunk_size=2
    )
    torch.testing.assert_close(model_output[OMNIOPD_REFERENCE_KL_KEY].values(), expected)
    loss, metrics = combined_loss(make_distillation_config(), model_output, micro_batch)
    assert metrics["omniopd/audited_token_ratio"] == 0.5
    loss.backward()
    assert reference_logits.grad is None
    assert output.logits.grad is not None
    token_grads = output.logits.grad.abs().sum(dim=-1)
    assert (token_grads[0, : total_nnz - 1] > 0).all()
    assert (token_grads[0, total_nnz - 1 :] == 0).all()
    tu.assign_non_tensor(micro_batch, use_fused_kernels=True)
    with pytest.raises(ValueError, match="omniopd reference KL requires unfused logits"):
        engine.prepare_model_inputs(micro_batch)
    with pytest.raises(ValueError, match="omniopd reference KL requires unfused logits"):
        FSDPEngineWithLMHead.prepare_model_outputs(
            engine,
            output=output,
            output_args=output_args,
            micro_batch=micro_batch,
            logits_processor_func=callback,
        )


def test_no_public_raw_logits_engine_methods():
    root = Path(__file__).parents[2]
    paths = (
        root / "verl" / "workers" / "engine" / "fsdp" / "transformer_impl.py",
        root / "verl" / "workers" / "engine" / "megatron" / "transformer_impl.py",
    )
    for path in paths:
        text = path.read_text()
        for name in FORBIDDEN_ENGINE_METHODS:
            assert f"def {name}" not in text


def test_megatron_reference_forward_kl_uses_vocab_parallel_all_reduce() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        pytest.skip("requires torchrun with WORLD_SIZE > 1")
    if torch.cuda.is_available():
        if torch.cuda.device_count() < int(os.environ.get("LOCAL_WORLD_SIZE", world_size)):
            pytest.skip("requires CUDA devices for every local torchrun rank")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    created_process_group = False
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        created_process_group = True
    try:
        rank = dist.get_rank()
        assert world_size == dist.get_world_size()
        assert VOCAB_SIZE % world_size == 0
        torch.manual_seed(103)
        batch_size = 2
        seq_len = 4
        shard_size = VOCAB_SIZE // world_size
        full_student = torch.randn(batch_size, seq_len, VOCAB_SIZE, device=device)
        full_ref = torch.randn(batch_size, seq_len, VOCAB_SIZE, device=device)
        dist.broadcast(full_student, src=0)
        dist.broadcast(full_ref, src=0)
        full_student = full_student.detach().requires_grad_(True)
        full_kl = compute_reference_forward_kl_full_vocab(full_student, full_ref, token_chunk_size=2)
        full_kl.sum().backward()
        shard_start = rank * shard_size
        shard_end = shard_start + shard_size
        local_student = full_student.detach()[..., shard_start:shard_end].clone().requires_grad_(True)
        local_ref = full_ref[..., shard_start:shard_end].detach().requires_grad_(True)
        processor = OmniOPDReferenceKLProcessor(local_student, token_chunk_size=2, backend="megatron")
        with (
            patch(
                "verl.experimental.omniopd.reference_kl.get_megatron_tensor_model_parallel_group",
                return_value=dist.group.WORLD,
            ),
            torch.no_grad(),
        ):
            parallel_kl = processor(student_logits=local_ref)[OMNIOPD_REFERENCE_KL_KEY]
        parallel_kl.sum().backward()
        assert local_ref.grad is None
        assert full_student.grad is not None
        torch.testing.assert_close(parallel_kl, full_kl.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            local_student.grad,
            full_student.grad[..., shard_start:shard_end],
            atol=1e-5,
            rtol=1e-5,
        )
    finally:
        if created_process_group:
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="requires CUDA")
@pytest.mark.parametrize("strategy", ["fsdp"])
def test_omniopd_integrated_fsdp_actor_train_nested_ref_infer_backpropagates(strategy, tmp_path):
    world_size = min(torch.cuda.device_count(), 2)
    rendezvous_file = str(tmp_path / f"rdzv_omniopd_reference_kl_{strategy}")
    os.makedirs(os.path.dirname(rendezvous_file), exist_ok=True)
    model_path = create_tiny_actor_model(
        tmp_path,
        Qwen3Config(
            vocab_size=VOCAB_SIZE,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
        ),
    )
    mp.spawn(
        fn=fsdp_reference_kl_integration_worker,
        args=(world_size, rendezvous_file, model_path, strategy),
        nprocs=world_size,
    )
