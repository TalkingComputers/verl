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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, Qwen3Config

from verl import DataProto
from verl.experimental.omniopd.reference_kl import OMNIOPD_REFERENCE_KL_KEY, OmniOPDReferenceKLLoss
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, TrainingWorkerConfig
from verl.workers.utils.padding import no_padding_2_padding

FORBIDDEN_ENGINE_METHODS = (
    "compute_omniopd_reference_kl",
    "get_logits_for_loss_processor",
    "get_distillation_logits_layout",
)
VOCAB_SIZE = 128


class ReferenceKlLoss:
    def __init__(self):
        self.saw_grad_loss = False

    def __call__(
        self,
        model_output=None,
        data=None,
        dp_group=None,
        student_logits=None,
        data_format="thd",
    ):
        if student_logits is not None:
            raise AssertionError("OmniOPDReferenceKLLoss should own the logits callback")

        reference_kl = no_padding_2_padding(model_output[OMNIOPD_REFERENCE_KL_KEY], data)
        response_mask = data["response_mask"].bool()
        loss = reference_kl[response_mask].mean()
        assert loss.requires_grad
        self.saw_grad_loss = True
        metrics = {
            "omniopd/reference_kl_mean": reference_kl[response_mask].mean().detach().item(),
        }
        return loss, metrics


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


def make_training_worker(model_path: str, strategy: str, world_size: int):
    model_config = HFModelConfig(
        path=model_path,
        load_tokenizer=False,
        override_config={"attn_implementation": "sdpa"},
        use_remove_padding=True,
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
    tu.assign_non_tensor(
        data_td,
        global_batch_size=batch_size * world_size,
        use_remove_padding=model_config.get("use_remove_padding", False),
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
):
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
    batch = make_batch(model_config, engine_config, world_size)
    identity_metrics = ActorRolloutRefWorker.compute_omniopd_reference_identity_metrics(colocated_worker, batch)
    assert identity_metrics["omniopd_reference_identity_max_kl"].item() <= 1.0e-6
    assert identity_metrics["omniopd_reference_identity_max_logprob_diff"].item() <= 1.0e-5
    actor_before = snapshot_trainable_params(actor_worker.engine.module)
    ref_before = snapshot_trainable_params(ref_worker.engine.module)
    final_loss = ReferenceKlLoss()
    loss = OmniOPDReferenceKLLoss(
        actor_loss_fn=final_loss,
        reference_worker=ref_worker,
        distillation_config=SimpleNamespace(omniopd=SimpleNamespace(reference_kl=SimpleNamespace(token_chunk_size=64))),
    )
    ActorRolloutRefWorker.set_loss_fn(colocated_worker, loss)
    tu.assign_non_tensor(batch, mini_batch_size=batch.shape[0], epochs=1)
    start = time.perf_counter()
    output = ActorRolloutRefWorker.update_actor(colocated_worker, batch)
    actor_seconds = time.perf_counter() - start
    assert output is not None
    assert loss.reference_kl_seconds > 0.0
    assert actor_seconds > 0.0
    assert torch.cuda.max_memory_allocated() >= 0
    assert torch.cuda.max_memory_reserved() >= 0
    assert final_loss.saw_grad_loss
    assert trainable_param_delta(actor_worker.engine.module, actor_before).item() > 0.0
    assert not any_grad(ref_worker.engine.module)
    assert trainable_param_delta(ref_worker.engine.module, ref_before).item() == pytest.approx(0.0, abs=0.0)
    assert_no_full_vocab_payload(output, vocab_size=model_config.hf_config.vocab_size)
    metrics = tu.get(output, "metrics")
    assert "omniopd/reference_kl_seconds" in metrics
    assert "omniopd/reference_kl_mean" in metrics
    dist.barrier()
    dist.destroy_process_group()


def distributed_logsumexp(local_logits: torch.Tensor, group) -> torch.Tensor:
    local_max = local_logits.max(dim=-1).values
    global_max = local_max.clone()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)
    local_sum = (local_logits - global_max.unsqueeze(-1)).exp().sum(dim=-1)
    global_sum = local_sum.clone()
    dist.all_reduce(global_sum, op=dist.ReduceOp.SUM, group=group)
    return global_max + global_sum.log()


class VocabParallelReferenceKlFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student_logits: torch.Tensor, ref_logits: torch.Tensor, group) -> torch.Tensor:
        student_lse = distributed_logsumexp(student_logits, group)
        ref_lse = distributed_logsumexp(ref_logits, group)
        student_log_probs = student_logits - student_lse.unsqueeze(-1)
        ref_log_probs = ref_logits - ref_lse.unsqueeze(-1)
        student_probs = student_log_probs.exp()
        ref_probs = ref_log_probs.exp()
        ctx.save_for_backward(student_probs, ref_probs)
        local_kl = (ref_probs * (ref_log_probs - student_log_probs)).sum(dim=-1)
        output = local_kl.clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        student_probs, ref_probs = ctx.saved_tensors
        student_grad = grad_output.unsqueeze(-1) * (student_probs - ref_probs)
        return student_grad, None, None


def vocab_parallel_reference_forward_kl(student_logits: torch.Tensor, ref_logits: torch.Tensor, group) -> torch.Tensor:
    return VocabParallelReferenceKlFunction.apply(student_logits, ref_logits, group)


def test_reference_kl_loss_callback_uses_current_engine_layout():
    total_nnz = 5
    vocab_size = 11
    input_ids = torch.arange(total_nnz, dtype=torch.long)
    offsets = torch.tensor([0, total_nnz], dtype=torch.int64)
    micro_batch = TensorDict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(input_ids, offsets=offsets),
        },
        batch_size=[],
    )
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=False,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        distillation_logits_mode="reference_kl",
    )
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    engine.engine_config = SimpleNamespace(entropy_checkpointing=False, entropy_from_logits_with_chunking=False)
    output = SimpleNamespace(logits=torch.randn(1, total_nnz, vocab_size))
    output_args = {
        "input_ids_rmpad_rolled": torch.arange(total_nnz, dtype=torch.long).remainder(vocab_size),
        "temperature_rmpad": torch.ones(total_nnz),
    }
    seen = {}

    def callback(student_logits, data):
        seen["shape"] = student_logits.shape
        return {"reference_kl": torch.zeros(student_logits.shape[:2])}

    with patch(
        "verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits",
        return_value=torch.zeros(total_nnz),
    ):
        model_output = FSDPEngineWithLMHead.prepare_model_outputs(
            engine,
            output=output,
            output_args=output_args,
            micro_batch=micro_batch,
            logits_processor_func=callback,
        )

    assert seen["shape"] == (1, total_nnz, vocab_size)
    assert "reference_kl" in model_output
    assert model_output["reference_kl"].is_nested
    tu.assign_non_tensor(micro_batch, use_fused_kernels=True)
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


def test_megatron_reference_forward_kl_uses_vocab_parallel_all_reduce():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        pytest.skip("requires torchrun with WORLD_SIZE > 1")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip("requires CUDA devices for every torchrun rank")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    created_process_group = False
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        created_process_group = True
    try:
        rank = dist.get_rank()
        assert world_size == dist.get_world_size()
        assert VOCAB_SIZE % world_size == 0
        torch.manual_seed(103)
        batch_size = 2
        seq_len = 4
        shard_size = VOCAB_SIZE // world_size
        full_student = torch.randn(batch_size, seq_len, VOCAB_SIZE, device="cuda")
        full_ref = torch.randn(batch_size, seq_len, VOCAB_SIZE, device="cuda")
        dist.broadcast(full_student, src=0)
        dist.broadcast(full_ref, src=0)
        full_student = full_student.detach().requires_grad_(True)
        full_ref_log_probs = F.log_softmax(full_ref.detach(), dim=-1)
        full_student_log_probs = F.log_softmax(full_student, dim=-1)
        full_kl = (full_ref_log_probs.exp() * (full_ref_log_probs - full_student_log_probs)).sum(dim=-1)
        full_kl.sum().backward()
        shard_start = rank * shard_size
        shard_end = shard_start + shard_size
        local_student = full_student.detach()[..., shard_start:shard_end].clone().requires_grad_(True)
        local_ref = full_ref[..., shard_start:shard_end].detach().clone()
        parallel_kl = vocab_parallel_reference_forward_kl(local_student, local_ref, dist.group.WORLD)
        parallel_kl.sum().backward()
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
