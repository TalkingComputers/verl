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

import time
from collections.abc import Callable
from typing import Any, Literal

import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu

OMNIOPD_REFERENCE_KL_KEY = "omniopd_reference_kl"


def get_distillation_logits_mode(
    data: TensorDict, *, use_fused_kernels: bool = False
) -> Literal["none", "topk_logprobs", "reference_kl"]:
    logits_mode = tu.get_non_tensor_data(data, key="distillation_logits_mode", default="none")
    if logits_mode == "reference_kl":
        if use_fused_kernels:
            raise ValueError("omniopd reference KL requires unfused logits")
        return "reference_kl"
    if logits_mode not in ("none", "topk_logprobs"):
        raise ValueError(
            f"Unsupported distillation_logits_mode={logits_mode!r}; expected one of "
            "['none', 'reference_kl', 'topk_logprobs']"
        )
    if logits_mode == "topk_logprobs" or tu.get_non_tensor_data(data, key="distillation_use_topk", default=False):
        return "topk_logprobs"
    return "none"


def ensure_omniopd_reference_kl_strategy_supported(
    strategy: str | None,
    allow_megatron: bool = False,
    *,
    actor_pipeline_size: int = 1,
    reference_pipeline_size: int = 1,
) -> None:
    supported_strategies = {"fsdp"}
    if allow_megatron:
        supported_strategies.add("megatron")
        if strategy == "megatron" and (actor_pipeline_size != 1 or reference_pipeline_size != 1):
            raise ValueError(
                "OmniOPD requires Megatron pipeline_model_parallel_size=1 for both actor and reference; "
                "only the final pipeline stage runs the nested reference forward"
            )
    if strategy not in supported_strategies:
        supported = ", ".join(sorted(supported_strategies))
        raise ValueError(
            f"omniopd_chunk reference KL supports only {supported} actor strategies until each backend has an "
            f"integrated actor/ref gate, got {strategy=}"
        )


class ReferenceForwardKLFunction(torch.autograd.Function):
    """Forward KL(pi_ref || pi_theta) over full-vocab logits with recompute-in-backward.

    A naive autograd graph through ``log_softmax`` retains fp32 probability
    tensors of shape (tokens, vocab) for every chunk until backward — tens of
    GiB for long sequences over a 250k vocabulary, regardless of chunk size.
    The analytic gradient wrt the student logits is ``p_theta - p_ref``, so
    backward only needs the raw logits chunks (views of buffers that autograd
    keeps alive anyway) and recomputes both softmaxes transiently.
    """

    @staticmethod
    def forward(ctx, student_chunk: torch.Tensor, reference_chunk: torch.Tensor) -> torch.Tensor:
        student_log_probs = torch.log_softmax(student_chunk.float(), dim=-1)
        reference_log_probs = torch.log_softmax(reference_chunk.float(), dim=-1)
        kl = (reference_log_probs.exp() * (reference_log_probs - student_log_probs)).sum(dim=-1)
        ctx.save_for_backward(student_chunk, reference_chunk)
        return kl

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        student_chunk, reference_chunk = ctx.saved_tensors
        student_probs = torch.softmax(student_chunk.float(), dim=-1)
        reference_probs = torch.softmax(reference_chunk.float(), dim=-1)
        grad_student = grad_output.unsqueeze(-1) * (student_probs - reference_probs)
        return grad_student.to(student_chunk.dtype), None


def compute_reference_forward_kl_full_vocab(
    student_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    token_chunk_size: int,
) -> torch.Tensor:
    """Compute forward KL between frozen reference and student logits over the full vocabulary."""
    if student_logits.shape != reference_logits.shape:
        raise ValueError(
            f"student and reference logits must have identical shape, got {student_logits.shape=} "
            f"and {reference_logits.shape=}"
        )
    if student_logits.ndim < 2:
        raise ValueError(f"logits must include a vocab dimension, got {student_logits.shape=}")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be greater than 0")

    output_shape = student_logits.shape[:-1]
    vocab_size = student_logits.shape[-1]
    student_rows = student_logits.reshape(-1, vocab_size)
    reference_rows = reference_logits.detach().reshape(-1, vocab_size)
    kl_rows = []
    for start in range(0, student_rows.shape[0], token_chunk_size):
        end = min(start + token_chunk_size, student_rows.shape[0])
        kl_rows.append(ReferenceForwardKLFunction.apply(student_rows[start:end], reference_rows[start:end]))
    return torch.cat(kl_rows, dim=0).reshape(output_shape)


def get_megatron_tensor_model_parallel_group():
    try:
        from megatron.core import parallel_state as mpu
    except ImportError:
        return None
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return None
    return mpu.get_tensor_model_parallel_group()


class VocabParallelReferenceForwardKLFunction(torch.autograd.Function):
    """Forward KL(pi_ref || pi_theta) over vocab-parallel logit shards.

    The cross-shard log-normalizer requires all-reduce collectives in the forward
    pass, which are not autograd-differentiable across ranks. Autograd through
    ``torch.distributed.all_reduce`` would therefore compute each shard's gradient
    as if the other shards' contribution to the normalizer were constant, which is
    incorrect. The analytic gradient of the forward KL wrt the student logits is
    the purely local ``p_theta - p_ref`` (both computed with the global softmax
    normalizer), so backward is defined explicitly and needs no collectives.
    """

    @staticmethod
    def forward(ctx, student_chunk: torch.Tensor, reference_chunk: torch.Tensor, tp_group) -> torch.Tensor:
        student = student_chunk.float()
        reference = reference_chunk.float()
        student_max = student.max(dim=-1, keepdim=True).values
        reference_max = reference.max(dim=-1, keepdim=True).values
        if tp_group is not None:
            torch.distributed.all_reduce(student_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)
            torch.distributed.all_reduce(reference_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)
        student_exp_sum = (student - student_max).exp().sum(dim=-1, keepdim=True)
        reference_exp_sum = (reference - reference_max).exp().sum(dim=-1, keepdim=True)
        if tp_group is not None:
            torch.distributed.all_reduce(student_exp_sum, op=torch.distributed.ReduceOp.SUM, group=tp_group)
            torch.distributed.all_reduce(reference_exp_sum, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        student_log_probs = student - student_max - student_exp_sum.log()
        reference_log_probs = reference - reference_max - reference_exp_sum.log()
        student_probs = student_log_probs.exp()
        reference_probs = reference_log_probs.exp()
        local_kl = (reference_probs * (reference_log_probs - student_log_probs)).sum(dim=-1)
        if tp_group is not None:
            torch.distributed.all_reduce(local_kl, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        ctx.save_for_backward(student_probs, reference_probs)
        ctx.student_dtype = student_chunk.dtype
        return local_kl

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        student_probs, reference_probs = ctx.saved_tensors
        grad_student = grad_output.unsqueeze(-1) * (student_probs - reference_probs)
        return grad_student.to(ctx.student_dtype), None, None


def compute_reference_forward_kl_vocab_parallel(
    student_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    token_chunk_size: int,
) -> torch.Tensor:
    if student_logits.shape != reference_logits.shape:
        raise ValueError(
            f"student and reference logits must have identical shape, got {student_logits.shape=} "
            f"and {reference_logits.shape=}"
        )
    if student_logits.ndim < 2:
        raise ValueError(f"logits must include a vocab-shard dimension, got {student_logits.shape=}")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be greater than 0")

    output_shape = student_logits.shape[:-1]
    vocab_shard_size = student_logits.shape[-1]
    student_rows = student_logits.reshape(-1, vocab_shard_size)
    reference_rows = reference_logits.detach().reshape(-1, vocab_shard_size)
    tp_group = get_megatron_tensor_model_parallel_group()
    if tp_group is None and torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "omniopd vocab-parallel reference KL could not resolve the Megatron tensor model parallel group in a "
            "distributed run; refusing to compute shard-local KL over partial vocab shards"
        )
    kl_rows = []
    for start in range(0, student_rows.shape[0], token_chunk_size):
        end = min(start + token_chunk_size, student_rows.shape[0])
        local_kl = VocabParallelReferenceForwardKLFunction.apply(
            student_rows[start:end], reference_rows[start:end], tp_group
        )
        kl_rows.append(local_kl)
    return torch.cat(kl_rows, dim=0).reshape(output_shape)


class OmniOPDReferenceKLProcessor:
    def __init__(self, actor_logits: torch.Tensor, token_chunk_size: int, backend: str | None):
        self.actor_logits = actor_logits
        self.token_chunk_size = token_chunk_size
        self.backend = backend
        self.reference_kl: torch.Tensor | None = None

    def __call__(
        self,
        model_output: dict[str, Any] | None = None,
        data=None,
        dp_group=None,
        student_logits: torch.Tensor | None = None,
        data_format: str = "thd",
    ):
        if student_logits is not None:
            with torch.enable_grad():
                if self.backend == "megatron":
                    self.reference_kl = compute_reference_forward_kl_vocab_parallel(
                        student_logits=self.actor_logits,
                        reference_logits=student_logits,
                        token_chunk_size=self.token_chunk_size,
                    )
                else:
                    self.reference_kl = compute_reference_forward_kl_full_vocab(
                        student_logits=self.actor_logits,
                        reference_logits=student_logits,
                        token_chunk_size=self.token_chunk_size,
                    )
            return {OMNIOPD_REFERENCE_KL_KEY: self.reference_kl}

        device = None
        if model_output is not None and OMNIOPD_REFERENCE_KL_KEY in model_output:
            value = model_output[OMNIOPD_REFERENCE_KL_KEY]
            device = value.values().device if value.is_nested else value.device
        device = device or self.actor_logits.device
        return torch.zeros((), device=device), {}


class OmniOPDReferenceKLLoss:
    def __init__(
        self,
        actor_loss_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]],
        reference_worker,
        distillation_config,
    ):
        self.actor_loss_fn = actor_loss_fn
        self.reference_worker = reference_worker
        self.token_chunk_size = int(distillation_config.omniopd.reference_kl.token_chunk_size)
        self.backend = getattr(getattr(reference_worker, "engine_config", None), "strategy", None)
        self.reference_kl_seconds = 0.0

    def __call__(
        self,
        model_output: dict[str, Any] | None = None,
        data=None,
        dp_group=None,
        student_logits: torch.Tensor | None = None,
        data_format: str = "thd",
    ):
        if student_logits is not None:
            processor = OmniOPDReferenceKLProcessor(
                actor_logits=student_logits,
                token_chunk_size=self.token_chunk_size,
                backend=self.backend,
            )
            start = time.perf_counter()
            saved_loss_fn = self.reference_worker.loss_fn
            saved_prepare_batch_fn = self.reference_worker.prepare_batch_fn
            try:
                self.reference_worker.set_loss_fn(processor)
                reference_data = data.copy()
                micro_batch_size_per_gpu = len(reference_data)
                if micro_batch_size_per_gpu <= 0:
                    raise ValueError("omniopd reference KL requires non-empty actor microbatch")
                tu.assign_non_tensor(
                    reference_data,
                    compute_loss=True,
                    disable_auto_offload=False,
                    distillation_logits_mode="reference_kl",
                    use_remove_padding=self.reference_worker.model_config.get("use_remove_padding", True),
                    use_dynamic_bsz=False,
                    max_token_len_per_gpu=self.reference_worker.engine_config.infer_max_token_len_per_gpu,
                    micro_batch_size_per_gpu=micro_batch_size_per_gpu,
                    use_fused_kernels=self.reference_worker.engine_config.use_fused_kernels,
                )
                self.reference_worker.infer_batch(reference_data)
            finally:
                self.reference_worker.set_loss_fn(saved_loss_fn, prepare_batch_fn=saved_prepare_batch_fn)
            self.reference_kl_seconds = time.perf_counter() - start
            if processor.reference_kl is None:
                raise RuntimeError("omniopd reference worker did not produce reference KL")
            return {OMNIOPD_REFERENCE_KL_KEY: processor.reference_kl}

        loss, metrics = self.actor_loss_fn(model_output=model_output, data=data, dp_group=dp_group)
        metrics["omniopd/reference_kl_seconds"] = self.reference_kl_seconds
        return loss, metrics
