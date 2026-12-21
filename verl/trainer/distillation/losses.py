# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import Any, Callable, Optional

import torch
from omegaconf import DictConfig
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.experimental.omniopd.reference_kl import OMNIOPD_REFERENCE_KL_KEY
from verl.trainer.distillation.tail_kl import compute_tail_bucket_kl
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor.padding import no_padding_2_padding
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


class DistillationTeacherSignal(str, Enum):
    SAMPLE_LOGPROB = "sample_logprob"
    TOPK_LOGPROBS = "topk_logprobs"
    ROLLOUT_VERIFICATION = "rollout_verification"


class DistillationLogitsMode(str, Enum):
    NONE = "none"
    TOPK_LOGPROBS = "topk_logprobs"
    REFERENCE_KL = "reference_kl"


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
    """

    names: str | list[str] = field(default_factory=list)
    teacher_signal: DistillationTeacherSignal = DistillationTeacherSignal.SAMPLE_LOGPROB
    logits_mode: DistillationLogitsMode = DistillationLogitsMode.NONE
    required_loss_agg_mode: str | None = None

    _mutable_fields = {"names"}

    def __post_init__(self):
        object.__setattr__(self, "names", [self.names] if isinstance(self.names, str) else self.names)
        try:
            object.__setattr__(self, "teacher_signal", DistillationTeacherSignal(self.teacher_signal))
        except ValueError as exc:
            raise ValueError(
                "teacher_signal must be one of sample_logprob, topk_logprobs, rollout_verification"
            ) from exc
        try:
            object.__setattr__(self, "logits_mode", DistillationLogitsMode(self.logits_mode))
        except ValueError as exc:
            raise ValueError("logits_mode must be one of none, topk_logprobs, reference_kl") from exc

    @property
    def use_topk(self) -> bool:
        return self.teacher_signal == DistillationTeacherSignal.TOPK_LOGPROBS

    @property
    def use_estimator(self) -> bool:
        return self.teacher_signal == DistillationTeacherSignal.SAMPLE_LOGPROB

    @property
    def requires_student_logits(self) -> bool:
        return self.logits_mode != DistillationLogitsMode.NONE


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with the given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def need_agent_loop_teacher_logprobs(config: DistillationConfig | None) -> bool:
    if config is None or not config.enabled:
        return False
    loss_settings = get_distillation_loss_settings(config.distillation_loss.loss_mode)
    return loss_settings.teacher_signal in {
        DistillationTeacherSignal.SAMPLE_LOGPROB,
        DistillationTeacherSignal.TOPK_LOGPROBS,
    }


def need_omniopd_rollout_verification(config: Any) -> bool:
    if hasattr(config, "distillation_loss"):
        distillation_config = config
    elif hasattr(config, "get"):
        distillation_config = config.get("distillation")
    else:
        distillation_config = config
    if distillation_config is None or not distillation_config.enabled:
        return False
    loss_settings = get_distillation_loss_settings(distillation_config.distillation_loss.loss_mode)
    return loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION


def need_streaming_reward_score(config: DistillationConfig | DictConfig | None) -> bool:
    if config is None or not need_omniopd_rollout_verification(config):
        return True
    distillation_config = config if hasattr(config, "distillation_loss") else config.distillation
    return bool(distillation_config.distillation_loss.use_task_rewards)


def need_distillation_teacher_pool(config: Any) -> bool:
    distillation_config = config.get("distillation") if hasattr(config, "get") else config
    if distillation_config is None or not distillation_config.enabled:
        return False
    loss_settings = get_distillation_loss_settings(distillation_config.distillation_loss.loss_mode)
    if loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION:
        return distillation_config.omniopd.teacher_rollout.continuation_provider_path is None
    return True


def need_omniopd_colocated_reference_policy(config: Any) -> bool:
    distillation_config = config.get("distillation") if hasattr(config, "get") else config
    if distillation_config is None or not distillation_config.enabled:
        return False
    loss_settings = get_distillation_loss_settings(distillation_config.distillation_loss.loss_mode)
    return loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION


def need_sampled_reference_logprobs(config: Any) -> bool:
    if config.algorithm.get("use_kl_in_reward", False) or config.actor_rollout_ref.actor.use_kl_loss:
        distillation_config = config.get("distillation")
        if distillation_config is not None and distillation_config.enabled:
            loss_settings = get_distillation_loss_settings(distillation_config.distillation_loss.loss_mode)
            if loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION:
                return bool(distillation_config.distillation_loss.use_task_rewards)
        return True
    return False


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    if response_mask.is_nested:
        distillation_losses_response = distillation_losses[response_mask.bool().to_padded_tensor(False)]
    else:
        distillation_losses_response = distillation_losses[response_mask.bool()]
    if distillation_losses_response.numel() == 0:
        return {
            "distillation/loss_min": Metric(AggregationType.MIN, float("inf")),
            "distillation/loss_max": Metric(AggregationType.MAX, float("-inf")),
        }
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: Optional[torch.Tensor],
    data_format: str,
    student_topk_log_probs: Optional[torch.Tensor] = None,
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Compute the topk loss in logit processor.

    ``quant_align_size``, ``pad_to_length_bucket``, ``cp_layout`` and ``local_cp_size`` are how the Megatron
    engine packed the student's inputs (low-precision alignment, static bucket padding, CP row layout,
    dynamic CP group size); the Megatron loss packs the teacher tensors with them.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    loss_mode = distillation_config.distillation_loss.loss_mode
    match config.strategy:
        # VeOmni uses FSDP2 internally, so its loss computation is identical to FSDP.
        case "fsdp" | "veomni" | "fsdp2":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            loss_functions = {
                "forward_kl_topk": fsdp_losses.compute_forward_kl_topk,
                "forward_kl_topk_tail": partial(fsdp_losses.compute_forward_kl_topk, include_tail=True),
            }
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            loss_functions = {
                "forward_kl_topk": megatron_losses.compute_forward_kl_topk,
                "forward_kl_topk_tail": partial(megatron_losses.compute_forward_kl_topk, include_tail=True),
            }
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")
    backend_kwargs = {}
    if config.strategy == "megatron":
        backend_kwargs = {
            "quant_align_size": quant_align_size,
            "pad_to_length_bucket": pad_to_length_bucket,
            "cp_layout": cp_layout,
            "local_cp_size": local_cp_size,
        }
        if min_local_rows is not None:
            backend_kwargs["min_local_rows"] = min_local_rows

    if loss_mode not in loss_functions:
        raise NotImplementedError(f"Unsupported top-k distillation loss mode: {loss_mode}")
    distillation_loss_fn = loss_functions[loss_mode]

    student_kwargs = {}
    if student_topk_log_probs is not None:
        student_kwargs["student_topk_log_probs"] = student_topk_log_probs
    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=data["teacher_logprobs"],
        teacher_topk_ids=data["teacher_ids"],
        config=distillation_config,
        data_format=data_format,
        **student_kwargs,
        **backend_kwargs,
    )

    student_values = student_logits if student_logits is not None else student_topk_log_probs
    if student_values is None:
        raise ValueError("Either student_logits or student_topk_log_probs must be provided")
    expected_shape = student_values.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict[str, torch.Tensor] | None = None,
    data: TensorDict | None = None,
    dp_group: torch.distributed.ProcessGroup | None = None,
    student_logits: torch.Tensor | None = None,
    student_topk_log_probs: torch.Tensor | None = None,
    data_format: str = "thd",
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
) -> dict[str, torch.Tensor] | tuple[torch.Tensor, dict[str, Any]]:
    """Loss function used both for distillation logits processors and final policy loss.
    - student_logits is not None, compute the configured logits-processor loss.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute distillation loss: (bsz, seqlen/cp_size)]
                   |
    [all gather distillation loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine distillation loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5
        quant_align_size, pad_to_length_bucket, cp_layout, local_cp_size: how the Megatron engine packed
            the student inputs, see ``compute_topk_loss``.

    Returns:
    - student_logits is not None, return the distillation loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    if data is None:
        raise ValueError("Distillation requires a micro batch")
    distillation_loss_config = distillation_config.distillation_loss

    # Called as logits processor
    if student_logits is not None or student_topk_log_probs is not None:
        loss_settings = get_distillation_loss_settings(distillation_loss_config.loss_mode)
        if loss_settings.logits_mode == DistillationLogitsMode.REFERENCE_KL:
            raise ValueError("omniopd_chunk requires colocated reference KL loss wrapper")
        return compute_topk_loss(
            config,
            distillation_config,
            data,
            student_logits,
            data_format,
            student_topk_log_probs=student_topk_log_probs,
            quant_align_size=quant_align_size,
            min_local_rows=min_local_rows,
            pad_to_length_bucket=pad_to_length_bucket,
            cp_layout=cp_layout,
            local_cp_size=local_cp_size,
        )

    # Called as final policy loss
    if model_output is None:
        raise ValueError("Distillation policy loss requires model output")
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
    if not distillation_loss_config.use_task_rewards and not distillation_loss_config.use_policy_gradient:
        distill_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)
        return distill_loss, distill_metrics

    policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    if distillation_loss_config.use_task_rewards:
        policy_loss += distill_loss * distillation_loss_config.distillation_loss_coef
    else:
        policy_loss = distill_loss
    policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    loss_settings = get_distillation_loss_settings(loss_config.loss_mode)
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = data["response_mask"]
    loss_agg_mode = config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(distillation_losses=distillation_losses, response_mask=response_mask)
    )
    if (
        loss_config.loss_max_clamp is not None
        and loss_settings.teacher_signal != DistillationTeacherSignal.ROLLOUT_VERIFICATION
    ):
        # clamping min is for k1 loss which can be negative
        distillation_losses = distillation_losses.clamp(
            min=-loss_config.loss_max_clamp,
            max=loss_config.loss_max_clamp,
        )

    # global batch info for loss aggregation
    if loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION:
        batch_info = {"dp_size": data["dp_size"], "global_batch_size": data["global_batch_size"]}
    else:
        batch_info = config.global_batch_info
        batch_info["dp_size"] = data["dp_size"]
        batch_info["batch_num_tokens"] = data["batch_num_tokens"]
        batch_info["global_batch_size"] = data["global_batch_size"]
        batch_info["loss_scale_factor"] = config.loss_scale_factor

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by
        # https://thinkingmachines.ai/blog/on-policy-distillation/.
        policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
        for k, v in batch_info.items():
            loss_config.global_batch_info[k] = v
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        old_log_prob = data["old_log_probs"]
        if old_log_prob.is_nested:
            old_log_prob = data["old_log_probs"].to_padded_tensor(0.0)
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(False)
        rollout_is_weights = data.get("rollout_is_weights", None)
        distillation_loss, pg_metrics = policy_loss_fn(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=-distillation_losses.detach(),
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=loss_config,
            rollout_is_weights=rollout_is_weights,
        )
        pg_metrics = {f"distillation/{k[len('actor/') :]}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(False)
        distillation_loss = agg_loss(
            loss_mat=distillation_losses,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **batch_info,
        )

    return distillation_loss, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(
        names=["forward_kl_topk", "forward_kl_topk_tail"],
        teacher_signal=DistillationTeacherSignal.TOPK_LOGPROBS,
        logits_mode=DistillationLogitsMode.TOPK_LOGPROBS,
    )
)
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute forward KL distillation loss and related metrics using top-k log probabilities.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    overlap_count = model_output.get("overlap_count")
    overlap_token_advantage = model_output.get("overlap_token_advantage")
    tail_loss = model_output.get("tail_loss")
    loss_mode = distillation_config.distillation_loss.loss_mode
    if overlap_count is not None and overlap_token_advantage is not None:
        overlap_count = no_padding_2_padding(overlap_count, data)
        overlap_token_advantage = no_padding_2_padding(overlap_token_advantage, data)
    if tail_loss is not None:
        tail_loss = no_padding_2_padding(tail_loss, data)
    elif loss_mode == "forward_kl_topk_tail":
        # Non-fused FSDP/Megatron paths return tail_loss and take the branch above.
        # A fused top-k engine may return only the truncated loss and probability
        # masses, so this fallback adds the missing tail term without changing the
        # teacher payload or materializing full logits. Its student_mass must be
        # differentiable; metric-only masses cannot carry the tail gradient and
        # are rejected by the guard below.
        if torch.is_grad_enabled() and distillation_losses.requires_grad and not student_mass.requires_grad:
            raise RuntimeError(
                "forward_kl_topk_tail requires differentiable student_mass from the fused engine; "
                "disable fused kernels or update the fused top-k kernel to preserve its mass gradient."
            )
        tail_loss = compute_tail_bucket_kl(
            student_topk_mass=student_mass,
            teacher_topk_mass=teacher_mass,
            tail_mass_eps=distillation_config.distillation_loss.tail_mass_eps,
        )
        distillation_losses = distillation_losses + tail_loss
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    overlap_metrics = {}
    if overlap_count is not None and overlap_token_advantage is not None:
        assert overlap_count.shape == overlap_token_advantage.shape == response_mask_bool.shape
        valid_overlap_count = overlap_count[response_mask_bool]
        k = distillation_config.distillation_loss.topk
        assert k is not None
        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016):
        # overlap ratio and average teacher-token KL contribution on overlapped tokens.
        overlap_metrics["distillation/overlap_ratio"] = (valid_overlap_count.float().mean() / k).item()
        overlap_position_mask = response_mask_bool & (overlap_count > 0)
        if overlap_position_mask.any():
            overlap_metrics["distillation/overlap_token_advantage"] = (
                overlap_token_advantage[overlap_position_mask].mean().item()
            )
        else:
            overlap_metrics["distillation/overlap_token_advantage"] = 0.0

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
        **overlap_metrics,
    }

    if tail_loss is not None:
        valid_tail_loss = tail_loss[response_mask_bool]
        valid_topk_loss = (distillation_losses - tail_loss)[response_mask_bool]
        distillation_metrics.update(
            {
                "distillation/topk_loss": valid_topk_loss.mean().item(),
                "distillation/tail_loss": valid_tail_loss.mean().item(),
                "distillation/teacher_tail_mass": (1.0 - teacher_mass).clamp_min(0.0).mean().item(),
                "distillation/student_tail_mass": (1.0 - student_mass).clamp_min(0.0).mean().item(),
            }
        )

    # The existing truncated objective can be negative because its top-k masses
    # are not normalized. Tail-aware KL is already a valid coarse-grained KL.
    if loss_mode == "forward_kl_topk":
        distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(
        names=["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"],
        teacher_signal=DistillationTeacherSignal.SAMPLE_LOGPROB,
        logits_mode=DistillationLogitsMode.NONE,
    )
)
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Uses the kl_penalty function from core_algos which supports various KL divergence
    estimators: "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3".

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    teacher_log_probs = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert teacher_log_probs.shape == student_log_probs.shape == response_mask_bool.shape

    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_losses = kl_penalty(
        logprob=student_log_probs, ref_logprob=teacher_log_probs, kl_penalty=loss_config.loss_mode
    )
    # Since k1 can be negative, log the mean absolute loss.
    metrics = {
        "distillation/abs_loss": Metric(AggregationType.MEAN, distillation_losses[response_mask_bool].abs().mean()),
    }
    return distillation_losses, metrics


def align_omniopd_response_tensor(tensor: torch.Tensor, response_width: int, noop_value: int) -> torch.Tensor:
    """Align a TQ-stored response-shaped tensor to the microbatch response width.

    OmniOPD tensors are stored per sample at the build-time batch response width,
    while model outputs are padded to the widest response inside each microbatch.
    Positions beyond a sample's generated response are noop-valued by
    construction, so truncation is only legal when the dropped region is all
    noop; anything else is a layout bug and fails closed.
    """
    padded = tensor.to_padded_tensor(noop_value) if tensor.is_nested else tensor
    if padded.ndim != 2:
        raise ValueError(f"omniopd response tensors must have shape [batch, response], got {padded.shape=}")
    if padded.shape[1] > response_width:
        dropped = padded[:, response_width:]
        if (dropped != noop_value).any():
            raise ValueError("omniopd response tensor carries data beyond the model response width")
        return padded[:, :response_width]
    if padded.shape[1] < response_width:
        filler = padded.new_full((padded.shape[0], response_width - padded.shape[1]), noop_value)
        return torch.cat([padded, filler], dim=1)
    return padded


@register_distillation_loss(
    DistillationLossSettings(
        names=["omniopd_chunk"],
        teacher_signal=DistillationTeacherSignal.ROLLOUT_VERIFICATION,
        logits_mode=DistillationLogitsMode.REFERENCE_KL,
        required_loss_agg_mode="seq-mean-token-sum",
    )
)
def compute_omniopd_chunk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    loss_config = distillation_config.distillation_loss
    if loss_config.use_policy_gradient:
        raise ValueError("omniopd_chunk requires distillation.distillation_loss.use_policy_gradient=False")
    if loss_config.reference_kl_coef < 0.0:
        raise ValueError("distillation.distillation_loss.reference_kl_coef must be non-negative")
    for key in (
        "log_probs",
        OMNIOPD_REFERENCE_KL_KEY,
    ):
        if key not in model_output:
            raise KeyError(key)
    for key in ("omniopd_chunk_ids", "omniopd_chunk_targets", "omniopd_audited_mask"):
        if key not in data:
            raise KeyError(key)

    log_probs = no_padding_2_padding(model_output["log_probs"], data)
    reference_kl = no_padding_2_padding(model_output[OMNIOPD_REFERENCE_KL_KEY], data)
    response_width = log_probs.shape[1]
    response_mask = align_omniopd_response_tensor(data["response_mask"], response_width, 0).bool()
    chunk_ids = align_omniopd_response_tensor(data["omniopd_chunk_ids"], response_width, -1)
    audited_mask = align_omniopd_response_tensor(data["omniopd_audited_mask"], response_width, 0)
    chunk_targets = data["omniopd_chunk_targets"]
    if chunk_targets.is_nested:
        chunk_targets = chunk_targets.to_padded_tensor(0.0)
    log_probs = log_probs.to(dtype=torch.float32)
    chunk_ids = chunk_ids.to(device=log_probs.device, dtype=torch.long)
    chunk_targets = chunk_targets.to(device=log_probs.device, dtype=torch.float32)
    audited_mask = audited_mask.to(device=log_probs.device, dtype=torch.bool)
    response_mask = response_mask.to(device=log_probs.device)
    reference_kl = reference_kl.to(device=log_probs.device, dtype=torch.float32)

    if log_probs.shape != reference_kl.shape or log_probs.shape != response_mask.shape:
        raise ValueError(
            f"omniopd_chunk expected matching response shapes, got {log_probs.shape=}, "
            f"{reference_kl.shape=}, and {response_mask.shape=}"
        )
    if chunk_ids.shape != log_probs.shape or audited_mask.shape != log_probs.shape:
        raise ValueError(f"omniopd tensors must match response shape, got {chunk_ids.shape=} and {audited_mask.shape=}")
    if chunk_targets.ndim != 2 or chunk_targets.shape[0] != log_probs.shape[0]:
        raise ValueError(f"omniopd_chunk_targets must have shape [batch, max_chunks], got {chunk_targets.shape=}")
    valid_audited_mask = response_mask & audited_mask
    invalid_audited = valid_audited_mask & ((chunk_ids < 0) | (chunk_ids >= chunk_targets.shape[1]))
    if invalid_audited.any():
        raise ValueError("audited omniopd tokens require valid chunk ids")

    gathered_targets = chunk_targets.gather(dim=1, index=chunk_ids.clamp(min=0, max=chunk_targets.shape[1] - 1))
    anchor_mask = response_mask & ~audited_mask
    audited_losses = -log_probs * gathered_targets * valid_audited_mask.to(log_probs.dtype)
    anchor_losses = loss_config.reference_kl_coef * reference_kl * anchor_mask.to(log_probs.dtype)
    losses = audited_losses + anchor_losses

    response_token_count = response_mask.sum().clamp_min(1)
    audited_token_count = valid_audited_mask.sum()
    anchor_token_count = anchor_mask.sum()
    # Metrics cross the Ray boundary back to a CPU-only driver, so every entry
    # must be a float or a Metric (which converts tensors to floats on append);
    # live CUDA tensors fail deserialization on the driver.
    metrics = {
        "omniopd/audited_token_count": Metric(AggregationType.SUM, audited_token_count),
        "omniopd/anchor_token_count": Metric(AggregationType.SUM, anchor_token_count),
        "omniopd/audited_token_ratio": (audited_token_count.float() / response_token_count).detach().item(),
    }
    if valid_audited_mask.any():
        metrics["omniopd/audited_target_mean"] = gathered_targets[valid_audited_mask].mean().detach().item()
        metrics["omniopd/audited_loss_mean"] = audited_losses[valid_audited_mask].mean().detach().item()
    else:
        metrics["omniopd/audited_target_mean"] = 0.0
        metrics["omniopd/audited_loss_mean"] = 0.0
    if anchor_mask.any():
        metrics["omniopd/reference_kl_mean"] = reference_kl[anchor_mask].mean().detach().item()
        metrics["omniopd/reference_kl_max"] = Metric(AggregationType.MAX, reference_kl[anchor_mask].max())
        metrics["omniopd/reference_kl_anchor_loss_mean"] = anchor_losses[anchor_mask].mean().detach().item()
    else:
        metrics["omniopd/reference_kl_mean"] = 0.0
        metrics["omniopd/reference_kl_max"] = Metric(AggregationType.MAX, 0.0)
        metrics["omniopd/reference_kl_anchor_loss_mean"] = 0.0

    return losses, metrics
