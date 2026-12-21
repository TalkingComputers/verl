# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.utils.misc.config import omega_conf_to_dataclass

from .rollout import RolloutConfig

__all__ = [
    "DistillationLossConfig",
    "DistillationTeacherModelConfig",
    "OmniOPDAgentContextConfig",
    "OmniOPDChunkingConfig",
    "OmniOPDTeacherRolloutConfig",
    "OmniOPDVerifierConfig",
    "OmniOPDScoringConfig",
    "OmniOPDReferenceKLConfig",
    "OmniOPDConfig",
    "DistillationConfig",
]

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DISTILLATION_TEACHER_SIGNAL_SAMPLE_LOGPROB = "sample_logprob"
DISTILLATION_TEACHER_SIGNAL_TOPK_LOGPROBS = "topk_logprobs"
DISTILLATION_TEACHER_SIGNAL_ROLLOUT_VERIFICATION = "rollout_verification"
OMNIOPD_AGENT_CONTEXT_SINGLE_TURN = "single_turn"
OMNIOPD_AGENT_CONTEXT_MESSAGE_SPANS = "message_spans"
OMNIOPD_TOOL_SCHEMA_POLICY_NONE = "none"
OMNIOPD_TOOL_SCHEMA_POLICY_ACTIVE = "active"
OMNIOPD_TOOL_SCHEMA_POLICY_ALL = "all"
OMNIOPD_RESPONSE_ROLE_ASSISTANT_TEXT = "assistant_text"
OMNIOPD_RESPONSE_ROLE_ASSISTANT_TOOL_CALL = "assistant_tool_call"
OMNIOPD_RESPONSE_ROLE_TOOL_RESPONSE = "tool_response"


@dataclass
class DistillationLossConfig(BaseConfig):
    """Configuration for distillation loss settings.

    loss_mode (str):
        Distillation loss function to use.
    topk (int, optional):
        Number of top tokens to consider for top-k distillation losses.
    use_task_rewards (bool):
        Whether to include task rewards alongside distillation loss.
    distillation_loss_coef (float):
        Coefficient for distillation loss when combined with task rewards.
    loss_max_clamp (float, optional):
        Maximum value to clamp distillation loss. If None, no clamping is applied.
    log_prob_min_clamp (float, optional):
        Minimum value to clamp log probabilities for stability, e.g., log q - log p where p or q are
        very close to zero. If None, no clamping is applied.
    tail_mass_eps (float):
        Minimum student probability mass assigned to the aggregate tail bucket for
        ``forward_kl_topk_tail`` numerical stability.
    use_policy_gradient (bool):
        Whether to incorporate distillation loss as a reward, as done
        by https://thinkingmachines.ai/blog/on-policy-distillation/. Use loss_mode=k1 or kl for
        reverse-KL policy gradients. The non-negative single-token losses abs, mse, k2, k3,
        and low_var_kl are rejected in this mode.
        Otherwise, distillation loss is directly backpropagated as a supervised loss,
        as in https://arxiv.org/abs/2306.13649. Recommended to use loss_mode=k3 or forward_kl_topk.
    policy_loss_mode (str):
        Name of the policy loss to use when use_policy_gradient is true.
    clip_ratio (float):
        PPO clipping ratio for policy loss.
    clip_ratio_low (float):
        Lower bound for PPO clipping ratio.
    clip_ratio_high (float):
        Upper bound for PPO clipping ratio.
    loss_settings (DistillationLossSettings, optional):
        Runtime-populated settings based on loss_mode. Not set by user.
    """

    loss_mode: str = "k3"
    topk: Optional[int] = 128
    use_task_rewards: bool = True
    distillation_loss_coef: float = 1.0
    reference_kl_coef: float = 0.1
    loss_max_clamp: Optional[float] = 10.0
    log_prob_min_clamp: Optional[float] = -10.0
    tail_mass_eps: float = 1e-6

    # Chunked top-K log-probs (opt-in, avoids [B, T, V] log_softmax buffer
    # at long context). Consumed by teacher-top-k forward KL loss modes.
    # Default ``False`` to preserve short-context performance (chunked path
    # has ~6x time overhead at N=14K, V=152K). Set ``True`` when hitting OOM
    # at long context (>=64K tokens, V=152K) where the baseline path OOMs.
    use_chunked_topk: bool = False
    # Tokens per chunk along (B*T) when ``use_chunked_topk=True``. Larger
    # chunks reduce kernel-launch overhead but increase per-chunk memory;
    # smaller chunks reduce per-chunk memory but increase kernel-launch
    # overhead (saved-tensor total stays constant either way).
    chunked_topk_chunk_size: int = 4096

    use_policy_gradient: bool = False
    policy_loss_mode: str = "vanilla"
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    # Store distillation loss settings for computing the specified loss_mode
    # Not set by user, populated at runtime
    loss_settings: Optional[dict] = None

    def __post_init__(self):
        """Resolve the loss settings and validate the selected update mode."""
        self._mutable_fields.add("loss_settings")
        from verl.trainer.distillation.losses import DistillationLossSettings, get_distillation_loss_settings

        self.loss_settings: DistillationLossSettings = get_distillation_loss_settings(self.loss_mode)

        if self.policy_loss_mode != "vanilla":
            raise NotImplementedError(
                f"Only vanilla policy loss is currently supported when use_policy_gradient is True, "
                f"but got {self.policy_loss_mode}."
            )

        if self.use_policy_gradient and self.loss_settings.use_topk:
            print(
                f"WARNING: {self.loss_mode} is most effective as a supervised distillation loss "
                "(use_policy_gradient=False). With policy gradient, the update uses only the sampled"
                " token's logprob ∇logπ(a), so the top-k distributional signal (how non-sampled logits "
                "should move) is largely unused."
            )

        if self.use_policy_gradient and self.loss_mode in ("abs", "mse", "k2", "k3", "low_var_kl"):
            raise ValueError(
                f"Using {self.loss_mode} with use_policy_gradient=True does not give the reverse-KL policy gradient. "
                "Use loss_mode='k1' or 'kl' for reverse-KL policy-gradient distillation."
            )

        if not self.use_policy_gradient and self.loss_mode in ("k1", "kl"):
            raise ValueError(
                f"Directly backpropagating {self.loss_mode} loss is incorrect since its gradient"
                " wrt model weights does not depend on teacher log probabilities."
                " Set use_policy_gradient=True for k1 or kl."
            )

        if self.loss_mode == "forward_kl_topk_tail":
            if self.log_prob_min_clamp is not None:
                raise ValueError(
                    "forward_kl_topk_tail requires log_prob_min_clamp=None. Clamping individual top-k "
                    "log probabilities changes their probability mass and breaks the coarse-grained KL definition."
                )
            if not 0.0 < self.tail_mass_eps < 1.0:
                raise ValueError(f"tail_mass_eps must be in (0, 1), but got {self.tail_mass_eps}.")


@dataclass
class OmniOPDChunkingConfig(BaseConfig):
    max_chunks: int = 10
    token_count: int = 50

    def validate(self) -> None:
        if self.max_chunks <= 0:
            raise ValueError("chunking.max_chunks must be greater than 0")
        if self.token_count <= 0:
            raise ValueError("chunking.token_count must be greater than 0")


@dataclass
class OmniOPDAgentContextConfig(BaseConfig):
    mode: str = OMNIOPD_AGENT_CONTEXT_SINGLE_TURN
    allowed_agent_names: list[str] = field(default_factory=lambda: ["single_turn_agent"])
    include_tool_results: bool = True
    audit_token_roles: list[str] = field(default_factory=lambda: [OMNIOPD_RESPONSE_ROLE_ASSISTANT_TEXT])
    require_prefix_spans: bool = False
    max_prefix_messages: int = 64
    tool_schema_policy: str = OMNIOPD_TOOL_SCHEMA_POLICY_NONE
    include_multimodal_context: bool = False

    def validate(self) -> None:
        supported_modes = {OMNIOPD_AGENT_CONTEXT_SINGLE_TURN, OMNIOPD_AGENT_CONTEXT_MESSAGE_SPANS}
        if self.mode not in supported_modes:
            raise ValueError("agent_context.mode must be single_turn or message_spans")
        if not self.allowed_agent_names:
            raise ValueError("agent_context.allowed_agent_names must not be empty")
        if any(not isinstance(agent_name, str) or not agent_name for agent_name in self.allowed_agent_names):
            raise ValueError("agent_context.allowed_agent_names entries must be non-empty strings")
        supported_roles = {
            OMNIOPD_RESPONSE_ROLE_ASSISTANT_TEXT,
            OMNIOPD_RESPONSE_ROLE_ASSISTANT_TOOL_CALL,
            OMNIOPD_RESPONSE_ROLE_TOOL_RESPONSE,
        }
        if not self.audit_token_roles:
            raise ValueError("agent_context.audit_token_roles must not be empty")
        invalid_roles = sorted(set(self.audit_token_roles) - supported_roles)
        if invalid_roles:
            raise ValueError(f"agent_context.audit_token_roles contains unsupported roles: {invalid_roles}")
        if self.max_prefix_messages <= 0:
            raise ValueError("agent_context.max_prefix_messages must be greater than 0")
        supported_tool_schema_policies = {
            OMNIOPD_TOOL_SCHEMA_POLICY_NONE,
            OMNIOPD_TOOL_SCHEMA_POLICY_ACTIVE,
            OMNIOPD_TOOL_SCHEMA_POLICY_ALL,
        }
        if self.tool_schema_policy not in supported_tool_schema_policies:
            raise ValueError("agent_context.tool_schema_policy must be none, active, or all")
        if self.mode == OMNIOPD_AGENT_CONTEXT_MESSAGE_SPANS and not self.require_prefix_spans:
            raise ValueError("agent_context.message_spans mode requires require_prefix_spans=True")
        if "tool_agent" in self.allowed_agent_names and self.mode != OMNIOPD_AGENT_CONTEXT_MESSAGE_SPANS:
            raise ValueError("agent_context.tool_agent requires mode=message_spans")


@dataclass
class OmniOPDTeacherRolloutConfig(BaseConfig):
    rollouts_per_chunk: int = 10
    temperature: float = 1.0
    top_p: float = 1.0
    ignore_eos: bool = False
    require_exact_length: bool = False
    concurrency: int = 32
    concurrency_by_key: dict[str, int] = field(default_factory=dict)
    request_timeout: float = 300.0
    max_attempts: int = 3
    retry_delay: float = 2.0
    prefix_cache_max_entries: int = 8192
    continuation_provider_path: Optional[str] = None
    continuation_provider_name: str = "DefaultVerlTeacherContinuationProvider"
    continuation_provider_kwargs: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if self.rollouts_per_chunk <= 0:
            raise ValueError("teacher_rollout.rollouts_per_chunk must be greater than 0")
        if self.temperature < 0.0:
            raise ValueError("teacher_rollout.temperature must be non-negative")
        if self.top_p <= 0.0 or self.top_p > 1.0:
            raise ValueError("teacher_rollout.top_p must be in (0.0, 1.0]")
        if self.concurrency <= 0:
            raise ValueError("teacher_rollout.concurrency must be greater than 0")
        if any(value <= 0 for value in self.concurrency_by_key.values()):
            raise ValueError("teacher_rollout.concurrency_by_key values must be greater than 0")
        if self.request_timeout <= 0.0:
            raise ValueError("teacher_rollout.request_timeout must be greater than 0")
        if self.max_attempts <= 0:
            raise ValueError("teacher_rollout.max_attempts must be greater than 0")
        if self.retry_delay < 0.0:
            raise ValueError("teacher_rollout.retry_delay must be non-negative")
        if self.prefix_cache_max_entries <= 0:
            raise ValueError("teacher_rollout.prefix_cache_max_entries must be greater than 0")
        if not self.continuation_provider_name:
            raise ValueError("teacher_rollout.continuation_provider_name must not be empty")


@dataclass
class OmniOPDVerifierConfig(BaseConfig):
    timeout: float = 300.0
    max_attempts: int = 1
    retry_delay: float = 2.0
    path: Optional[str] = None
    name: str = "verify_omniopd_chunk"
    kwargs: dict[str, object] = field(default_factory=dict)

    def validate_for_omniopd_chunk(self) -> None:
        if not self.path:
            raise ValueError("distillation.omniopd.verifier.path must be set for omniopd_chunk")
        if self.timeout <= 0.0:
            raise ValueError("verifier.timeout must be greater than 0")
        if self.max_attempts <= 0:
            raise ValueError("verifier.max_attempts must be greater than 0")
        if self.retry_delay < 0.0:
            raise ValueError("verifier.retry_delay must be non-negative")
        if not self.name:
            raise ValueError("verifier.name must not be empty")


@dataclass
class OmniOPDScoringConfig(BaseConfig):
    smoothing_alpha: float = 1.0

    def validate(self) -> None:
        if self.smoothing_alpha <= 0.0:
            raise ValueError("scoring.smoothing_alpha must be greater than 0")


@dataclass
class OmniOPDReferenceKLConfig(BaseConfig):
    token_chunk_size: int = 2048
    identity_probe_max_kl: float = 1.0e-6
    identity_probe_max_logprob_diff: float = 1.0e-5
    enable_megatron: bool = False

    def validate_for_omniopd_chunk(self) -> None:
        if self.token_chunk_size <= 0:
            raise ValueError("reference_kl.token_chunk_size must be greater than 0")
        if not math.isfinite(self.identity_probe_max_kl) or self.identity_probe_max_kl < 0.0:
            raise ValueError("reference_kl.identity_probe_max_kl must be non-negative and finite")
        if not math.isfinite(self.identity_probe_max_logprob_diff) or self.identity_probe_max_logprob_diff < 0.0:
            raise ValueError("reference_kl.identity_probe_max_logprob_diff must be non-negative and finite")


@dataclass
class OmniOPDConfig(BaseConfig):
    agent_context: OmniOPDAgentContextConfig = field(default_factory=OmniOPDAgentContextConfig)
    chunking: OmniOPDChunkingConfig = field(default_factory=OmniOPDChunkingConfig)
    teacher_rollout: OmniOPDTeacherRolloutConfig = field(default_factory=OmniOPDTeacherRolloutConfig)
    verifier: OmniOPDVerifierConfig = field(default_factory=OmniOPDVerifierConfig)
    scoring: OmniOPDScoringConfig = field(default_factory=OmniOPDScoringConfig)
    reference_kl: OmniOPDReferenceKLConfig = field(default_factory=OmniOPDReferenceKLConfig)

    def validate_for_omniopd_chunk(self) -> None:
        self.agent_context.validate()
        self.chunking.validate()
        self.teacher_rollout.validate()
        self.verifier.validate_for_omniopd_chunk()
        self.scoring.validate()
        self.reference_kl.validate_for_omniopd_chunk()


@dataclass
class DistillationTeacherModelConfig(BaseConfig):
    """Configuration for on-policy distillation teacher.

    key (str, optional):
        Identifier to route examples to the teacher model in multi-teacher setting.
    model_path (str, optional):
        Model path for the teacher model. Can be a local path or a Hugging Face model
    inference (RolloutConfig):
        Rollout configuration for the teacher model inference during distillation.
    num_replicas (int):
        Number of inference replicas of this teacher to launch. Each replica occupies
        `per_replica_world_size` GPUs (= inference.data_parallel_size *
        inference.tensor_model_parallel_size * inference.pipeline_model_parallel_size),
        so the teacher's total GPU footprint is
        `num_replicas * per_replica_world_size`.
    """

    _mutable_fields = BaseConfig._mutable_fields | {"num_replicas", "key"}

    key: Optional[str] = None
    model_path: Optional[str] = None
    inference: RolloutConfig = field(default_factory=RolloutConfig)
    num_replicas: Optional[int] = 0

    @property
    def per_replica_world_size(self) -> int:
        return (
            self.inference.tensor_model_parallel_size
            * self.inference.data_parallel_size
            * self.inference.pipeline_model_parallel_size
        )

    @property
    def world_size(self) -> int:
        return self.num_replicas * self.per_replica_world_size

    def check_configured(self):
        if self.model_path is None:
            raise ValueError("model_path must be specified for distillation teacher model config.")
        if self.key is None:
            raise ValueError("key must be specified for distillation teacher model config.")
        if self.num_replicas is None:
            raise ValueError("num_replicas must be specified for distillation teacher model config.")

    def validate_and_prepare_for_distillation(
        self,
        use_topk: bool,
        topk: Optional[int],
        teacher_signal: object,
        teacher_rollout_tokens: Optional[int] = None,
    ) -> None:
        teacher_signal_value = getattr(teacher_signal, "value", teacher_signal)
        if teacher_signal_value == DISTILLATION_TEACHER_SIGNAL_ROLLOUT_VERIFICATION:
            if teacher_rollout_tokens is None:
                raise ValueError("teacher_rollout_tokens must be set for rollout verification")
            if teacher_rollout_tokens <= 0:
                raise ValueError("teacher_rollout_tokens must be greater than 0")
            self.inference.response_length = teacher_rollout_tokens
            max_model_len = self.inference.max_model_len
            rollout_prompt_length = self.inference.prompt_length
            rollout_response_length = self.inference.response_length
            required_context_len = rollout_prompt_length + rollout_response_length
            if max_model_len is not None and required_context_len > max_model_len:
                raise ValueError(
                    "Distillation teacher rollout verification requires room for the student prompt and the "
                    f"teacher rollout response, but got {rollout_prompt_length=}, {rollout_response_length=}, "
                    f"{required_context_len=}, {max_model_len=}."
                )
            return
        if teacher_signal_value not in {
            DISTILLATION_TEACHER_SIGNAL_SAMPLE_LOGPROB,
            DISTILLATION_TEACHER_SIGNAL_TOPK_LOGPROBS,
        }:
            raise ValueError(f"Unsupported distillation teacher signal: {teacher_signal_value}")
        max_model_len = self.inference.max_model_len
        student_prompt_length = self.inference.prompt_length
        student_response_length = self.inference.response_length
        required_context_len = student_prompt_length + student_response_length + 1
        if max_model_len is not None and required_context_len > max_model_len:
            raise ValueError(
                "Distillation teacher inference requires room for the student prompt, the full student "
                f"response, and one generated token, but got {student_prompt_length=}, "
                f"{student_response_length=}, {required_context_len=}, {max_model_len=}."
            )
        self.inference.prompt_length = self.inference.prompt_length + self.inference.response_length
        self.inference.response_length = 1
        self._validate_topk_logprobs(use_topk=use_topk, topk=topk)

    def _validate_topk_logprobs(self, use_topk: bool, topk: Optional[int]) -> None:
        if not use_topk:
            return
        if topk is None:
            raise ValueError("topk must be specified when use_topk is True.")

        engine_name = self.inference.name
        engine_kwargs = self.inference.engine_kwargs
        match engine_name:
            case "vllm":
                vllm_engine_kwargs = dict(engine_kwargs.get("vllm", {}))
                max_logprobs = vllm_engine_kwargs.get("max_logprobs")
                if max_logprobs is None:
                    vllm_engine_kwargs["max_logprobs"] = topk
                    max_logprobs = topk
                if max_logprobs < topk:
                    raise ValueError(
                        f"VLLM max_logprobs ({max_logprobs}) must be >= distillation_loss topk "
                        f"({topk}) to enable distillation loss computation."
                    )
                engine_kwargs["vllm"] = vllm_engine_kwargs
            case "sglang":
                # SGLang's top_logprobs_num is a per-request parameter, so there is no
                # engine-boot cap to align (unlike vLLM's max_logprobs). The async
                # server translates sampling_params["prompt_logprobs"] into
                # return_logprob + logprob_start_len=0 + top_logprobs_num at call time.
                pass
            case _:
                raise NotImplementedError(
                    f"DistillationTeacherModelConfig does not support inference engine {engine_name}"
                )


@dataclass
class DistillationConfig(BaseConfig):
    """Configuration for on-policy distillation.

    enabled (bool):
        Whether on-policy distillation is enabled.
    n_gpus_per_node (int):
        Number of GPUs per node in the teacher resource pool.
    nnodes (int):
        Number of nodes in the teacher resource pool.
    teacher_models (dict[str, TeacherModelConfig]):
        Configurations for teacher models used for multi-teacher distillation.
    teacher_key (str):
        Key to route examples to the appropriate teacher model in multi-teacher setups. Should correspond to a field in
        the data proto, e.g., data_source.
    distillation_loss (DistillationLossConfig):
    Configuration for distillation loss settings.

    NOTE: The `teacher_model` entry is in the `teacher_models` dict by default.
    Since it is popped when other teacher entries are added, using `teacher_model` as
    one of several keys silently drops it. For example, the following CLI overrides result
    in ONLY `teacher_model2` being used:

    ```bash
    distillation.teacher_models.teacher_model.key=openai/gsm8k
    distillation.teacher_models.teacher_model.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    Instead, give the first teacher a different name:

    ```bash
    +distillation.teacher_models.teacher_model1.key=openai/gsm8k
    +distillation.teacher_models.teacher_model1.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    """

    _mutable_fields = BaseConfig._mutable_fields | {"teacher_models", "n_gpus_per_node", "nnodes"}

    enabled: bool = False
    n_gpus_per_node: int = 0
    nnodes: int = 0
    teacher_models: dict[str, DistillationTeacherModelConfig] = field(default_factory=dict)
    teacher_key: str = "data_source"
    distillation_loss: DistillationLossConfig = field(default_factory=DistillationLossConfig)
    omniopd: OmniOPDConfig = field(default_factory=OmniOPDConfig)

    def __post_init__(self):
        if not self.enabled:
            return

        loss_settings = self.distillation_loss.loss_settings
        teacher_signal = loss_settings.teacher_signal
        teacher_signal_value = getattr(teacher_signal, "value", teacher_signal)
        if teacher_signal_value == DISTILLATION_TEACHER_SIGNAL_ROLLOUT_VERIFICATION:
            self.omniopd.validate_for_omniopd_chunk()
            if self.distillation_loss.use_policy_gradient:
                raise ValueError("omniopd_chunk requires distillation.distillation_loss.use_policy_gradient=False")
            beta = self.distillation_loss.reference_kl_coef
            if not math.isfinite(beta) or beta < 0.0:
                raise ValueError("distillation.distillation_loss.reference_kl_coef must be non-negative and finite")
            if self.omniopd.teacher_rollout.continuation_provider_path is not None:
                if self.n_gpus_per_node != 0 or self.nnodes != 0:
                    raise ValueError(
                        "external OmniOPD teacher provider requires distillation.n_gpus_per_node=0 and "
                        "distillation.nnodes=0"
                    )
                self.teacher_models = {}
                return

        self.teacher_models = self._resolve_teacher_models()
        teacher_world_size_sum = 0
        for teacher_model in self.teacher_models.values():
            teacher_model.validate_and_prepare_for_distillation(
                use_topk=self.distillation_loss.loss_settings.use_topk,
                topk=self.distillation_loss.topk,
                teacher_signal=teacher_signal,
                teacher_rollout_tokens=(
                    self.omniopd.chunking.token_count
                    if teacher_signal_value == DISTILLATION_TEACHER_SIGNAL_ROLLOUT_VERIFICATION
                    else None
                ),
            )
            teacher_world_size_sum += teacher_model.world_size
        total_pool_size = self.n_gpus_per_node * self.nnodes
        if teacher_world_size_sum != total_pool_size:
            raise ValueError(
                f"Sum of teacher (num_replicas * per_replica_world_size) ({teacher_world_size_sum}) must match "
                f"the distillation resource pool size "
                f"({self.n_gpus_per_node=} * {self.nnodes=} = {total_pool_size})."
            )

    def _resolve_teacher_models(self) -> dict[str, DistillationTeacherModelConfig]:
        assert "teacher_model" in self.teacher_models
        if len(self.teacher_models) == 1:
            # Single teacher occupies the entire teacher resource pool.
            teacher_model = self.teacher_models["teacher_model"]
            inference = teacher_model.inference
            per_replica = (
                inference.tensor_model_parallel_size
                * inference.data_parallel_size
                * inference.pipeline_model_parallel_size
            )
            pool_size = self.n_gpus_per_node * self.nnodes
            if pool_size % per_replica != 0:
                raise ValueError(
                    f"Single teacher's per_replica_world_size ({per_replica}) must divide the distillation "
                    f"resource pool size ({self.n_gpus_per_node=} * {self.nnodes=} = {pool_size})."
                )
            teacher_model.num_replicas = pool_size // per_replica
            teacher_model.key = "default"
        else:
            # Multiple teachers: remove default single teacher config
            self.teacher_models.pop("teacher_model")

        # Teacher models dict is keyed by teacher_key instead of YAML entry name
        teacher_models = {}
        for teacher_config in self.teacher_models.values():
            teacher_config = omega_conf_to_dataclass(teacher_config, dataclass_type=DistillationTeacherModelConfig)
            teacher_config.check_configured()
            if teacher_config.key in teacher_models:
                raise ValueError(f"Duplicate teacher key {teacher_config.key} found in teacher models.")
            teacher_models[teacher_config.key] = teacher_config
        return teacher_models
