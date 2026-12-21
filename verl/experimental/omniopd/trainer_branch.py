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

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from omegaconf import DictConfig
from transfer_queue import KVBatchMeta
from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.rollout import OmniOPDRolloutBuilder
from verl.experimental.omniopd.teacher_provider import TeacherClientRouter, load_teacher_continuation_provider
from verl.experimental.omniopd.teacher_rollout import OmniOPDTeacherRolloutManager
from verl.experimental.omniopd.tq_payload import OmniOPDAsyncRunner, compute_omniopd_fields
from verl.experimental.omniopd.trainer_validation import (
    get_worker_policy_fingerprint,
    prove_omniopd_initial_reference_policy,
)
from verl.trainer.distillation import (
    DistillationLossSettings,
    DistillationTeacherSignal,
    need_distillation_teacher_pool,
    need_sampled_reference_logprobs,
)
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler import marked_timer
from verl.workers.config import DistillationConfig
from verl.workers.rollout.llm_server import LLMServerClient

if TYPE_CHECKING:
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer


def create_omniopd_rollout_builder(
    config: DictConfig,
    tokenizer: PreTrainedTokenizerBase,
    teacher_client: dict[str, LLMServerClient] | None,
    loss_settings: DistillationLossSettings,
    has_colocated_reference_policy: bool,
    has_initial_actor_reference_policy: bool,
    resolved_config: DistillationConfig | None = None,
) -> OmniOPDRolloutBuilder | None:
    if loss_settings.teacher_signal != DistillationTeacherSignal.ROLLOUT_VERIFICATION:
        return None
    rollout_correction = config.algorithm.get("rollout_correction")
    if rollout_correction and rollout_correction.get("bypass_mode", False):
        raise ValueError("omniopd_chunk requires actor entropy; disable algorithm.rollout_correction.bypass_mode")
    if not has_colocated_reference_policy:
        raise ValueError("omniopd_chunk requires colocated reference policy for exact reference-policy forward KL")
    if not has_initial_actor_reference_policy:
        raise ValueError("omniopd_chunk requires the reference policy to be the frozen initial actor checkpoint")
    router = None
    if need_distillation_teacher_pool(config):
        if teacher_client is None:
            raise ValueError("default OmniOPD teacher provider requires teacher_client")
        if resolved_config is None:
            resolved_config = omega_conf_to_dataclass(config.distillation)
        router = TeacherClientRouter(resolved_config.teacher_models, teacher_client, resolved_config.teacher_key)
    teacher_rollout_config = config.distillation.omniopd.teacher_rollout
    continuation_provider = load_teacher_continuation_provider(
        provider_path=teacher_rollout_config.continuation_provider_path,
        provider_name=teacher_rollout_config.continuation_provider_name,
        provider_kwargs=teacher_rollout_config.continuation_provider_kwargs,
        teacher_concurrency=teacher_rollout_config.concurrency,
        teacher_concurrency_by_key=teacher_rollout_config.concurrency_by_key,
        teacher_route_keys=router.route_keys() if router is not None else None,
        prefix_cache_max_entries=teacher_rollout_config.prefix_cache_max_entries,
        apply_chat_template_kwargs=config.data.get("apply_chat_template_kwargs", {}),
    )
    teacher_rollout_manager = OmniOPDTeacherRolloutManager(
        router,
        continuation_provider=continuation_provider,
        request_timeout=teacher_rollout_config.request_timeout,
        max_attempts=teacher_rollout_config.max_attempts,
        retry_delay=teacher_rollout_config.retry_delay,
    )
    return OmniOPDRolloutBuilder(config, tokenizer, teacher_rollout_manager)


def validate_omniopd_same_policy_samples(
    batch_tags: Sequence[Mapping[str, object]],
    expected_policy_version: int,
) -> None:
    for tag in batch_tags:
        if tag.get("is_padding", False):
            continue
        for key in ("global_steps", "min_global_steps", "max_global_steps"):
            if key not in tag:
                raise KeyError(key)
        if tag["global_steps"] is None or tag["min_global_steps"] is None or tag["max_global_steps"] is None:
            raise ValueError("omniopd_chunk requires non-null same-policy version tags")
        min_global_steps = int(tag["min_global_steps"])
        max_global_steps = int(tag["max_global_steps"])
        if min_global_steps != max_global_steps or max_global_steps != expected_policy_version:
            raise ValueError("omniopd_chunk requires strict same-policy replay samples")


def build_omniopd_required_metadata_keys(config: DictConfig) -> tuple[str, ...]:
    keys = ["data_source", "raw_prompt"]
    teacher_key = config.distillation.get("teacher_key", None)
    if teacher_key:
        keys.append(str(teacher_key))
    output = []
    for key in keys:
        if key not in output:
            output.append(key)
    return tuple(output)


def run_omniopd_after_sample(
    trainer: "PPOTrainer",
    batch: KVBatchMeta,
    metrics: dict[str, object],
    timing_raw: dict[str, object],
    rollout_builder: OmniOPDRolloutBuilder,
    async_runner: OmniOPDAsyncRunner | None,
    teacher_key: str | None,
    required_metadata_keys: Sequence[str],
) -> KVBatchMeta:
    if rollout_builder is None:
        raise ValueError("omniopd builder is required")
    if async_runner is None:
        raise ValueError("omniopd async runner is required")
    # Sync-mode weight-version convention: rollout servers are stamped with the
    # version synced at the end of the previous step (on_init_end stamps step 0),
    # so strictly on-policy samples for step N carry version N - 1. This matches
    # the trainer's own staleness metric, which defines zero staleness as
    # max_global_steps == global_steps - 1.
    validate_omniopd_same_policy_samples(batch_tags=batch.tags, expected_policy_version=trainer.global_steps - 1)
    use_task_rewards = bool(trainer.config.distillation.distillation_loss.use_task_rewards)
    if use_task_rewards and trainer.reward_loop_manager.reward_loop_worker_handles is None:
        with marked_timer("reward", timing_raw, color="yellow"):
            batch = trainer._compute_reward_colocate(batch, metrics=metrics)
    batch = trainer._balance_batch(batch, metrics=metrics)
    actor_config = trainer.config.actor_rollout_ref
    update_size = actor_config.actor.ppo_mini_batch_size * actor_config.rollout.n
    if trainer.config.trainer.critic_warmup <= trainer.global_steps and len(batch.tags) != update_size:
        raise ValueError("omniopd_chunk requires exactly one actor update per balanced rollout batch")
    prove_omniopd_reference_identity(trainer, batch, metrics)
    with marked_timer("old_log_prob", timing_raw, color="blue"):
        batch = trainer._compute_old_log_prob(batch, metrics=metrics)
    with marked_timer("omniopd_tensor_build", timing_raw):
        batch = compute_omniopd_fields(
            rollout_builder=rollout_builder,
            async_runner=async_runner,
            batch=batch,
            metrics=metrics,
            teacher_key=teacher_key,
            required_metadata_keys=required_metadata_keys,
        )
    if use_task_rewards:
        if need_sampled_reference_logprobs(trainer.config):
            with marked_timer("ref", timing_raw, color="olive"):
                batch = trainer._compute_ref_log_prob(batch, metrics=metrics)
        if trainer.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = trainer._compute_values(batch, metrics=metrics)
        with marked_timer("adv", timing_raw, color="brown"):
            batch = trainer._compute_advantage(batch, metrics=metrics)
        if trainer.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = trainer._update_critic(batch, metrics=metrics)
    if trainer.config.trainer.critic_warmup <= trainer.global_steps:
        with marked_timer("update_actor", timing_raw, color="red"):
            batch = trainer._update_actor(batch, metrics=metrics)
    if "omniopd_tensor_build" in timing_raw:
        metrics["omniopd/timing/tensor_build_seconds"] = timing_raw["omniopd_tensor_build"]
    return batch


def prove_omniopd_reference_identity(trainer: "PPOTrainer", batch: KVBatchMeta, metrics: dict[str, object]) -> None:
    if trainer.omniopd_reference_identity_proven:
        return
    is_resume = getattr(trainer, "omniopd_resumed_from_checkpoint", False)
    if not is_resume:
        actor_fingerprint = get_worker_policy_fingerprint(trainer.actor_rollout_wg, "actor")
        reference_fingerprint = get_worker_policy_fingerprint(trainer.actor_rollout_wg, "reference")
        if actor_fingerprint != reference_fingerprint:
            raise ValueError("omniopd reference policy must match the initial actor fingerprint")
        trainer.omniopd_initial_actor_fingerprint = actor_fingerprint
        trainer.omniopd_reference_fingerprint = reference_fingerprint
    proof_metrics = prove_omniopd_initial_reference_policy(
        actor_rollout_ref_wg=trainer.actor_rollout_wg,
        probe_batch=batch,
        is_resume=is_resume,
        initial_actor_fingerprint=trainer.omniopd_initial_actor_fingerprint,
        reference_fingerprint=trainer.omniopd_reference_fingerprint,
        max_kl=trainer.config.distillation.omniopd.reference_kl.identity_probe_max_kl,
        max_logprob_diff=trainer.config.distillation.omniopd.reference_kl.identity_probe_max_logprob_diff,
    )
    metrics.update(proof_metrics)
    trainer.omniopd_reference_identity_proven = True
