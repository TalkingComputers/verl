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

import json
import math
import os
from collections.abc import Mapping
from typing import Any

import ray
from omegaconf import DictConfig
from transfer_queue import KVBatchMeta

from verl.experimental.omniopd.reference_kl import ensure_omniopd_reference_kl_strategy_supported
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.distillation.losses import (
    DistillationLossSettings,
    DistillationTeacherSignal,
    get_distillation_loss_settings,
)
from verl.utils.misc.fs import copy, local_mkdir_safe, makedirs


def is_omniopd_enabled(config: DictConfig) -> bool:
    distillation_config = config.get("distillation")
    if distillation_config is None or not distillation_config.enabled:
        return False
    loss_settings = get_distillation_loss_settings(distillation_config.distillation_loss.loss_mode)
    return loss_settings.teacher_signal == DistillationTeacherSignal.ROLLOUT_VERIFICATION


def validate_omniopd_trainer_config(
    config: DictConfig,
    loss_settings: DistillationLossSettings,
    has_actor_rollout_ref_worker: bool,
    has_initial_actor_reference_policy: bool,
    actor_dp_size: int,
    required_batch_multiple: int,
) -> None:
    if loss_settings.teacher_signal != DistillationTeacherSignal.ROLLOUT_VERIFICATION:
        return
    if not config.trainer.get("use_v1", False):
        raise ValueError("omniopd_chunk requires trainer.use_v1=True")
    if config.trainer.v1.trainer_mode != "sync":
        raise ValueError("omniopd_chunk requires trainer.v1.trainer_mode=sync")
    threshold = config.trainer.v1.sampler.max_off_policy_threshold
    if type(threshold) is not int or threshold != 1:
        raise ValueError("omniopd_chunk requires trainer.v1.sampler.max_off_policy_threshold=1")
    actor = config.actor_rollout_ref.actor
    if actor.ppo_epochs != 1:
        raise ValueError("omniopd_chunk requires actor_rollout_ref.actor.ppo_epochs=1")
    if config.trainer.v1.get("sync", {}).get("parameter_sync_step", 1) != 1:
        raise ValueError("omniopd_chunk requires trainer.v1.sync.parameter_sync_step=1")
    if actor.ppo_mini_batch_size != config.data.train_batch_size:
        raise ValueError("omniopd_chunk requires actor.ppo_mini_batch_size equal to data.train_batch_size")
    if actor.loss_agg_mode != loss_settings.required_loss_agg_mode:
        raise ValueError("omniopd_chunk requires actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum")
    if config.trainer.get("rollout_data_dir", None):
        raise ValueError("omniopd_chunk does not support trainer.rollout_data_dir")
    if not has_actor_rollout_ref_worker:
        raise ValueError("omniopd_chunk requires ActorRolloutRefWorker")
    if not has_initial_actor_reference_policy:
        raise ValueError("omniopd_chunk requires the reference policy to be the frozen initial actor checkpoint")
    ensure_omniopd_reference_kl_strategy_supported(
        actor.strategy,
        allow_megatron=bool(config.distillation.omniopd.reference_kl.get("enable_megatron", False)),
        actor_pipeline_size=actor.get("megatron", {}).get("pipeline_model_parallel_size", 1),
        reference_pipeline_size=config.actor_rollout_ref.get("ref", {})
        .get("megatron", {})
        .get("pipeline_model_parallel_size", 1),
    )
    if config.actor_rollout_ref.model.get("use_fused_kernels", False):
        raise ValueError("omniopd_chunk reference KL requires actor_rollout_ref.model.use_fused_kernels=False")
    if actor_dp_size <= 0 or required_batch_multiple <= 0:
        raise ValueError("omniopd trainer batch invariants must be positive")
    batch_size = actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n
    if batch_size % actor_dp_size or batch_size % required_batch_multiple:
        raise ValueError("omniopd_chunk requires one global actor minibatch divisible by the trainer batch multiple")


def has_initial_actor_reference_policy_config(config: DictConfig) -> bool:
    ref_config = config.actor_rollout_ref.get("ref", None)
    if ref_config is None:
        return False
    lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    return lora_rank <= 0 and config.actor_rollout_ref.model.get("lora_adapter_path", None) is None


def materialize_remote_value(value: Any) -> Any:
    if isinstance(value, ray.ObjectRef):
        return ray.get(value)
    if not isinstance(value, Mapping) and hasattr(value, "get") and callable(value.get):
        return value.get()
    if isinstance(value, list | tuple):
        values = [materialize_remote_value(item) for item in value]
        return values[0] if len(values) == 1 else values
    return value


def get_worker_policy_fingerprint(actor_rollout_ref_wg: RayWorkerGroup, policy_name: str) -> str:
    fingerprint_call = getattr(actor_rollout_ref_wg, "compute_omniopd_policy_fingerprint", None)
    if not callable(fingerprint_call):
        raise ValueError("omniopd reference identity probe requires ActorRolloutRefWorker")
    fingerprint = materialize_remote_value(fingerprint_call(policy_name))
    if isinstance(fingerprint, list | tuple):
        fingerprint_values = list(fingerprint)
        if not fingerprint_values or any(value != fingerprint_values[0] for value in fingerprint_values):
            raise ValueError("omniopd reference policy probe exceeded tolerance")
        fingerprint = fingerprint_values[0]
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("omniopd checkpoint metadata is malformed")
    return fingerprint


def get_worker_reference_identity_metrics(
    actor_rollout_ref_wg: RayWorkerGroup,
    probe_batch: KVBatchMeta,
) -> dict[str, float]:
    identity_call = getattr(actor_rollout_ref_wg, "compute_omniopd_reference_identity_metrics", None)
    if not callable(identity_call):
        raise ValueError("omniopd reference identity probe requires ActorRolloutRefWorker")
    metrics = materialize_remote_value(identity_call(probe_batch))
    items = metrics if isinstance(metrics, list | tuple) else [metrics]
    pairs = [
        (float(item["omniopd_reference_identity_max_kl"]), float(item["omniopd_reference_identity_max_logprob_diff"]))
        for item in items
        if item is not None
    ]
    if not pairs or not all(math.isfinite(value) for pair in pairs for value in pair):
        raise ValueError("omniopd reference policy probe requires finite metrics from output ranks")
    return {
        "omniopd/reference_identity_max_kl": max(pair[0] for pair in pairs),
        "omniopd/reference_identity_max_logprob_diff": max(pair[1] for pair in pairs),
    }


def validate_reference_identity_metrics(metrics: dict[str, float], max_kl: float, max_logprob_diff: float) -> None:
    for key, limit in (
        ("omniopd/reference_identity_max_kl", max_kl),
        ("omniopd/reference_identity_max_logprob_diff", max_logprob_diff),
    ):
        if not math.isfinite(metrics[key]) or not math.isfinite(limit) or limit < 0 or metrics[key] > limit:
            raise ValueError(f"omniopd reference policy probe exceeded tolerance or returned a nonfinite value: {key}")


def prove_omniopd_initial_reference_policy(
    actor_rollout_ref_wg: RayWorkerGroup,
    probe_batch: KVBatchMeta,
    is_resume: bool,
    initial_actor_fingerprint: str | None,
    reference_fingerprint: str | None,
    max_kl: float,
    max_logprob_diff: float,
) -> dict[str, float]:
    if not all(math.isfinite(limit) and limit >= 0 for limit in (max_kl, max_logprob_diff)):
        raise ValueError("omniopd reference identity probe thresholds must be non-negative and finite")
    if len(probe_batch) <= 0:
        raise ValueError("omniopd reference identity probe requires non-empty batch")
    if is_resume:
        if not initial_actor_fingerprint:
            raise ValueError("omniopd resume requires initial actor reference fingerprint")
        if reference_fingerprint != initial_actor_fingerprint:
            raise ValueError("omniopd reference policy must match the initial actor fingerprint")
        live_reference_fingerprint = get_worker_policy_fingerprint(actor_rollout_ref_wg, "reference")
        if live_reference_fingerprint != initial_actor_fingerprint:
            raise ValueError("omniopd live reference policy must match checkpoint fingerprint")
        return {
            "omniopd/reference_identity_max_kl": 0.0,
            "omniopd/reference_identity_max_logprob_diff": 0.0,
        }

    actor_fingerprint = get_worker_policy_fingerprint(actor_rollout_ref_wg, "actor")
    live_reference_fingerprint = get_worker_policy_fingerprint(actor_rollout_ref_wg, "reference")
    if actor_fingerprint != live_reference_fingerprint:
        raise ValueError("omniopd reference policy probe exceeded tolerance")
    metrics = get_worker_reference_identity_metrics(actor_rollout_ref_wg, probe_batch)
    validate_reference_identity_metrics(metrics, max_kl, max_logprob_diff)
    return metrics


def write_omniopd_checkpoint_metadata(
    local_global_step_folder: str,
    hdfs_global_step_folder: str | None,
    global_step: int,
    initial_actor_fingerprint: str,
    reference_fingerprint: str,
) -> None:
    if not initial_actor_fingerprint:
        raise ValueError("omniopd checkpoint metadata requires initial actor fingerprint")
    if not reference_fingerprint:
        raise ValueError("omniopd checkpoint metadata requires reference fingerprint")
    local_mkdir_safe(local_global_step_folder)
    metadata_path = os.path.join(local_global_step_folder, "omniopd_reference_metadata.json")
    metadata = {
        "global_step": global_step,
        "omniopd_initial_actor_fingerprint": initial_actor_fingerprint,
        "omniopd_reference_fingerprint": reference_fingerprint,
    }
    with open(metadata_path, "w") as metadata_file:
        json.dump(metadata, metadata_file, sort_keys=True)
    if hdfs_global_step_folder is not None:
        makedirs(hdfs_global_step_folder)
        copy(metadata_path, os.path.join(hdfs_global_step_folder, "omniopd_reference_metadata.json"))


def load_omniopd_checkpoint_metadata(global_step_folder: str) -> tuple[str, str]:
    metadata_path = os.path.join(global_step_folder, "omniopd_reference_metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError("omniopd reference metadata is missing from checkpoint")
    with open(metadata_path) as metadata_file:
        metadata = json.load(metadata_file)
    initial_actor_fingerprint = metadata.get("omniopd_initial_actor_fingerprint")
    reference_fingerprint = metadata.get("omniopd_reference_fingerprint")
    if not isinstance(initial_actor_fingerprint, str) or not isinstance(reference_fingerprint, str):
        raise ValueError("omniopd checkpoint metadata is malformed")
    return initial_actor_fingerprint, reference_fingerprint
