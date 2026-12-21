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

import importlib.util
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from omegaconf import DictConfig, OmegaConf

from verl.trainer.distillation.losses import (
    DISTILLATION_LOSS_REGISTRY,
    DISTILLATION_SETTINGS_REGISTRY,
    DistillationLogitsMode,
    DistillationLossSettings,
    DistillationTeacherSignal,
    get_distillation_loss_fn,
    get_distillation_loss_settings,
    need_agent_loop_teacher_logprobs,
    need_omniopd_rollout_verification,
    register_distillation_loss,
)
from verl.trainer.ppo.utils import need_reference_policy, need_teacher_policy
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
    OmniOPDAgentContextConfig,
    OmniOPDChunkingConfig,
    OmniOPDConfig,
    OmniOPDReferenceKLConfig,
    OmniOPDScoringConfig,
    OmniOPDTeacherRolloutConfig,
    OmniOPDVerifierConfig,
    RolloutConfig,
)


def make_rollout_config(prompt_length: int = 8, response_length: int = 4) -> RolloutConfig:
    return RolloutConfig(
        name="vllm",
        prompt_length=prompt_length,
        response_length=response_length,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        max_model_len=128,
    )


def make_teacher_model(prompt_length: int = 8, response_length: int = 4) -> DistillationTeacherModelConfig:
    return DistillationTeacherModelConfig(
        model_path="teacher-model",
        inference=make_rollout_config(prompt_length=prompt_length, response_length=response_length),
        num_replicas=1,
    )


def make_omniopd_config(
    agent_context: OmniOPDAgentContextConfig | None = None,
    teacher_rollout: OmniOPDTeacherRolloutConfig | None = None,
    chunking: OmniOPDChunkingConfig | None = None,
    verifier: OmniOPDVerifierConfig | None = None,
    scoring: OmniOPDScoringConfig | None = None,
    reference_kl: OmniOPDReferenceKLConfig | None = None,
) -> OmniOPDConfig:
    return OmniOPDConfig(
        agent_context=agent_context or OmniOPDAgentContextConfig(),
        chunking=chunking or OmniOPDChunkingConfig(),
        teacher_rollout=teacher_rollout or OmniOPDTeacherRolloutConfig(),
        verifier=verifier or OmniOPDVerifierConfig(path="tests.fake_verifier"),
        scoring=scoring or OmniOPDScoringConfig(),
        reference_kl=reference_kl or OmniOPDReferenceKLConfig(),
    )


def make_distillation_config(
    loss_mode: str = "omniopd_chunk",
    distillation_loss: DistillationLossConfig | None = None,
    teacher_model: DistillationTeacherModelConfig | None = None,
    omniopd: OmniOPDConfig | None = None,
    n_gpus_per_node: int = 1,
    nnodes: int = 1,
) -> DistillationConfig:
    return DistillationConfig(
        enabled=True,
        n_gpus_per_node=n_gpus_per_node,
        nnodes=nnodes,
        teacher_models={"teacher_model": teacher_model or make_teacher_model()},
        distillation_loss=distillation_loss
        or DistillationLossConfig(loss_mode=loss_mode, use_policy_gradient=loss_mode in ("k1", "kl")),
        omniopd=omniopd or make_omniopd_config(),
    )


def test_distillation_settings_stay_single_source_in_losses() -> None:
    topk_settings = get_distillation_loss_settings("forward_kl_topk")
    estimator_settings = get_distillation_loss_settings("k3")
    omniopd_settings = get_distillation_loss_settings("omniopd_chunk")

    assert get_distillation_loss_settings("forward_kl_topk_tail") is topk_settings
    assert topk_settings.teacher_signal is DistillationTeacherSignal.TOPK_LOGPROBS
    assert topk_settings.logits_mode is DistillationLogitsMode.TOPK_LOGPROBS
    assert topk_settings.use_topk is True
    assert topk_settings.use_estimator is False
    assert estimator_settings.teacher_signal is DistillationTeacherSignal.SAMPLE_LOGPROB
    assert estimator_settings.logits_mode is DistillationLogitsMode.NONE
    assert estimator_settings.use_topk is False
    assert estimator_settings.use_estimator is True
    assert omniopd_settings.teacher_signal is DistillationTeacherSignal.ROLLOUT_VERIFICATION
    assert omniopd_settings.logits_mode is DistillationLogitsMode.REFERENCE_KL
    assert omniopd_settings.required_loss_agg_mode == "seq-mean-token-sum"
    assert omniopd_settings.requires_student_logits is True
    assert importlib.util.find_spec("verl.trainer.distillation.metadata") is None
    assert importlib.util.find_spec("verl.trainer.distillation.registry") is None


def test_distillation_callable_registry_stays_in_losses() -> None:
    assert get_distillation_loss_fn("forward_kl_topk") is DISTILLATION_LOSS_REGISTRY["forward_kl_topk"]
    assert get_distillation_loss_fn("forward_kl_topk_tail") is DISTILLATION_LOSS_REGISTRY["forward_kl_topk"]
    assert get_distillation_loss_fn("k3") is DISTILLATION_LOSS_REGISTRY["k3"]
    assert get_distillation_loss_fn("omniopd_chunk") is DISTILLATION_LOSS_REGISTRY["omniopd_chunk"]


def test_distillation_callable_registration_stores_settings_once() -> None:
    name = f"unit_temp_distillation_loss_{uuid4().hex}"
    settings = DistillationLossSettings(
        names=name,
        teacher_signal="sample_logprob",
        logits_mode="none",
    )

    @register_distillation_loss(settings)
    def temp_loss(config, distillation_config, model_output, data):
        raise AssertionError("unexpected call")

    assert get_distillation_loss_fn(name) is temp_loss
    assert get_distillation_loss_settings(name) is settings
    assert DISTILLATION_SETTINGS_REGISTRY[name] is settings


@pytest.mark.parametrize("topk_mode", ["forward_kl_topk", "forward_kl_topk_tail"])
def test_need_agent_loop_teacher_logprobs_false_for_rollout_verification(topk_mode: str) -> None:
    sample_config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={"teacher_model": make_teacher_model()},
        distillation_loss=DistillationLossConfig(loss_mode="k3"),
    )
    topk_config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={"teacher_model": make_teacher_model()},
        distillation_loss=DistillationLossConfig(loss_mode=topk_mode, log_prob_min_clamp=None, topk=4),
    )
    omniopd_config = make_distillation_config()

    assert need_agent_loop_teacher_logprobs(None) is False
    assert need_agent_loop_teacher_logprobs(DistillationConfig(enabled=False)) is False
    assert need_agent_loop_teacher_logprobs(sample_config) is True
    assert need_agent_loop_teacher_logprobs(topk_config) is True
    assert need_agent_loop_teacher_logprobs(omniopd_config) is False


def test_need_omniopd_rollout_verification_detects_rollout_verification() -> None:
    sample_config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={"teacher_model": make_teacher_model()},
        distillation_loss=DistillationLossConfig(loss_mode="k3"),
    )
    omniopd_config = make_distillation_config()

    assert need_omniopd_rollout_verification(None) is False
    assert need_omniopd_rollout_verification(DistillationConfig(enabled=False)) is False
    assert need_omniopd_rollout_verification(sample_config) is False
    assert need_omniopd_rollout_verification(omniopd_config) is True


def test_omniopd_builtin_teacher_sets_rollout_tokens_without_prompt_rewrite() -> None:
    teacher_model = make_teacher_model(prompt_length=11, response_length=7)
    config = make_distillation_config(
        teacher_model=teacher_model,
        omniopd=make_omniopd_config(chunking=OmniOPDChunkingConfig(token_count=13)),
    )

    prepared_teacher = config.teacher_models["default"]
    assert prepared_teacher.inference.prompt_length == 11
    assert prepared_teacher.inference.response_length == 13


def test_omniopd_builtin_teacher_rejects_rollout_over_max_model_len() -> None:
    teacher_model = make_teacher_model(prompt_length=11, response_length=7)
    teacher_model.inference.max_model_len = 23

    with pytest.raises(ValueError, match="rollout verification requires room"):
        make_distillation_config(
            teacher_model=teacher_model,
            omniopd=make_omniopd_config(chunking=OmniOPDChunkingConfig(token_count=13)),
        )


def test_existing_prompt_logprob_teacher_rewrite_is_unchanged() -> None:
    config = make_distillation_config(
        loss_mode="k3",
        distillation_loss=DistillationLossConfig(loss_mode="k3"),
        teacher_model=make_teacher_model(prompt_length=11, response_length=7),
        omniopd=OmniOPDConfig(chunking=OmniOPDChunkingConfig(max_chunks=0, token_count=0)),
    )

    prepared_teacher = config.teacher_models["default"]
    assert prepared_teacher.inference.prompt_length == 18
    assert prepared_teacher.inference.response_length == 1


def test_omniopd_config_requires_verifier_path_when_active() -> None:
    with pytest.raises(ValueError, match="distillation.omniopd.verifier.path must be set for omniopd_chunk"):
        make_distillation_config(omniopd=OmniOPDConfig())
    with pytest.raises(ValueError, match="distillation.omniopd.verifier.path must be set for omniopd_chunk"):
        make_distillation_config(omniopd=OmniOPDConfig(verifier=OmniOPDVerifierConfig(path="")))


def test_omniopd_config_rejects_policy_gradient() -> None:
    with pytest.raises(
        ValueError,
        match="omniopd_chunk requires distillation.distillation_loss.use_policy_gradient=False",
    ):
        make_distillation_config(
            distillation_loss=DistillationLossConfig(loss_mode="omniopd_chunk", use_policy_gradient=True)
        )


def test_omniopd_config_rejects_negative_reference_kl_coef() -> None:
    with pytest.raises(ValueError, match="distillation.distillation_loss.reference_kl_coef must be non-negative"):
        make_distillation_config(
            distillation_loss=DistillationLossConfig(
                loss_mode="omniopd_chunk",
                use_policy_gradient=False,
                reference_kl_coef=-0.1,
            )
        )


def test_omniopd_external_provider_requires_zero_teacher_gpus_and_skips_teacher_models() -> None:
    teacher_rollout = OmniOPDTeacherRolloutConfig(continuation_provider_path="external.teacher")

    config = make_distillation_config(
        teacher_model=None,
        omniopd=make_omniopd_config(teacher_rollout=teacher_rollout),
        n_gpus_per_node=0,
        nnodes=0,
    )

    assert config.teacher_models == {}


def test_omniopd_external_provider_rejects_teacher_gpu_pool() -> None:
    teacher_rollout = OmniOPDTeacherRolloutConfig(continuation_provider_path="external.teacher")

    with pytest.raises(
        ValueError,
        match="external OmniOPD teacher provider requires distillation.n_gpus_per_node=0 and distillation.nnodes=0",
    ):
        make_distillation_config(omniopd=make_omniopd_config(teacher_rollout=teacher_rollout))


@pytest.mark.parametrize(
    ("omniopd", "message"),
    [
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(mode="bad")),
            "agent_context.mode must be single_turn or message_spans",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(allowed_agent_names=[])),
            "agent_context.allowed_agent_names must not be empty",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(allowed_agent_names=[""])),
            "agent_context.allowed_agent_names entries must be non-empty strings",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(audit_token_roles=[])),
            "agent_context.audit_token_roles must not be empty",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(audit_token_roles=["bad"])),
            "agent_context.audit_token_roles contains unsupported roles",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(max_prefix_messages=0)),
            "agent_context.max_prefix_messages must be greater than 0",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(tool_schema_policy="bad")),
            "agent_context.tool_schema_policy must be none, active, or all",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(mode="message_spans")),
            "agent_context.message_spans mode requires require_prefix_spans=True",
        ),
        (
            make_omniopd_config(agent_context=OmniOPDAgentContextConfig(allowed_agent_names=["tool_agent"])),
            "agent_context.tool_agent requires mode=message_spans",
        ),
        (
            make_omniopd_config(chunking=OmniOPDChunkingConfig(max_chunks=0)),
            "chunking.max_chunks must be greater than 0",
        ),
        (
            make_omniopd_config(chunking=OmniOPDChunkingConfig(token_count=0)),
            "chunking.token_count must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(rollouts_per_chunk=0)),
            "teacher_rollout.rollouts_per_chunk must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(temperature=-0.1)),
            "teacher_rollout.temperature must be non-negative",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(top_p=0.0)),
            "teacher_rollout.top_p must be in \\(0.0, 1.0\\]",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(concurrency=0)),
            "teacher_rollout.concurrency must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(concurrency_by_key={"default": 0})),
            "teacher_rollout.concurrency_by_key values must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(request_timeout=0.0)),
            "teacher_rollout.request_timeout must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(max_attempts=0)),
            "teacher_rollout.max_attempts must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(retry_delay=-0.1)),
            "teacher_rollout.retry_delay must be non-negative",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(prefix_cache_max_entries=0)),
            "teacher_rollout.prefix_cache_max_entries must be greater than 0",
        ),
        (
            make_omniopd_config(teacher_rollout=OmniOPDTeacherRolloutConfig(continuation_provider_name="")),
            "teacher_rollout.continuation_provider_name must not be empty",
        ),
        (
            make_omniopd_config(verifier=OmniOPDVerifierConfig(path="tests.fake", timeout=0.0)),
            "verifier.timeout must be greater than 0",
        ),
        (
            make_omniopd_config(verifier=OmniOPDVerifierConfig(path="tests.fake", max_attempts=0)),
            "verifier.max_attempts must be greater than 0",
        ),
        (
            make_omniopd_config(verifier=OmniOPDVerifierConfig(path="tests.fake", retry_delay=-0.1)),
            "verifier.retry_delay must be non-negative",
        ),
        (
            make_omniopd_config(verifier=OmniOPDVerifierConfig(path="tests.fake", name="")),
            "verifier.name must not be empty",
        ),
        (
            make_omniopd_config(scoring=OmniOPDScoringConfig(smoothing_alpha=0.0)),
            "scoring.smoothing_alpha must be greater than 0",
        ),
        (
            make_omniopd_config(reference_kl=OmniOPDReferenceKLConfig(token_chunk_size=0)),
            "reference_kl.token_chunk_size must be greater than 0",
        ),
        (
            make_omniopd_config(reference_kl=OmniOPDReferenceKLConfig(identity_probe_max_kl=-0.1)),
            "reference_kl.identity_probe_max_kl must be non-negative",
        ),
        (
            make_omniopd_config(reference_kl=OmniOPDReferenceKLConfig(identity_probe_max_logprob_diff=-0.1)),
            "reference_kl.identity_probe_max_logprob_diff must be non-negative",
        ),
    ],
)
def test_omniopd_config_validates_production_hardening_fields(omniopd: OmniOPDConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_distillation_config(omniopd=omniopd)


def test_generated_trainer_configs_include_omniopd_namespace() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    source_text = (repo_root / "verl" / "trainer" / "config" / "distillation" / "distillation.yaml").read_text()
    source_config = yaml.safe_load(source_text)
    for filename in [
        "_generated_ppo_trainer.yaml",
        "_generated_ppo_megatron_trainer.yaml",
        "_generated_ppo_veomni_trainer.yaml",
        "_generated_ppo_torchtitan_trainer.yaml",
    ]:
        generated_text = (repo_root / "verl" / "trainer" / "config" / filename).read_text()
        generated_config = yaml.safe_load(generated_text)
        assert generated_config["distillation"]["omniopd"] == source_config["omniopd"]
        assert (
            generated_config["distillation"]["distillation_loss"]["reference_kl_coef"]
            == source_config["distillation_loss"]["reference_kl_coef"]
        )


def make_ppo_config_for_predicates(
    continuation_provider_path: str | None = None,
    use_task_rewards: bool = False,
) -> DictConfig:
    return OmegaConf.create(
        {
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {
                "actor": {"use_kl_loss": False},
            },
            "distillation": {
                "enabled": True,
                "distillation_loss": {
                    "loss_mode": "omniopd_chunk",
                    "use_task_rewards": use_task_rewards,
                },
                "omniopd": {
                    "teacher_rollout": {
                        "continuation_provider_path": continuation_provider_path,
                    },
                },
            },
        }
    )


def test_ppo_predicates_treat_omniopd_reference_policy_as_colocated_reference() -> None:
    config = make_ppo_config_for_predicates()

    assert need_reference_policy(config) is True


def test_teacher_policy_is_not_needed_for_external_omniopd_provider() -> None:
    config = make_ppo_config_for_predicates(continuation_provider_path="external.teacher_provider")

    assert need_teacher_policy(config) is False
    config.distillation.omniopd.teacher_rollout.continuation_provider_path = None
    assert need_teacher_policy(config) is True
