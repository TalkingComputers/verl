#!/usr/bin/env bash

set -euo pipefail

require_env() {
    local name=$1
    if [[ -z "${!name:-}" ]]; then
        printf '%s\n' "missing required environment variable: ${name}" >&2
        exit 1
    fi
}

require_env STUDENT_MODEL_PATH
require_env TRAIN_FILES
require_env VAL_FILES
require_env VERIFIER_PATH
require_env VERIFIER_NAME
require_env TRAIN_BATCH_SIZE
require_env TRAINER_NNODES
require_env TRAINER_GPUS_PER_NODE
require_env DISTILLATION_NNODES
require_env DISTILLATION_GPUS_PER_NODE
require_env MAX_PROMPT_LENGTH
require_env MAX_RESPONSE_LENGTH
require_env STUDENT_TP

OMNIOPD_TEACHER_PROVIDER_PATH=${OMNIOPD_TEACHER_PROVIDER_PATH:-null}
OMNIOPD_TEACHER_TEMPERATURE=${OMNIOPD_TEACHER_TEMPERATURE:-1.0}
OMNIOPD_TEACHER_TOP_P=${OMNIOPD_TEACHER_TOP_P:-1.0}
OMNIOPD_TEACHER_IGNORE_EOS=${OMNIOPD_TEACHER_IGNORE_EOS:-true}
TEACHER_TP=${TEACHER_TP:-1}
TEACHER_DP=${TEACHER_DP:-1}
TEACHER_PP=${TEACHER_PP:-1}
TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-}
ACTOR_GPU_MEMORY_UTILIZATION=${ACTOR_GPU_MEMORY_UTILIZATION:-0.4}
TEACHER_GPU_MEMORY_UTILIZATION=${TEACHER_GPU_MEMORY_UTILIZATION:-0.5}
REFERENCE_KL_TOKEN_CHUNK_SIZE=${REFERENCE_KL_TOKEN_CHUNK_SIZE:-2048}
PROJECT_NAME=${PROJECT_NAME:-verl_omniopd_reproduction}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-omniopd_reproduction}

if ((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH > 20000)); then
    printf '%s\n' "omniopd reproduction profile requires MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH <= 20000" >&2
    exit 1
fi

ACTOR_DP_SIZE=$((TRAINER_GPUS_PER_NODE * TRAINER_NNODES))
if ((ACTOR_DP_SIZE <= 0 || TRAIN_BATCH_SIZE % ACTOR_DP_SIZE != 0)); then
    printf '%s\n' "omniopd reproduction profile requires TRAIN_BATCH_SIZE divisible by actor data-parallel size" >&2
    exit 1
fi
ACTOR_BATCH_PER_DP=$((TRAIN_BATCH_SIZE / ACTOR_DP_SIZE))
if ((ACTOR_BATCH_PER_DP < 2)); then
    printf '%s\n' "omniopd reproduction profile requires at least two samples per actor data-parallel rank" >&2
    exit 1
fi

if [[ "$OMNIOPD_TEACHER_PROVIDER_PATH" == "null" ]]; then
    OMNIOPD_TEACHER_PROVIDER_NAME=${OMNIOPD_TEACHER_PROVIDER_NAME:-DefaultVerlTeacherContinuationProvider}
    OMNIOPD_TEACHER_PROVIDER_KWARGS=${OMNIOPD_TEACHER_PROVIDER_KWARGS:-"{}"}
    require_env TEACHER_MODEL_PATH
    TEACHER_POOL_SIZE=$((DISTILLATION_GPUS_PER_NODE * DISTILLATION_NNODES))
    TEACHER_REPLICA_SIZE=$((TEACHER_TP * TEACHER_DP * TEACHER_PP))
    if ((TEACHER_POOL_SIZE <= 0)); then
        printf '%s\n' "built-in teacher provider requires positive distillation GPU pool" >&2
        exit 1
    fi
    if ((TEACHER_REPLICA_SIZE <= 0 || TEACHER_POOL_SIZE % TEACHER_REPLICA_SIZE != 0)); then
        printf '%s\n' "teacher parallel sizes must divide the distillation GPU pool" >&2
        exit 1
    fi
else
    require_env OMNIOPD_TEACHER_PROVIDER_NAME
    require_env OMNIOPD_TEACHER_PROVIDER_KWARGS
    if ((DISTILLATION_GPUS_PER_NODE != 0 || DISTILLATION_NNODES != 0)); then
        printf '%s\n' "external teacher provider requires zero distillation GPU pool" >&2
        exit 1
    fi
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN_FILES"
    data.val_files="$VAL_FILES"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.return_raw_chat=True
    data.filter_overlong_prompts=True
    data.truncation=error
    data.shuffle=False
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${STUDENT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ACTOR_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
)

TRAINER=(
    trainer.use_v1=True
    trainer.v1.trainer_mode=sync
    trainer.v1.sampler.max_off_policy_threshold=1
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${TRAINER_GPUS_PER_NODE}
    trainer.nnodes=${TRAINER_NNODES}
    trainer.total_epochs=1
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
)

DISTILLATION=(
    critic.enable=False
    distillation.enabled=True
    distillation.n_gpus_per_node=${DISTILLATION_GPUS_PER_NODE}
    distillation.nnodes=${DISTILLATION_NNODES}
    distillation.distillation_loss.loss_mode=omniopd_chunk
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.loss_max_clamp=null
    distillation.distillation_loss.log_prob_min_clamp=null
    distillation.distillation_loss.reference_kl_coef=0.1
    distillation.omniopd.agent_context.mode=single_turn
    distillation.omniopd.agent_context.allowed_agent_names='["single_turn_agent"]'
    distillation.omniopd.chunking.max_chunks=10
    distillation.omniopd.chunking.token_count=50
    distillation.omniopd.teacher_rollout.rollouts_per_chunk=10
    distillation.omniopd.teacher_rollout.temperature=${OMNIOPD_TEACHER_TEMPERATURE}
    distillation.omniopd.teacher_rollout.top_p=${OMNIOPD_TEACHER_TOP_P}
    distillation.omniopd.teacher_rollout.ignore_eos=${OMNIOPD_TEACHER_IGNORE_EOS}
    distillation.omniopd.teacher_rollout.require_exact_length=true
    distillation.omniopd.teacher_rollout.continuation_provider_path=${OMNIOPD_TEACHER_PROVIDER_PATH}
    distillation.omniopd.teacher_rollout.continuation_provider_name=${OMNIOPD_TEACHER_PROVIDER_NAME}
    distillation.omniopd.verifier.path="$VERIFIER_PATH"
    distillation.omniopd.verifier.name="$VERIFIER_NAME"
    +distillation.omniopd.verifier.kwargs.semantic_metric=normalized_edit_distance
    distillation.omniopd.scoring.smoothing_alpha=1.0
    distillation.omniopd.reference_kl.token_chunk_size=${REFERENCE_KL_TOKEN_CHUNK_SIZE}
)

if [[ "$OMNIOPD_TEACHER_PROVIDER_PATH" == "null" ]]; then
    DISTILLATION+=(
        distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL_PATH"
        distillation.teacher_models.teacher_model.inference.name=sglang
        distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP}
        distillation.teacher_models.teacher_model.inference.data_parallel_size=${TEACHER_DP}
        distillation.teacher_models.teacher_model.inference.pipeline_model_parallel_size=${TEACHER_PP}
        distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEMORY_UTILIZATION}
        distillation.teacher_models.teacher_model.inference.max_model_len=${MAX_MODEL_LEN}
    )
else
    DISTILLATION+=(
        +distillation.omniopd.teacher_rollout.continuation_provider_kwargs="$OMNIOPD_TEACHER_PROVIDER_KWARGS"
    )
fi

printf '%s\n' "omniopd reproduction teacher temperature/top_p are serving controls: ${OMNIOPD_TEACHER_TEMPERATURE}/${OMNIOPD_TEACHER_TOP_P}"

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${DISTILLATION[@]}" \
    "$@"
