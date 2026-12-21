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
require_env TRAIN_BATCH_SIZE
require_env MAX_PROMPT_LENGTH
require_env MAX_RESPONSE_LENGTH
require_env VERIFIER_PATH
require_env VERIFIER_NAME
require_env OMNIOPD_TEACHER_PROVIDER_PATH
require_env OMNIOPD_TEACHER_PROVIDER_NAME
require_env OMNIOPD_TEACHER_PROVIDER_KWARGS
require_env OMNIOPD_MEGATRON_REFERENCE_KL_QUALIFIED

TRAINER_NNODES=${TRAINER_NNODES:-1}
TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-8}
MEGATRON_TP=${MEGATRON_TP:-4}
MEGATRON_PP=${MEGATRON_PP:-1}
MEGATRON_CP=${MEGATRON_CP:-1}
ROLLOUT_TP=${ROLLOUT_TP:-4}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.35}
ACTOR_MAX_TOKEN_LEN_PER_GPU=${ACTOR_MAX_TOKEN_LEN_PER_GPU:-32768}
REFERENCE_KL_TOKEN_CHUNK_SIZE=${REFERENCE_KL_TOKEN_CHUNK_SIZE:-2048}
PROJECT_NAME=${PROJECT_NAME:-verl_omniopd_megatron_h100}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-megatron_h100_qualification}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
OMNIOPD_MAX_CHUNKS=${OMNIOPD_MAX_CHUNKS:-10}
OMNIOPD_CHUNK_TOKEN_COUNT=${OMNIOPD_CHUNK_TOKEN_COUNT:-50}
OMNIOPD_ROLLOUTS_PER_CHUNK=${OMNIOPD_ROLLOUTS_PER_CHUNK:-10}
OMNIOPD_TEACHER_CONCURRENCY=${OMNIOPD_TEACHER_CONCURRENCY:-32}
OMNIOPD_TEACHER_TEMPERATURE=${OMNIOPD_TEACHER_TEMPERATURE:-1.0}
OMNIOPD_TEACHER_TOP_P=${OMNIOPD_TEACHER_TOP_P:-1.0}
OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH=${OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH:-true}
OMNIOPD_TEACHER_IGNORE_EOS=${OMNIOPD_TEACHER_IGNORE_EOS:-true}

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))
WORLD_SIZE=$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))
MODEL_PARALLEL_SIZE=$((MEGATRON_TP * MEGATRON_PP * MEGATRON_CP))

if ((WORLD_SIZE != 8)); then
    printf '%s\n' "this qualification profile requires exactly 8 trainer GPUs" >&2
    exit 1
fi

if [[ "$MEGATRON_PP" != "1" ]]; then
    printf '%s\n' "OmniOPD reference KL requires MEGATRON_PP=1" >&2
    exit 1
fi

if ((WORLD_SIZE % MODEL_PARALLEL_SIZE != 0)); then
    printf '%s\n' "Megatron TP*PP*CP must divide trainer world size" >&2
    exit 1
fi

if [[ "$OMNIOPD_MEGATRON_REFERENCE_KL_QUALIFIED" != "true" ]]; then
    printf '%s\n' "set OMNIOPD_MEGATRON_REFERENCE_KL_QUALIFIED=true only after the integrated actor/ref gate passes" >&2
    exit 1
fi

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
    actor_rollout_ref.actor.strategy=megatron
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${MEGATRON_TP}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${MEGATRON_PP}
    actor_rollout_ref.actor.megatron.context_parallel_size=${MEGATRON_CP}
    actor_rollout_ref.actor.megatron.sequence_parallel=True
    actor_rollout_ref.actor.megatron.use_remove_padding=True
    actor_rollout_ref.actor.megatron.use_distributed_optimizer=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN_PER_GPU}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN_PER_GPU}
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
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
)

DISTILLATION=(
    critic.enable=False
    distillation.enabled=True
    distillation.n_gpus_per_node=0
    distillation.nnodes=0
    distillation.distillation_loss.loss_mode=omniopd_chunk
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.loss_max_clamp=null
    distillation.distillation_loss.log_prob_min_clamp=null
    distillation.distillation_loss.reference_kl_coef=0.1
    distillation.omniopd.agent_context.mode=single_turn
    distillation.omniopd.agent_context.allowed_agent_names='["single_turn_agent"]'
    distillation.omniopd.chunking.max_chunks=${OMNIOPD_MAX_CHUNKS}
    distillation.omniopd.chunking.token_count=${OMNIOPD_CHUNK_TOKEN_COUNT}
    distillation.omniopd.teacher_rollout.rollouts_per_chunk=${OMNIOPD_ROLLOUTS_PER_CHUNK}
    distillation.omniopd.teacher_rollout.temperature=${OMNIOPD_TEACHER_TEMPERATURE}
    distillation.omniopd.teacher_rollout.top_p=${OMNIOPD_TEACHER_TOP_P}
    distillation.omniopd.teacher_rollout.ignore_eos=${OMNIOPD_TEACHER_IGNORE_EOS}
    distillation.omniopd.teacher_rollout.require_exact_length=${OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH}
    distillation.omniopd.teacher_rollout.concurrency=${OMNIOPD_TEACHER_CONCURRENCY}
    distillation.omniopd.teacher_rollout.continuation_provider_path="$OMNIOPD_TEACHER_PROVIDER_PATH"
    distillation.omniopd.teacher_rollout.continuation_provider_name="$OMNIOPD_TEACHER_PROVIDER_NAME"
    +distillation.omniopd.teacher_rollout.continuation_provider_kwargs="$OMNIOPD_TEACHER_PROVIDER_KWARGS"
    distillation.omniopd.verifier.path="$VERIFIER_PATH"
    distillation.omniopd.verifier.name="$VERIFIER_NAME"
    distillation.omniopd.reference_kl.token_chunk_size=${REFERENCE_KL_TOKEN_CHUNK_SIZE}
    distillation.omniopd.reference_kl.enable_megatron=true
)

python3 -m verl.trainer.main_ppo model_engine=megatron \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${DISTILLATION[@]}" \
    "$@"
