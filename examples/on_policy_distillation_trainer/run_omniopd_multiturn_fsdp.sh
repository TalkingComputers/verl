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
require_env TRAINER_NNODES
require_env TRAINER_GPUS_PER_NODE
require_env TOOL_CONFIG_PATH
require_env VERIFIER_PATH
require_env VERIFIER_NAME
require_env OMNIOPD_TEACHER_PROVIDER_PATH
require_env OMNIOPD_TEACHER_PROVIDER_NAME
require_env OMNIOPD_TEACHER_PROVIDER_KWARGS

FUNCTION_TOOL_PATH=${FUNCTION_TOOL_PATH:-null}
PROJECT_NAME=${PROJECT_NAME:-verl_omniopd_multiturn}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-tool_agent_omniopd}
ROLLOUT_ENGINE=${ROLLOUT_ENGINE:-sglang}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.4}
ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
REFERENCE_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${REFERENCE_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
REFERENCE_KL_COEF=${REFERENCE_KL_COEF:-0.1}
REFERENCE_KL_TOKEN_CHUNK_SIZE=${REFERENCE_KL_TOKEN_CHUNK_SIZE:-2048}
OMNIOPD_MAX_CHUNKS=${OMNIOPD_MAX_CHUNKS:-10}
OMNIOPD_CHUNK_TOKEN_COUNT=${OMNIOPD_CHUNK_TOKEN_COUNT:-50}
OMNIOPD_ROLLOUTS_PER_CHUNK=${OMNIOPD_ROLLOUTS_PER_CHUNK:-10}
OMNIOPD_TEACHER_TEMPERATURE=${OMNIOPD_TEACHER_TEMPERATURE:-1.0}
OMNIOPD_TEACHER_TOP_P=${OMNIOPD_TEACHER_TOP_P:-1.0}
OMNIOPD_TEACHER_IGNORE_EOS=${OMNIOPD_TEACHER_IGNORE_EOS:-false}
OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH=${OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH:-false}
OMNIOPD_TEACHER_CONCURRENCY=${OMNIOPD_TEACHER_CONCURRENCY:-32}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}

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
    data.tool_config_path="$TOOL_CONFIG_PATH"
    data.function_tool_path=${FUNCTION_TOOL_PATH}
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
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${REFERENCE_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${ROLLOUT_ENGINE}
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG_PATH"
    actor_rollout_ref.rollout.multi_turn.function_tool_path=${FUNCTION_TOOL_PATH}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}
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
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.val_before_train=False
)

DISTILLATION=(
    critic.enable=False
    distillation.enabled=True
    distillation.n_gpus_per_node=0
    distillation.nnodes=0
    distillation.distillation_loss.loss_mode=omniopd_chunk
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.reference_kl_coef=${REFERENCE_KL_COEF}
    distillation.omniopd.agent_context.mode=message_spans
    distillation.omniopd.agent_context.allowed_agent_names='["tool_agent"]'
    distillation.omniopd.agent_context.require_prefix_spans=True
    distillation.omniopd.agent_context.tool_schema_policy=active
    distillation.omniopd.agent_context.audit_token_roles='["assistant_text"]'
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
)

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${DISTILLATION[@]}" \
    "$@"
