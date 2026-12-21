#!/usr/bin/env bash

set -xeuo pipefail

STUDENT_MODEL=${STUDENT_MODEL:-Qwen/Qwen3-8B}
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen3-32B}
TRAIN_FILES=${TRAIN_FILES:-"['$HOME/data/gsm8k/train.parquet']"}
VAL_FILES=${VAL_FILES:-"['$HOME/data/gsm8k/test.parquet']"}
VERIFIER_PATH=${VERIFIER_PATH:-examples/on_policy_distillation_trainer/omniopd_verifier.py}
VERIFIER_NAME=${VERIFIER_NAME:-verify_omniopd_chunk}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
DISTILLATION_NNODES=${DISTILLATION_NNODES:-1}
DISTILLATION_GPUS_PER_NODE=${DISTILLATION_GPUS_PER_NODE:-2}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_TP=${ROLLOUT_TP:-2}
TEACHER_TP=${TEACHER_TP:-2}
TEACHER_DP=${TEACHER_DP:-1}
TEACHER_PP=${TEACHER_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.4}
TEACHER_GPU_MEM_UTIL=${TEACHER_GPU_MEM_UTIL:-0.4}
ACTOR_LR=${ACTOR_LR:-1e-6}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}
REFERENCE_KL_COEF=${REFERENCE_KL_COEF:-0.1}
REFERENCE_KL_TOKEN_CHUNK_SIZE=${REFERENCE_KL_TOKEN_CHUNK_SIZE:-2048}
OMNIOPD_SEMANTIC_METRIC=${OMNIOPD_SEMANTIC_METRIC:-normalized_edit_distance}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
PROJECT_NAME=${PROJECT_NAME:-verl_omniopd_preflight}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_8b_omniopd_fsdp}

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
    actor_rollout_ref.model.path="$STUDENT_MODEL"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE}
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
)

TRAINER=(
    trainer.use_v1=True
    trainer.v1.trainer_mode=sync
    trainer.v1.sampler.max_off_policy_threshold=1
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
)

DISTILLATION=(
    critic.enable=False
    distillation.enabled=True
    distillation.n_gpus_per_node=${DISTILLATION_GPUS_PER_NODE}
    distillation.nnodes=${DISTILLATION_NNODES}
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.name=sglang
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP}
    distillation.teacher_models.teacher_model.inference.data_parallel_size=${TEACHER_DP}
    distillation.teacher_models.teacher_model.inference.pipeline_model_parallel_size=${TEACHER_PP}
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}
    distillation.teacher_models.teacher_model.inference.max_model_len=${MAX_MODEL_LEN}
    distillation.distillation_loss.loss_mode=omniopd_chunk
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.loss_max_clamp=null
    distillation.distillation_loss.log_prob_min_clamp=null
    distillation.distillation_loss.reference_kl_coef=${REFERENCE_KL_COEF}
    distillation.omniopd.agent_context.mode=single_turn
    distillation.omniopd.agent_context.allowed_agent_names='["single_turn_agent"]'
    distillation.omniopd.verifier.path="$VERIFIER_PATH"
    distillation.omniopd.verifier.name="$VERIFIER_NAME"
    +distillation.omniopd.verifier.kwargs.semantic_metric=${OMNIOPD_SEMANTIC_METRIC}
    distillation.omniopd.teacher_rollout.temperature=1.0
    distillation.omniopd.teacher_rollout.top_p=1.0
    distillation.omniopd.teacher_rollout.ignore_eos=false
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
