#!/usr/bin/env bash

set -euo pipefail

require_env() {
    local name=$1
    if [[ -z "${!name:-}" ]]; then
        printf '%s\n' "missing required environment variable: ${name}" >&2
        exit 1
    fi
}

is_true() {
    local value=${1,,}
    [[ "$value" == "true" || "$value" == "1" || "$value" == "yes" || "$value" == "y" ]]
}

is_one() {
    [[ "$1" == "1" || "$1" == "1.0" ]]
}

is_tenth() {
    [[ "$1" == "0.1" || "$1" == ".1" ]]
}

require_env STUDENT_MODEL_PATH
require_env REFERENCE_MODEL_PATH
require_env TRAIN_FILES
require_env VAL_FILES
require_env VERIFIER_PATH
require_env VERIFIER_NAME
require_env BENCHMARK_MAX_SAMPLES
require_env BENCHMARK_FULL_RUN_SAMPLE_COUNT
require_env TRAINER_NNODES
require_env TRAINER_GPUS_PER_NODE
require_env DISTILLATION_NNODES
require_env DISTILLATION_GPUS_PER_NODE
require_env MAX_PROMPT_LENGTH
require_env MAX_RESPONSE_LENGTH
require_env TRAIN_BATCH_SIZE
require_env BENCHMARK_TOTAL_TRAINING_STEPS
require_env STUDENT_TP
require_env OMNIOPD_MAX_CHUNKS
require_env OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK
require_env OMNIOPD_CHUNK_TOKEN_COUNT
require_env OMNIOPD_TEACHER_TEMPERATURE
require_env OMNIOPD_TEACHER_TOP_P
require_env OMNIOPD_TEACHER_IGNORE_EOS
require_env OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH
require_env OMNIOPD_TEACHER_CONCURRENCY
require_env OMNIOPD_TEACHER_REQUEST_TIMEOUT
require_env OMNIOPD_TEACHER_MAX_ATTEMPTS
require_env OMNIOPD_TEACHER_RETRY_DELAY
require_env OMNIOPD_TEACHER_PROVIDER_PATH
require_env OMNIOPD_VERIFIER_TIMEOUT
require_env OMNIOPD_VERIFIER_MAX_ATTEMPTS
require_env OMNIOPD_VERIFIER_RETRY_DELAY
require_env REFERENCE_KL_COEF
require_env ACTOR_PPO_EPOCHS
require_env ACTOR_PPO_MINI_BATCH_SIZE
require_env ACTOR_ROLLOUT_N
require_env ACTOR_ROLLOUT_TEMPERATURE
require_env CRITIC_ENABLE
require_env DISTILLATION_USE_TASK_REWARDS
require_env DISTILLATION_LOSS_MAX_CLAMP
require_env DISTILLATION_LOG_PROB_MIN_CLAMP
require_env BENCHMARK_REQUIRE_MEASURED_TEACHER_TOKENS
require_env REFERENCE_KL_TOKEN_CHUNK_SIZE
require_env BENCHMARK_MAX_STEP_SECONDS
require_env BENCHMARK_MIN_TEACHER_TOKENS_PER_SECOND
require_env BENCHMARK_MAX_TEACHER_TIMEOUTS
require_env BENCHMARK_MAX_VERIFIER_TIMEOUTS
require_env BENCHMARK_MAX_REF_KL_SECONDS
require_env BENCHMARK_MAX_PEAK_MEMORY_GB
require_env BENCHMARK_MIN_AUDITED_TOKEN_RATIO

PROJECT_NAME=${PROJECT_NAME:-verl_omniopd_benchmark}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-omniopd_benchmark}
ACTOR_GPU_MEMORY_UTILIZATION=${ACTOR_GPU_MEMORY_UTILIZATION:-0.4}
ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-$ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}
TEACHER_GPU_MEMORY_UTILIZATION=${TEACHER_GPU_MEMORY_UTILIZATION:-0.5}
TEACHER_TP=${TEACHER_TP:-1}
TEACHER_DP=${TEACHER_DP:-1}
TEACHER_PP=${TEACHER_PP:-1}
TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-}
OMNIOPD_TEACHER_PROVIDER_NAME=${OMNIOPD_TEACHER_PROVIDER_NAME:-}
OMNIOPD_TEACHER_PROVIDER_KWARGS=${OMNIOPD_TEACHER_PROVIDER_KWARGS:-}

if [[ "$REFERENCE_MODEL_PATH" != "$STUDENT_MODEL_PATH" ]]; then
    printf '%s\n' "REFERENCE_MODEL_PATH must equal STUDENT_MODEL_PATH for omniopd_chunk reference-policy identity" >&2
    exit 1
fi

if [[ "$OMNIOPD_TEACHER_PROVIDER_PATH" == "null" ]]; then
    OMNIOPD_TEACHER_PROVIDER_NAME=${OMNIOPD_TEACHER_PROVIDER_NAME:-DefaultVerlTeacherContinuationProvider}
    OMNIOPD_TEACHER_PROVIDER_KWARGS=${OMNIOPD_TEACHER_PROVIDER_KWARGS:-"{}"}
    require_env TEACHER_MODEL_PATH
    require_env TEACHER_TP
    require_env TEACHER_DP
    require_env TEACHER_PP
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
        printf '%s\n' "external teacher provider requires DISTILLATION_GPUS_PER_NODE=0 and DISTILLATION_NNODES=0" >&2
        exit 1
    fi
fi

NON_STANDARD_PROFILE=false
if is_true "$DISTILLATION_USE_TASK_REWARDS"; then
    NON_STANDARD_PROFILE=true
fi
if is_true "$CRITIC_ENABLE"; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$ACTOR_PPO_EPOCHS" != "1" ]]; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$ACTOR_ROLLOUT_N" != "1" ]]; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$ACTOR_PPO_MINI_BATCH_SIZE" != "$TRAIN_BATCH_SIZE" ]]; then
    NON_STANDARD_PROFILE=true
fi
ACTOR_DP_SIZE=$((TRAINER_GPUS_PER_NODE * TRAINER_NNODES))
if ((ACTOR_DP_SIZE <= 0 || TRAIN_BATCH_SIZE % ACTOR_DP_SIZE != 0)); then
    NON_STANDARD_PROFILE=true
fi
if ((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH > 20000)); then
    NON_STANDARD_PROFILE=true
fi
if [[ "$OMNIOPD_MAX_CHUNKS" != "10" ]]; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK" != "10" ]]; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$OMNIOPD_CHUNK_TOKEN_COUNT" != "50" ]]; then
    NON_STANDARD_PROFILE=true
fi
if ! is_one "$ACTOR_ROLLOUT_TEMPERATURE"; then
    NON_STANDARD_PROFILE=true
fi
if ! is_true "$OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH"; then
    NON_STANDARD_PROFILE=true
fi
if ! is_tenth "$REFERENCE_KL_COEF"; then
    NON_STANDARD_PROFILE=true
fi
if [[ "$NON_STANDARD_PROFILE" == "true" ]]; then
    STANDARD_PROFILE=false
else
    STANDARD_PROFILE=true
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))
PROJECTED_TEACHER_REQUESTS=$((BENCHMARK_FULL_RUN_SAMPLE_COUNT * OMNIOPD_MAX_CHUNKS * \
    OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK))
PROJECTED_TEACHER_TOKENS=$((PROJECTED_TEACHER_REQUESTS * OMNIOPD_CHUNK_TOKEN_COUNT))
TEACHER_REQUESTS_PER_SAMPLE=$((OMNIOPD_MAX_CHUNKS * OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK))

printf '%s\n' "omniopd/config/non_standard_profile=${NON_STANDARD_PROFILE}"
printf '%s\n' "omniopd/config/standard_profile=${STANDARD_PROFILE}"
printf '%s\n' "omniopd/capacity/benchmark_samples=${BENCHMARK_MAX_SAMPLES}"
printf '%s\n' "omniopd/capacity/full_run_samples=${BENCHMARK_FULL_RUN_SAMPLE_COUNT}"
printf '%s\n' "omniopd/capacity/teacher_requests_per_sample=${TEACHER_REQUESTS_PER_SAMPLE}"
printf '%s\n' "omniopd/capacity/projected_teacher_requests=${PROJECTED_TEACHER_REQUESTS}"
printf '%s\n' "omniopd/capacity/projected_teacher_decode_tokens=${PROJECTED_TEACHER_TOKENS}"
printf '%s\n' "omniopd/benchmark/threshold_max_step_seconds=${BENCHMARK_MAX_STEP_SECONDS}"
printf '%s\n' \
    "omniopd/benchmark/threshold_min_teacher_tokens_per_second=${BENCHMARK_MIN_TEACHER_TOKENS_PER_SECOND}"
printf '%s\n' "omniopd/benchmark/require_measured_teacher_tokens=${BENCHMARK_REQUIRE_MEASURED_TEACHER_TOKENS}"

CFG_ONLY=false
for argument in "$@"; do
    if [[ "$argument" == "--cfg" || "$argument" == --cfg=* ]]; then
        CFG_ONLY=true
    fi
done

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN_FILES"
    data.val_files="$VAL_FILES"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.train_max_samples=${BENCHMARK_MAX_SAMPLES}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.return_raw_chat=True
    data.filter_overlong_prompts=True
    data.truncation=error
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.ppo_epochs=${ACTOR_PPO_EPOCHS}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ACTOR_PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${STUDENT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ACTOR_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=${ACTOR_ROLLOUT_N}
    actor_rollout_ref.rollout.temperature=${ACTOR_ROLLOUT_TEMPERATURE}
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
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
    trainer.total_training_steps=${BENCHMARK_TOTAL_TRAINING_STEPS}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
)

DISTILLATION=(
    critic.enable=${CRITIC_ENABLE}
    distillation.enabled=True
    distillation.n_gpus_per_node=${DISTILLATION_GPUS_PER_NODE}
    distillation.nnodes=${DISTILLATION_NNODES}
    distillation.distillation_loss.loss_mode=omniopd_chunk
    distillation.distillation_loss.use_task_rewards=${DISTILLATION_USE_TASK_REWARDS}
    distillation.distillation_loss.use_policy_gradient=False
    distillation.distillation_loss.loss_max_clamp=${DISTILLATION_LOSS_MAX_CLAMP}
    distillation.distillation_loss.log_prob_min_clamp=${DISTILLATION_LOG_PROB_MIN_CLAMP}
    distillation.distillation_loss.reference_kl_coef=${REFERENCE_KL_COEF}
    distillation.omniopd.chunking.max_chunks=${OMNIOPD_MAX_CHUNKS}
    distillation.omniopd.chunking.token_count=${OMNIOPD_CHUNK_TOKEN_COUNT}
    distillation.omniopd.teacher_rollout.rollouts_per_chunk=${OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK}
    distillation.omniopd.teacher_rollout.temperature=${OMNIOPD_TEACHER_TEMPERATURE}
    distillation.omniopd.teacher_rollout.top_p=${OMNIOPD_TEACHER_TOP_P}
    distillation.omniopd.teacher_rollout.ignore_eos=${OMNIOPD_TEACHER_IGNORE_EOS}
    distillation.omniopd.teacher_rollout.require_exact_length=${OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH}
    distillation.omniopd.teacher_rollout.concurrency=${OMNIOPD_TEACHER_CONCURRENCY}
    distillation.omniopd.teacher_rollout.request_timeout=${OMNIOPD_TEACHER_REQUEST_TIMEOUT}
    distillation.omniopd.teacher_rollout.max_attempts=${OMNIOPD_TEACHER_MAX_ATTEMPTS}
    distillation.omniopd.teacher_rollout.retry_delay=${OMNIOPD_TEACHER_RETRY_DELAY}
    distillation.omniopd.teacher_rollout.continuation_provider_path=${OMNIOPD_TEACHER_PROVIDER_PATH}
    distillation.omniopd.teacher_rollout.continuation_provider_name=${OMNIOPD_TEACHER_PROVIDER_NAME}
    distillation.omniopd.verifier.timeout=${OMNIOPD_VERIFIER_TIMEOUT}
    distillation.omniopd.verifier.max_attempts=${OMNIOPD_VERIFIER_MAX_ATTEMPTS}
    distillation.omniopd.verifier.retry_delay=${OMNIOPD_VERIFIER_RETRY_DELAY}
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

RUN_OUTPUT=$(mktemp)
set +e
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${DISTILLATION[@]}" \
    "$@" 2>&1 | tee "$RUN_OUTPUT"
TRAIN_EXIT=${PIPESTATUS[0]}
set -e

if ((TRAIN_EXIT != 0)); then
    exit "$TRAIN_EXIT"
fi

if [[ "$CFG_ONLY" == "true" ]]; then
    exit 0
fi

python3 - "$RUN_OUTPUT" <<'PY'
import math
import os
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()


def parse_float(metric_names: tuple[str, ...]) -> float:
    for metric_name in metric_names:
        escaped_metric_name = re.escape(metric_name)
        match = re.search(rf"[\"']?{escaped_metric_name}[\"']?\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
        if match is not None:
            return float(match.group(1))
    raise SystemExit(f"missing benchmark metric: {metric_names[0]}")


def parse_bool(metric_name: str) -> bool:
    escaped_metric_name = re.escape(metric_name)
    match = re.search(rf"[\"']?{escaped_metric_name}[\"']?\s*[:=]\s*(true|false|True|False|1|0)", text)
    if match is None:
        raise SystemExit(f"missing benchmark metric: {metric_name}")
    value = match.group(1).lower()
    return value in {"true", "1"}


def require_at_most(metric_names: tuple[str, ...], threshold_env_name: str) -> None:
    threshold = float(os.environ[threshold_env_name])
    value = parse_float(metric_names)
    if not math.isfinite(value) or value > threshold:
        raise SystemExit(f"{metric_names[0]}={value} exceeds {threshold_env_name}={threshold}")


def require_at_least(metric_names: tuple[str, ...], threshold_env_name: str) -> None:
    threshold = float(os.environ[threshold_env_name])
    if threshold <= 0.0:
        return
    value = parse_float(metric_names)
    if not math.isfinite(value) or value < threshold:
        raise SystemExit(f"{metric_names[0]}={value} is below {threshold_env_name}={threshold}")


require_at_most(
    ("timing_s/step", "omniopd/timing/step_seconds", "trainer/step_seconds", "timing/step_seconds"),
    "BENCHMARK_MAX_STEP_SECONDS",
)
require_at_least(("omniopd/teacher/tokens_per_second",), "BENCHMARK_MIN_TEACHER_TOKENS_PER_SECOND")
require_at_most(("omniopd/teacher/timeouts",), "BENCHMARK_MAX_TEACHER_TIMEOUTS")
require_at_most(("omniopd/verifier/timeouts",), "BENCHMARK_MAX_VERIFIER_TIMEOUTS")
require_at_most(
    (
        "actor/omniopd/reference_kl_seconds",
        "omniopd/reference_kl_seconds",
        "distillation/omniopd_reference_kl_seconds",
    ),
    "BENCHMARK_MAX_REF_KL_SECONDS",
)
require_at_most(
    (
        "actor/perf/max_memory_allocated_gb",
        "perf/max_memory_allocated_gb",
        "actor/perf/max_memory_reserved_gb",
        "perf/max_memory_reserved_gb",
        "omniopd/memory/peak_gb",
        "trainer/peak_memory_gb",
        "peak_memory_gb",
    ),
    "BENCHMARK_MAX_PEAK_MEMORY_GB",
)
require_at_least(("omniopd/audited_token_ratio",), "BENCHMARK_MIN_AUDITED_TOKEN_RATIO")

if os.environ["BENCHMARK_REQUIRE_MEASURED_TEACHER_TOKENS"].lower() == "true":
    measured = parse_bool("omniopd/teacher/generated_tokens_measured")
    teacher_tokens_threshold = float(os.environ["BENCHMARK_MIN_TEACHER_TOKENS_PER_SECOND"])
    if teacher_tokens_threshold > 0.0 and not measured:
        raise SystemExit("measured teacher generated-token throughput is required")
PY
