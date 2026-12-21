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

import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock

import yaml
from omegaconf import OmegaConf
from transformers import PreTrainedTokenizerBase

from verl.experimental.omniopd.trainer_branch import create_omniopd_rollout_builder
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerClient

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATHS = (
    REPO_ROOT / "examples/on_policy_distillation_trainer/run_qwen3_8b_omniopd_fsdp.sh",
    REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_reproduction.sh",
    REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_benchmark.sh",
)
CONFIG_KEY_PATTERN = re.compile(r"(?:^|\s)(\+?[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)=")


def collect_config_paths(value: object, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    if not isinstance(value, Mapping):
        return paths
    for key, child in value.items():
        if not isinstance(key, str) or key == "_target_":
            continue
        path = f"{prefix}.{key}" if prefix else key
        paths.add(path)
        paths.update(collect_config_paths(child, path))
    return paths


def load_generated_config_paths() -> set[str]:
    config_path = REPO_ROOT / "verl/trainer/config/_generated_ppo_trainer.yaml"
    return collect_config_paths(yaml.safe_load(config_path.read_text()))


def extract_script_config_keys(script_path: Path) -> tuple[set[str], set[str]]:
    static_keys: set[str] = set()
    dynamic_keys: set[str] = set()
    for line in script_path.read_text().splitlines():
        for match in CONFIG_KEY_PATTERN.finditer(line):
            raw_key = match.group(1)
            key = raw_key.lstrip("+")
            if not key.startswith(
                ("algorithm.", "data.", "actor_rollout_ref.", "trainer.", "critic.", "distillation.")
            ):
                continue
            if raw_key.startswith("+"):
                dynamic_keys.add(key)
            else:
                static_keys.add(key)
    return static_keys, dynamic_keys


def make_common_compose_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "STUDENT_MODEL_PATH": "Qwen/Qwen3-8B",
            "REFERENCE_MODEL_PATH": "Qwen/Qwen3-8B",
            "TRAIN_FILES": "['/tmp/train.parquet']",
            "VAL_FILES": "['/tmp/val.parquet']",
            "VERIFIER_PATH": "examples/on_policy_distillation_trainer/omniopd_verifier.py",
            "VERIFIER_NAME": "verify_omniopd_chunk",
            "TRAIN_BATCH_SIZE": "2",
            "TRAINER_NNODES": "1",
            "TRAINER_GPUS_PER_NODE": "1",
            "DISTILLATION_NNODES": "1",
            "DISTILLATION_GPUS_PER_NODE": "1",
            "MAX_PROMPT_LENGTH": "128",
            "MAX_RESPONSE_LENGTH": "128",
            "STUDENT_TP": "1",
            "TEACHER_MODEL_PATH": "Qwen/Qwen3-32B",
            "TEACHER_TP": "1",
            "TEACHER_DP": "1",
            "TEACHER_PP": "1",
            "OMNIOPD_TEACHER_PROVIDER_PATH": "null",
            "OMNIOPD_TEACHER_PROVIDER_NAME": "DefaultVerlTeacherContinuationProvider",
            "OMNIOPD_TEACHER_PROVIDER_KWARGS": "{}",
        }
    )
    return env


def make_benchmark_compose_env() -> dict[str, str]:
    env = make_common_compose_env()
    env.update(
        {
            "DISTILLATION_NNODES": "0",
            "DISTILLATION_GPUS_PER_NODE": "0",
            "BENCHMARK_MAX_SAMPLES": "2",
            "BENCHMARK_FULL_RUN_SAMPLE_COUNT": "10000",
            "BENCHMARK_TOTAL_TRAINING_STEPS": "1",
            "OMNIOPD_MAX_CHUNKS": "10",
            "OMNIOPD_TEACHER_ROLLOUTS_PER_CHUNK": "10",
            "OMNIOPD_CHUNK_TOKEN_COUNT": "50",
            "OMNIOPD_TEACHER_TEMPERATURE": "1.0",
            "OMNIOPD_TEACHER_TOP_P": "1.0",
            "OMNIOPD_TEACHER_IGNORE_EOS": "false",
            "OMNIOPD_TEACHER_REQUIRE_EXACT_LENGTH": "false",
            "OMNIOPD_TEACHER_CONCURRENCY": "1",
            "OMNIOPD_TEACHER_REQUEST_TIMEOUT": "30",
            "OMNIOPD_TEACHER_MAX_ATTEMPTS": "1",
            "OMNIOPD_TEACHER_RETRY_DELAY": "0",
            "OMNIOPD_TEACHER_PROVIDER_PATH": "external.teacher_provider",
            "OMNIOPD_TEACHER_PROVIDER_NAME": "FakeProvider",
            "OMNIOPD_TEACHER_PROVIDER_KWARGS": "{timeout: 1}",
            "OMNIOPD_VERIFIER_TIMEOUT": "30",
            "OMNIOPD_VERIFIER_MAX_ATTEMPTS": "1",
            "OMNIOPD_VERIFIER_RETRY_DELAY": "0",
            "REFERENCE_KL_COEF": "0.1",
            "ACTOR_PPO_EPOCHS": "1",
            "ACTOR_PPO_MINI_BATCH_SIZE": "2",
            "ACTOR_ROLLOUT_N": "1",
            "ACTOR_ROLLOUT_TEMPERATURE": "1.0",
            "CRITIC_ENABLE": "False",
            "DISTILLATION_USE_TASK_REWARDS": "False",
            "DISTILLATION_LOSS_MAX_CLAMP": "null",
            "DISTILLATION_LOG_PROB_MIN_CLAMP": "null",
            "BENCHMARK_REQUIRE_MEASURED_TEACHER_TOKENS": "false",
            "REFERENCE_KL_TOKEN_CHUNK_SIZE": "2048",
            "BENCHMARK_MAX_STEP_SECONDS": "300",
            "BENCHMARK_MIN_TEACHER_TOKENS_PER_SECOND": "0",
            "BENCHMARK_MAX_TEACHER_TIMEOUTS": "0",
            "BENCHMARK_MAX_VERIFIER_TIMEOUTS": "0",
            "BENCHMARK_MAX_REF_KL_SECONDS": "300",
            "BENCHMARK_MAX_PEAK_MEMORY_GB": "80",
            "BENCHMARK_MIN_AUDITED_TOKEN_RATIO": "0.01",
        }
    )
    return env


def test_omniopd_example_scripts_parse_as_bash() -> None:
    for script_path in SCRIPT_PATHS:
        subprocess.run(["bash", "-n", str(script_path)], cwd=REPO_ROOT, check=True)


def test_omniopd_example_scripts_use_current_verl_config_keys() -> None:
    config_paths = load_generated_config_paths()
    missing_keys: dict[str, list[str]] = {}
    for script_path in SCRIPT_PATHS:
        static_keys, dynamic_keys = extract_script_config_keys(script_path)
        missing = []
        for key in sorted(static_keys):
            if key in config_paths:
                continue
            missing.append(key)
        for key in sorted(dynamic_keys):
            parent_key = key.rsplit(".", maxsplit=1)[0]
            if parent_key in config_paths:
                continue
            missing.append(key)
        if missing:
            missing_keys[script_path.name] = missing

    assert missing_keys == {}


def test_omniopd_benchmark_requires_only_documented_inputs() -> None:
    script_path = REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_benchmark.sh"
    required = set(re.findall(r"^\s*require_env ([A-Z][A-Z0-9_]*)$", script_path.read_text(), re.MULTILINE))
    assert required <= make_benchmark_compose_env().keys()


def test_omniopd_reproduction_script_composes_builtin_teacher_config() -> None:
    script_path = REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_reproduction.sh"

    result = subprocess.run(
        ["bash", str(script_path), "--cfg", "job"],
        cwd=REPO_ROOT,
        env=make_common_compose_env(),
        check=True,
        text=True,
        capture_output=True,
    )

    assert "loss_mode: omniopd_chunk" in result.stdout
    assert "semantic_metric: normalized_edit_distance" in result.stdout


def test_qwen_preflight_builds_default_teacher_router() -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT_PATHS[0]), "--cfg", "job"], cwd=REPO_ROOT, check=True, text=True, capture_output=True
    )
    config = OmegaConf.create(result.stdout)
    OmegaConf.resolve(config)
    resolved = omega_conf_to_dataclass(config.distillation)
    assert list(resolved.teacher_models) == ["default"]
    clients = {key: Mock(spec=LLMServerClient) for key in resolved.teacher_models}
    for resolved_config in (None, resolved):
        builder = create_omniopd_rollout_builder(
            config=config,
            tokenizer=Mock(spec=PreTrainedTokenizerBase),
            teacher_client=clients,
            loss_settings=resolved.distillation_loss.loss_settings,
            has_colocated_reference_policy=True,
            has_initial_actor_reference_policy=True,
            resolved_config=resolved_config,
        )
        assert builder is not None and builder.teacher_rollout_manager.router is not None
        route = builder.teacher_rollout_manager.router.select(None)
        assert route.client is clients["default"]
        assert route.model_config.inference.response_length == resolved.omniopd.chunking.token_count


def test_omniopd_benchmark_script_composes_external_provider_config() -> None:
    script_path = REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_benchmark.sh"

    result = subprocess.run(
        ["bash", str(script_path), "--cfg", "job"],
        cwd=REPO_ROOT,
        env=make_benchmark_compose_env(),
        check=True,
        text=True,
        capture_output=True,
    )

    assert "omniopd/config/non_standard_profile=true" in result.stdout
    assert "continuation_provider_path: external.teacher_provider" in result.stdout
    assert "timeout: 1" in result.stdout


def test_omniopd_benchmark_labels_uppercase_truthy_extensions() -> None:
    script_path = REPO_ROOT / "examples/on_policy_distillation_trainer/run_omniopd_benchmark.sh"
    env = make_benchmark_compose_env()
    env["CRITIC_ENABLE"] = "True"

    result = subprocess.run(
        ["bash", str(script_path), "--cfg", "job"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "omniopd/config/non_standard_profile=true" in result.stdout
