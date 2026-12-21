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

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorData, TensorDict
from transfer_queue import KVBatchMeta

from verl.experimental.omniopd import tq_payload as tq_payload_module
from verl.experimental.omniopd import trainer_branch as trainer_branch_module
from verl.experimental.omniopd import trainer_integration
from verl.experimental.omniopd.teacher_metrics import empty_teacher_metrics
from verl.experimental.omniopd.tq_payload import (
    OMNIOPD_TENSOR_KEYS,
    OmniOPDAsyncRunner,
    OmniOPDMetadata,
    add_omniopd_runtime_metrics,
    add_omniopd_tensor_metrics,
    build_length_mask,
    build_omniopd_tensors_for_batch,
    extend_batch_fields_with_omniopd_tensors,
    get_nested_lengths,
    make_empty_response_diagnostics,
    trim_response_row,
)
from verl.experimental.omniopd.trainer_branch import (
    build_omniopd_required_metadata_keys,
    validate_omniopd_same_policy_samples,
)
from verl.experimental.omniopd.trainer_validation import (
    get_worker_reference_identity_metrics,
    has_initial_actor_reference_policy_config,
    prove_omniopd_initial_reference_policy,
    validate_omniopd_trainer_config,
    validate_reference_identity_metrics,
)
from verl.trainer.distillation.losses import get_distillation_loss_settings
from verl.trainer.ppo.v1 import trainer_base as trainer_base_module
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


class FakeBuilder:
    def __init__(self):
        self.calls = []

    async def build_sample(self, **kwargs):
        self.calls.append(kwargs)
        response_length = len(kwargs["response_ids"])
        tensors = {
            "omniopd_chunk_ids": torch.arange(response_length, dtype=torch.long),
            "omniopd_chunk_targets": torch.tensor([0.25, 0.75], dtype=torch.float32),
            "omniopd_audited_mask": torch.ones(response_length, dtype=torch.bool),
        }
        diagnostics = {
            "omniopd_chunk_scores": [{"target": 0.25, "semantic_evidence": 1.0, "reason": "ok"}],
            "omniopd_chunks": [
                {
                    "chunk_id": 0,
                    "start_token": 0,
                    "end_token": response_length,
                    "text": "x",
                    "reason": "high_entropy",
                }
            ],
            "omniopd_chunk_priors": [0.5],
            "omniopd_token_entropies": kwargs["token_entropies"],
            "omniopd_teacher_metrics": {
                "request_count": 1,
                "retry_count": 0,
                "timeout_count": 0,
                "failure_count": 0,
                "empty_continuation_count": 0,
                "generated_token_count": 2,
                "generated_token_count_is_measured": True,
                "projected_generated_token_count": 2,
                "max_tokens_enforced": True,
                "latency_seconds": [0.5],
                "prefix_token_lengths": [3],
                "provider_usage": {},
            },
            "omniopd_verifier_metrics": {
                "request_count": 1,
                "retry_count": 0,
                "timeout_count": 0,
                "failure_count": 0,
                "latency_seconds": [0.25],
            },
        }
        return {"tensors": tensors, "diagnostics": diagnostics}


def test_teacher_throughput_counts_overlapping_intervals_and_ignores_noops() -> None:
    rows = [make_empty_response_diagnostics()]
    for window in [(1.0, 3.0), (2.0, 4.0)]:
        teacher = empty_teacher_metrics()
        teacher.update(
            request_count=1,
            generated_token_count=30,
            projected_generated_token_count=50,
            generated_token_count_is_measured=True,
            max_tokens_enforced=True,
            rollout_window=window,
            latency_seconds=[2.0],
        )
        row = make_empty_response_diagnostics()
        row.update(empty_response=False, audited_chunk_count=1, omniopd_teacher_metrics=teacher)
        rows.append(row)
    metrics: dict[str, object] = {}
    add_omniopd_runtime_metrics(metrics, rows)
    assert metrics["omniopd/teacher/generated_tokens_measured"] is True
    assert metrics["omniopd/teacher/max_tokens_enforced"] is True
    assert metrics["omniopd/teacher/tokens_per_second"] == 20.0
    assert metrics["omniopd/empty_response_count"] == 1
    add_omniopd_runtime_metrics(metrics, rows[:1])
    assert metrics["omniopd/teacher/generated_tokens_measured"] is False
    assert "omniopd/teacher/tokens_per_second" not in metrics
    unknown = empty_teacher_metrics()
    unknown["projected_generated_token_count"] = 50
    rows[0]["omniopd_teacher_metrics"] = unknown
    add_omniopd_runtime_metrics(metrics, rows)
    assert not metrics["omniopd/teacher/generated_tokens_measured"]
    assert "omniopd/teacher/tokens_per_second" not in metrics


def test_trim_response_row_keeps_tokens_through_last_generated_position():
    response_ids, response_mask, log_probs, entropies = trim_response_row(
        torch.tensor([7, 8, 9, 0]),
        torch.tensor([1, 0, 1, 0]),
        torch.tensor([-0.1, -0.2, -0.3, 0.0]),
        torch.tensor([0.5, 0.4, 0.3, 0.0]),
    )

    assert response_ids == [7, 8, 9]
    assert response_mask == [1, 0, 1]
    assert log_probs == pytest.approx([-0.1, -0.2, -0.3])
    assert entropies == pytest.approx([0.5, 0.4, 0.3])


def test_metadata_from_tq_row_extracts_required_scalar_and_stacked_values():
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "solve"}],
                "extra_info": {"level": 1},
                "agent_name": "single_turn_agent",
            }
        ]
    )

    metadata = OmniOPDMetadata.from_tq_row(
        tq_data,
        row_index=0,
        teacher_key="data_source",
        required_metadata_keys=("data_source", "raw_prompt"),
    )

    assert metadata.data_source == "math"
    assert metadata.teacher_routing_key == "math"
    assert metadata.extra_info == {"level": 1}
    assert metadata.raw_prompt[0].role == "user"


def test_metadata_from_tq_row_requires_materialized_optional_fields():
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "solve"}],
            }
        ]
    )

    with pytest.raises(KeyError, match="extra_info"):
        OmniOPDMetadata.from_tq_row(
            tq_data,
            row_index=0,
            teacher_key="data_source",
            required_metadata_keys=("data_source", "raw_prompt"),
        )


@pytest.mark.asyncio
async def test_failed_sample_drains_other_teacher_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    drained = asyncio.Event()
    builder = FakeBuilder()

    async def build_sample(data_source: str, **kwargs: object) -> None:
        if data_source == "invalid":
            await started.wait()
            raise ValueError("invalid teacher response")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            drained.set()

    monkeypatch.setattr(builder, "build_sample", build_sample)
    rows = [
        {
            "data_source": source,
            "raw_prompt": [{"role": "user", "content": "solve"}],
            "extra_info": {},
            "agent_name": "single_turn_agent",
        }
        for source in ("invalid", "pending")
    ]
    tokens = torch.ones((2, 1), dtype=torch.long)
    with pytest.raises(ValueError, match="invalid teacher response"):
        await build_omniopd_tensors_for_batch(
            builder=builder,
            batch_tags=[{}, {}],
            teacher_key=None,
            prompts=tokens,
            prompt_mask=tokens,
            responses=tokens,
            response_mask=tokens,
            student_log_probs=-tokens.float(),
            token_entropies=tokens.float(),
            tq_data=list_of_dict_to_tensordict(rows),
            required_metadata_keys=("data_source", "raw_prompt"),
        )
    assert drained.is_set()


@pytest.mark.asyncio
async def test_build_omniopd_tensors_for_batch_skips_padding_rows():
    builder = FakeBuilder()
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "solve"}],
                "extra_info": {"level": 1},
                "agent_name": "single_turn_agent",
            },
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "padding"}],
                "extra_info": {},
                "agent_name": "single_turn_agent",
            },
        ]
    )

    tensors, diagnostics = await build_omniopd_tensors_for_batch(
        builder=builder,
        batch_tags=[{"global_steps": 3}, {"is_padding": True}],
        teacher_key="data_source",
        prompts=torch.tensor([[10, 11, 0], [0, 0, 0]]),
        prompt_mask=torch.tensor([[1, 1, 0], [0, 0, 0]]),
        responses=torch.tensor([[7, 8, 0], [0, 0, 0]]),
        response_mask=torch.tensor([[1, 1, 0], [0, 0, 0]]),
        student_log_probs=torch.tensor([[-0.1, -0.2, 0.0], [0.0, 0.0, 0.0]]),
        token_entropies=torch.tensor([[0.5, 0.4, 0.0], [0.0, 0.0, 0.0]]),
        tq_data=tq_data,
        required_metadata_keys=("data_source", "raw_prompt"),
    )

    assert tuple(tensors) == OMNIOPD_TENSOR_KEYS
    assert tensors["omniopd_chunk_ids"].tolist() == [[0, 1, -1], [-1, -1, -1]]
    assert tensors["omniopd_audited_mask"].tolist() == [[True, True, False], [False, False, False]]
    assert diagnostics[1] == {"is_padding": True, "audited_chunk_count": 0}
    assert len(builder.calls) == 1
    assert builder.calls[0]["prompt_ids"] == [10, 11]
    assert builder.calls[0]["teacher_routing_key"] == "math"


@pytest.mark.asyncio
async def test_build_omniopd_tensors_for_batch_noops_empty_response_rows():
    builder = FakeBuilder()
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "solve"}],
                "extra_info": {"level": 1},
                "agent_name": "single_turn_agent",
            },
            {
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "empty"}],
                "extra_info": {},
                "agent_name": "single_turn_agent",
            },
        ]
    )

    tensors, diagnostics = await build_omniopd_tensors_for_batch(
        builder=builder,
        batch_tags=[{"global_steps": 3}, {"global_steps": 3}],
        teacher_key="data_source",
        prompts=torch.tensor([[10, 11, 0], [12, 13, 0]]),
        prompt_mask=torch.tensor([[1, 1, 0], [1, 1, 0]]),
        responses=torch.tensor([[7, 8, 0], [0, 0, 0]]),
        response_mask=torch.tensor([[1, 1, 0], [0, 0, 0]]),
        student_log_probs=torch.tensor([[-0.1, -0.2, 0.0], [0.0, 0.0, 0.0]]),
        token_entropies=torch.tensor([[0.5, 0.4, 0.0], [0.0, 0.0, 0.0]]),
        tq_data=tq_data,
        required_metadata_keys=("data_source", "raw_prompt"),
    )

    assert tensors["omniopd_chunk_ids"].tolist() == [[0, 1, -1], [-1, -1, -1]]
    assert tensors["omniopd_audited_mask"].tolist() == [[True, True, False], [False, False, False]]
    assert diagnostics[1]["empty_response"] is True
    assert diagnostics[1]["is_padding"] is False
    assert diagnostics[1]["audited_chunk_count"] == 0
    assert diagnostics[1]["omniopd_teacher_metrics"]["request_count"] == 0
    assert diagnostics[1]["omniopd_verifier_metrics"]["request_count"] == 0
    assert len(builder.calls) == 1

    metrics: dict[str, object] = {}
    add_omniopd_runtime_metrics(metrics, diagnostics)
    assert metrics["omniopd/empty_response_count"] == 1


def test_compute_omniopd_fields_keeps_extra_info_and_agent_name_optional(monkeypatch):
    builder = FakeBuilder()
    batch = SimpleNamespace(
        keys=["sample"],
        partition_id="train",
        tags=[{"global_steps": 3, "min_global_steps": 3, "max_global_steps": 3}],
        fields=["prompts", "responses", "response_mask", "old_log_probs", "entropy"],
    )
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "prompts": torch.tensor([10, 11]),
                "responses": torch.tensor([7, 8]),
                "response_mask": torch.tensor([1, 1]),
                "old_log_probs": torch.tensor([-0.1, -0.2]),
                "entropy": torch.tensor([0.5, 0.4]),
                "data_source": "math",
                "raw_prompt": [{"role": "user", "content": "solve"}],
            }
        ]
    )
    captured_put = {}

    def kv_batch_get(keys, partition_id, select_fields=None):
        if select_fields == ["extra_info"]:
            raise KeyError(select_fields[0])
        if select_fields == ["agent_name"]:
            raise ValueError("Field agent_name not found")
        if "extra_info" in select_fields or "agent_name" in select_fields:
            raise AssertionError("optional metadata must not be part of the required TQ read")
        return tq_data.select(*select_fields)

    def kv_batch_put(keys, partition_id, fields):
        captured_put["keys"] = keys
        captured_put["partition_id"] = partition_id
        captured_put["fields"] = fields

    runner = OmniOPDAsyncRunner()
    monkeypatch.setattr(tq_payload_module.tq, "kv_batch_get", kv_batch_get)
    monkeypatch.setattr(tq_payload_module.tq, "kv_batch_put", kv_batch_put)
    try:
        tq_payload_module.compute_omniopd_fields(
            rollout_builder=builder,
            async_runner=runner,
            batch=batch,
            metrics={},
            teacher_key="data_source",
            required_metadata_keys=("data_source", "raw_prompt"),
        )
    finally:
        runner.close()

    assert builder.calls[0]["extra_info"] == {}
    assert builder.calls[0]["agent_name"] is None
    assert captured_put["keys"] == ["sample"]
    assert batch.fields == [
        "prompts",
        "responses",
        "response_mask",
        "old_log_probs",
        "entropy",
        *OMNIOPD_TENSOR_KEYS,
    ]


def test_async_runner_reuses_loop_and_rejects_after_close():
    runner = OmniOPDAsyncRunner()

    async def coroutine(value):
        await asyncio.sleep(0)
        return value

    assert runner.run(coroutine(3)) == 3
    runner.close()
    runner.close()
    closed_coroutine = coroutine(4)
    try:
        with pytest.raises(RuntimeError, match="omniopd async runner is closed"):
            runner.run(closed_coroutine)
    finally:
        closed_coroutine.close()


def test_extend_batch_fields_with_omniopd_tensors_appends_to_concrete_field_lists():
    batch_with_fields = SimpleNamespace(fields=["responses", "response_mask", "omniopd_chunk_ids"])
    extend_batch_fields_with_omniopd_tensors(batch_with_fields)
    assert batch_with_fields.fields == [
        "responses",
        "response_mask",
        "omniopd_chunk_ids",
        "omniopd_chunk_targets",
        "omniopd_audited_mask",
    ]

    batch_with_string_field = SimpleNamespace(fields="responses")
    extend_batch_fields_with_omniopd_tensors(batch_with_string_field)
    assert batch_with_string_field.fields == ["responses", *OMNIOPD_TENSOR_KEYS]

    batch_without_selection = SimpleNamespace(fields=None)
    extend_batch_fields_with_omniopd_tensors(batch_without_selection)
    assert batch_without_selection.fields is None


def make_tq_capture_worker(monkeypatch, capture_enabled):
    from verl.single_controller.ray.base import _unwrap_ray_remote
    from verl.trainer.ppo.v1 import agent_loop_tq as agent_loop_tq_module

    worker_class = _unwrap_ray_remote(agent_loop_tq_module.AgentLoopWorkerTQ)
    worker = worker_class.__new__(worker_class)
    worker.capture_omniopd_prefix_context = capture_enabled
    worker.background_tasks = set()
    worker.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "topk_log_probs": 0,
                    "calculate_log_probs": False,
                    "val_kwargs": {"top_p": 1.0, "top_k": -1, "temperature": 0.0},
                    "agent": {"default_agent_loop": "tool_agent"},
                }
            }
        }
    )
    captured_prompts = []

    async def fake_run_prompt(prompt, sampling_params, trajectory, trace=False):
        captured_prompts.append(prompt)

    worker._run_prompt = fake_run_prompt

    async def fake_trajectory_info(global_steps, index, validate):
        return [{"validate": validate}]

    monkeypatch.setattr(agent_loop_tq_module, "get_trajectory_info", fake_trajectory_info)
    return worker, captured_prompts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capture_enabled", "validate", "expect_flag"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
async def test_tq_worker_injects_capture_flag_for_training_rollouts(
    monkeypatch, capture_enabled, validate, expect_flag
):
    worker, captured_prompts = make_tq_capture_worker(monkeypatch, capture_enabled)
    batch = list_of_dict_to_tensordict(
        [
            {
                "agent_name": "tool_agent",
                "uid": "prompt-0",
                "raw_prompt": [{"role": "user", "content": "question"}],
                "index": 0,
                "global_steps": 0,
            }
        ]
    )
    batch["validate"] = NonTensorData(validate)

    await worker.generate_sequences(batch)
    await asyncio.gather(*worker.background_tasks)

    assert len(captured_prompts) == 1
    if expect_flag:
        assert captured_prompts[0]["capture_omniopd_prefix_context"] is True
    else:
        assert "capture_omniopd_prefix_context" not in captured_prompts[0]


def test_validate_omniopd_same_policy_samples_rejects_stale_rows():
    validate_omniopd_same_policy_samples(
        [{"global_steps": 6, "min_global_steps": 5, "max_global_steps": 5}, {"is_padding": True}],
        expected_policy_version=5,
    )

    with pytest.raises(ValueError, match="strict same-policy"):
        validate_omniopd_same_policy_samples(
            [{"global_steps": 4, "min_global_steps": 4, "max_global_steps": 5}],
            expected_policy_version=5,
        )

    with pytest.raises(ValueError, match="strict same-policy"):
        validate_omniopd_same_policy_samples(
            [{"global_steps": 4, "min_global_steps": 4, "max_global_steps": 4}],
            expected_policy_version=5,
        )


def test_build_omniopd_required_metadata_keys_deduplicates_teacher_key():
    config = OmegaConf.create({"distillation": {"teacher_key": "data_source"}})
    assert build_omniopd_required_metadata_keys(config) == ("data_source", "raw_prompt")

    config = OmegaConf.create({"distillation": {"teacher_key": "teacher_route"}})
    assert build_omniopd_required_metadata_keys(config) == ("data_source", "raw_prompt", "teacher_route")


def test_trainer_integration_reexports_compute_omniopd_fields():
    assert trainer_integration.compute_omniopd_fields is not None


def test_prompt_mask_uses_lengths_so_token_id_zero_can_be_valid():
    lengths = get_nested_lengths(torch.tensor([[0, 12, 0]]))
    mask = build_length_mask(torch.tensor([3]), width=5, device=torch.device("cpu"))

    assert lengths.tolist() == [3]
    assert mask.tolist() == [[True, True, True, False, False]]


def test_omniopd_audited_ratio_uses_valid_response_tokens():
    metrics = {}
    tensors = {
        "omniopd_chunk_ids": torch.tensor([[0, 0, -1]]),
        "omniopd_chunk_targets": torch.tensor([[0.5]]),
        "omniopd_audited_mask": torch.tensor([[True, True, False]]),
    }

    add_omniopd_tensor_metrics(
        metrics,
        tensors,
        diagnostics=[{"audited_chunk_count": 1}],
        response_mask=torch.tensor([[1, 1, 0]]),
    )

    assert metrics["omniopd/audited_token_ratio"] == 1.0


def test_omniopd_fit_records_standard_and_omniopd_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    class MinimalPPOTrainer(trainer_base_module.PPOTrainer):
        def on_sample_end(self):
            pass

        def on_step_end(self):
            pass

    trainer = MinimalPPOTrainer.__new__(MinimalPPOTrainer)
    trainer.global_steps = 2
    trainer.total_training_steps = 3
    trainer.steps_per_epoch = None
    trainer._resume_checkpoint_dir = "/resume/global_step_2"
    trainer.config = OmegaConf.create(
        {
            "global_profiler": {"steps": None},
            "actor_rollout_ref": {"model": {}, "rollout": {}},
            "distillation": {"distillation_loss": {"use_task_rewards": False}},
            "trainer": {
                "project_name": "test",
                "experiment_name": "test",
                "logger": "console",
                "val_before_train": False,
                "total_epochs": 1,
                "save_freq": 1,
                "test_freq": -1,
                "rollout_data_dir": None,
            },
        }
    )
    trainer.omniopd_rollout_builder = object()
    runner = MagicMock(spec=OmniOPDAsyncRunner)
    trainer.omniopd_async_runner = runner
    trainer.use_critic = True
    trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 1)
    trainer._rollout_moe_lb_metrics_accumulator = trainer_base_module.RolloutMoELoadBalanceMetricsAccumulator()
    batch = KVBatchMeta(
        keys=["sample_0_0", "sample_1_0"],
        partition_id="train",
        tags=[
            {"min_global_steps": 2, "max_global_steps": 2},
            {"min_global_steps": 2, "max_global_steps": 2},
        ],
    )
    tq_data = list_of_dict_to_tensordict(
        [
            {
                "prompts": torch.tensor([10, 11]),
                "responses": torch.tensor([7, 8]),
                "response_mask": torch.tensor([1, 1]),
                "num_turns": torch.tensor(1),
                "entropy": torch.tensor([0.1, 0.2]),
                "omniopd_chunk_ids": torch.tensor([0, 0]),
                "omniopd_chunk_targets": torch.tensor([0.25]),
                "omniopd_audited_mask": torch.tensor([True, True]),
            },
            {
                "prompts": torch.tensor([12]),
                "responses": torch.tensor([9]),
                "response_mask": torch.tensor([1]),
                "num_turns": torch.tensor(2),
                "entropy": torch.tensor([0.3]),
                "omniopd_chunk_ids": torch.tensor([0, -1]),
                "omniopd_chunk_targets": torch.tensor([0.75]),
                "omniopd_audited_mask": torch.tensor([True, False]),
            },
        ]
    )
    forbidden_fields = {"values", "advantages", "returns", "rm_scores", "token_level_rewards"}
    clear = MagicMock()

    def kv_batch_get(keys: list[str], partition_id: str, select_fields: list[str]) -> TensorDict:
        clear.assert_not_called()
        assert keys == batch.keys
        assert partition_id == batch.partition_id
        assert not forbidden_fields.intersection(select_fields)
        return tq_data.select(*select_fields)

    def save_checkpoint() -> None:
        clear.assert_called_once_with(keys=batch.keys, partition_id=batch.partition_id)

    streaming_dataloader = MagicMock()
    streaming_dataloader.load_checkpoint.remote.return_value = {"resume_metric": 1}
    trainer._start_profiling = MagicMock()
    trainer._stop_profiling = MagicMock()
    trainer._shutdown_dump_executor = MagicMock()
    trainer._save_checkpoint = MagicMock(side_effect=save_checkpoint)
    trainer.step = MagicMock(return_value=batch)
    logger = MagicMock()
    monkeypatch.setattr(trainer_base_module, "Tracking", MagicMock(return_value=logger))
    monkeypatch.setattr(trainer_base_module, "ValidationGenerationsLogger", MagicMock())
    monkeypatch.setattr(trainer_base_module, "DapoFilteredRewardTableLogger", MagicMock())
    monkeypatch.setattr(trainer_base_module, "SkipManager", MagicMock())
    monkeypatch.setattr(trainer_base_module.ray, "get", lambda value: value)
    monkeypatch.setattr(trainer_base_module.tq, "kv_batch_get", kv_batch_get)
    monkeypatch.setattr(trainer_base_module.tq, "kv_clear", clear)

    trainer.fit(streaming_dataloader=streaming_dataloader)

    streaming_dataloader.load_checkpoint.remote.assert_called_once_with("/resume/global_step_2", 3)
    trainer._save_checkpoint.assert_called_once_with()
    runner.close.assert_called_once_with()
    metrics = logger.log.call_args.kwargs["data"]
    assert metrics["resume_metric"] == 1
    assert metrics["training/global_step"] == 3
    assert "training/epoch" not in metrics
    assert metrics["training/omniopd_target_mean"] == 0.5
    assert metrics["training/omniopd_audited_token_ratio"] == 1.0
    assert "critic/advantages/mean" not in metrics
    assert metrics["perf/total_num_tokens"] == 6
    assert metrics["training/num_turns/mean"] == 1.5
    assert metrics["training/off_policy/trajectory_spans/mean"] == 1.0


def test_omniopd_step_allows_missing_teacher_key_for_external_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    class MinimalPPOTrainer(trainer_base_module.PPOTrainer):
        def on_sample_end(self):
            pass

        def on_step_end(self):
            pass

    trainer = MinimalPPOTrainer.__new__(MinimalPPOTrainer)
    trainer.global_steps = 1
    trainer.parameter_sync_step = 1
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": 1},
            "actor_rollout_ref": {"rollout": {"temperature": 1.0}},
            "distillation": {
                "distillation_loss": {"use_task_rewards": False},
            },
        }
    )
    trainer.omniopd_rollout_builder = object()
    trainer.omniopd_async_runner = MagicMock(spec=OmniOPDAsyncRunner)
    batch = KVBatchMeta(keys=["sample_0_0"], partition_id="train", tags=[{"global_steps": 1}])
    trainer.streaming_dataloader = MagicMock()
    trainer.streaming_dataloader.sample.remote.return_value = (batch, {"evictions": 2}, 1)
    after_sample = MagicMock(return_value=batch)
    monkeypatch.setattr(trainer_base_module.ray, "get", lambda value: value)
    monkeypatch.setattr(trainer_base_module, "run_omniopd_after_sample", after_sample)

    metrics: dict[str, object] = {}
    result = trainer.step(metrics=metrics, timing_raw={})

    trainer.streaming_dataloader.sample.remote.assert_called_once_with(1, 1, "train", None)
    assert result.keys == batch.keys
    assert result.tags == batch.tags
    assert metrics["evictions"] == 2
    assert batch.extra_info["temperature"] == 1.0
    assert after_sample.call_args.kwargs["teacher_key"] is None
    assert after_sample.call_args.kwargs["required_metadata_keys"] == ("data_source", "raw_prompt")


def test_standard_actor_ref_config_counts_as_initial_reference_policy():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "actor", "lora_rank": 0},
                "ref": {},
            }
        }
    )
    assert has_initial_actor_reference_policy_config(config)

    config.actor_rollout_ref.model.lora_rank = 8
    assert not has_initial_actor_reference_policy_config(config)


class FakeIdentityWorkerGroup:
    def compute_omniopd_policy_fingerprint(self, policy_name):
        return "same"

    def compute_omniopd_reference_identity_metrics(self, probe_batch):
        return {
            "omniopd_reference_identity_max_kl": 0.0,
            "omniopd_reference_identity_max_logprob_diff": 0.01,
        }


class FakeProbeBatch:
    def __len__(self):
        return 1


def test_reference_identity_probe_enforces_metric_thresholds():
    metrics = prove_omniopd_initial_reference_policy(
        actor_rollout_ref_wg=FakeIdentityWorkerGroup(),
        probe_batch=FakeProbeBatch(),
        is_resume=False,
        initial_actor_fingerprint=None,
        reference_fingerprint=None,
        max_kl=0.0,
        max_logprob_diff=0.02,
    )

    assert metrics["omniopd/reference_identity_max_kl"] == 0.0
    assert metrics["omniopd/reference_identity_max_logprob_diff"] == 0.01
    with pytest.raises(ValueError, match="exceeded tolerance"):
        prove_omniopd_initial_reference_policy(
            actor_rollout_ref_wg=FakeIdentityWorkerGroup(),
            probe_batch=FakeProbeBatch(),
            is_resume=False,
            initial_actor_fingerprint=None,
            reference_fingerprint=None,
            max_kl=0.0,
            max_logprob_diff=0.001,
        )


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_identity_probe_rejects_invalid_output_on_a_later_rank(invalid: float) -> None:
    first = {"omniopd_reference_identity_max_kl": 0.0, "omniopd_reference_identity_max_logprob_diff": 0.0}
    for name in first:
        second = {**first, name: invalid}
        group = SimpleNamespace(compute_omniopd_reference_identity_metrics=lambda batch, row=second: [first, None, row])
        with pytest.raises(ValueError, match="finite"):
            get_worker_reference_identity_metrics(group, FakeProbeBatch())
        with pytest.raises(ValueError, match="nonfinite"):
            validate_reference_identity_metrics(
                {key.replace("omniopd_", "omniopd/"): value for key, value in second.items()}, 0.1, 0.1
            )


@pytest.mark.parametrize("batch_size", [1, 2])
def test_branch_requires_one_balanced_actor_batch(monkeypatch: pytest.MonkeyPatch, batch_size: int) -> None:
    batch = SimpleNamespace(tags=[{"global_steps": 0, "min_global_steps": 0, "max_global_steps": 0}])
    trainer = SimpleNamespace(
        global_steps=1,
        use_critic=False,
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=[]),
        config=OmegaConf.create(
            {
                "distillation": {"distillation_loss": {"use_task_rewards": False}},
                "trainer": {"critic_warmup": 0},
                "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 1}, "rollout": {"n": 1}},
            }
        ),
    )
    trainer.old_log_prob_called = False
    trainer.actor_update_called = False

    def compute_old_log_prob(batch, metrics):
        trainer.old_log_prob_called = True
        return batch

    def update_actor(batch, metrics):
        trainer.actor_update_called = True
        return batch

    trainer._compute_old_log_prob = compute_old_log_prob
    trainer._update_actor = update_actor
    trainer._balance_batch = lambda batch, metrics: SimpleNamespace(tags=batch.tags * batch_size)
    monkeypatch.setattr(trainer_branch_module, "prove_omniopd_reference_identity", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_branch_module, "compute_omniopd_fields", lambda **kwargs: kwargs["batch"])

    def run_branch() -> None:
        trainer_branch_module.run_omniopd_after_sample(
            trainer=trainer,
            batch=batch,
            metrics={},
            timing_raw={},
            rollout_builder=object(),
            async_runner=object(),
            teacher_key=None,
            required_metadata_keys=("data_source", "raw_prompt"),
        )

    if batch_size > 1:
        with pytest.raises(ValueError, match="one actor update"):
            run_branch()
        assert not trainer.old_log_prob_called and not trainer.actor_update_called
        return
    run_branch()
    assert trainer.old_log_prob_called
    assert trainer.actor_update_called


def make_omniopd_trainer_config(strategy: str = "fsdp", use_fused_kernels: bool = False) -> DictConfig:
    return OmegaConf.create(
        {
            "trainer": {
                "use_v1": True,
                "rollout_data_dir": None,
                "v1": {"trainer_mode": "sync", "sampler": {"max_off_policy_threshold": 1}},
            },
            "actor_rollout_ref": {
                "actor": {
                    "loss_agg_mode": "seq-mean-token-sum",
                    "strategy": strategy,
                    "ppo_epochs": 1,
                    "ppo_mini_batch_size": 8,
                },
                "rollout": {"n": 2},
                "model": {"use_fused_kernels": use_fused_kernels},
            },
            "data": {"train_batch_size": 8},
            "distillation": {"omniopd": {"reference_kl": {"enable_megatron": False}}},
        }
    )


def validate_omniopd(config: DictConfig) -> None:
    validate_omniopd_trainer_config(
        config=config,
        loss_settings=get_distillation_loss_settings("omniopd_chunk"),
        has_actor_rollout_ref_worker=True,
        has_initial_actor_reference_policy=True,
        actor_dp_size=1,
        required_batch_multiple=1,
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("actor_rollout_ref.actor.ppo_epochs", 2),
        ("actor_rollout_ref.actor.ppo_mini_batch_size", 4),
        ("trainer.v1.sync.parameter_sync_step", 2),
    ],
)
def test_reject_multiple_updates_per_rollout(path: str, value: int) -> None:
    config = make_omniopd_trainer_config()
    OmegaConf.update(config, path, value)
    with pytest.raises(ValueError, match=path.split(".")[-1]):
        validate_omniopd(config)


@pytest.mark.parametrize("threshold", [None, 0, 2])
def test_omniopd_requires_strict_sampler_threshold(threshold: int | None) -> None:
    config = make_omniopd_trainer_config()
    config.trainer.v1.sampler.max_off_policy_threshold = threshold
    with pytest.raises(ValueError, match="max_off_policy_threshold=1"):
        validate_omniopd(config)


def test_reference_identity_probe_validates_reference_fingerprint_on_resume():
    metrics = prove_omniopd_initial_reference_policy(
        actor_rollout_ref_wg=FakeIdentityWorkerGroup(),
        probe_batch=FakeProbeBatch(),
        is_resume=True,
        initial_actor_fingerprint="same",
        reference_fingerprint="same",
        max_kl=0.0,
        max_logprob_diff=0.02,
    )

    assert metrics["omniopd/reference_identity_max_kl"] == 0.0
    assert metrics["omniopd/reference_identity_max_logprob_diff"] == 0.0


def test_trainer_branch_uses_checkpoint_metadata_for_resume_identity(monkeypatch):
    trainer = SimpleNamespace(
        omniopd_reference_identity_proven=False,
        global_steps=1,
        omniopd_resumed_from_checkpoint=True,
        omniopd_initial_actor_fingerprint="initial",
        omniopd_reference_fingerprint="initial",
        actor_rollout_wg=object(),
        config=OmegaConf.create(
            {
                "distillation": {
                    "omniopd": {
                        "reference_kl": {
                            "identity_probe_max_kl": 0.0,
                            "identity_probe_max_logprob_diff": 0.0,
                        }
                    }
                }
            }
        ),
    )
    captured = {}

    def prove_identity(**kwargs):
        captured["is_resume"] = kwargs["is_resume"]
        return {"omniopd/reference_identity_max_kl": 0.0}

    def fail_fingerprint(*args, **kwargs):
        raise AssertionError("fresh fingerprint path should not run")

    monkeypatch.setattr(trainer_branch_module, "prove_omniopd_initial_reference_policy", prove_identity)
    monkeypatch.setattr(trainer_branch_module, "get_worker_policy_fingerprint", fail_fingerprint)
    metrics = {}

    trainer_branch_module.prove_omniopd_reference_identity(trainer, FakeProbeBatch(), metrics)

    assert captured["is_resume"] is True
    assert metrics["omniopd/reference_identity_max_kl"] == 0.0
    assert trainer.omniopd_reference_identity_proven is True


def test_omniopd_unqualified_backends_fail_before_rollout_work():
    for strategy in ("fsdp2", "veomni", "megatron", "torchtitan", "automodel", "mindspeed"):
        with pytest.raises(ValueError, match="supports only"):
            validate_omniopd(make_omniopd_trainer_config(strategy=strategy))
    megatron_config = make_omniopd_trainer_config(strategy="megatron")
    megatron_config.distillation.omniopd.reference_kl.enable_megatron = True
    validate_omniopd(megatron_config)


@pytest.mark.parametrize(("actor_pp", "ref_pp"), [(2, 1), (1, 2), (2, 2)])
def test_reject_pipeline_parallel_reference_calls(actor_pp: int, ref_pp: int) -> None:
    config = make_omniopd_trainer_config(strategy="megatron")
    config.distillation.omniopd.reference_kl.enable_megatron = True
    config.actor_rollout_ref.actor.megatron = {"pipeline_model_parallel_size": actor_pp}
    config.actor_rollout_ref.ref = {"megatron": {"pipeline_model_parallel_size": ref_pp}}
    with pytest.raises(ValueError, match="pipeline_model_parallel_size=1"):
        validate_omniopd(config)


def test_omniopd_fused_kernels_fails_before_rollout_work():
    with pytest.raises(ValueError, match="use_fused_kernels=False"):
        validate_omniopd(make_omniopd_trainer_config(use_fused_kernels=True))
    validate_omniopd(make_omniopd_trainer_config(use_fused_kernels=False))
