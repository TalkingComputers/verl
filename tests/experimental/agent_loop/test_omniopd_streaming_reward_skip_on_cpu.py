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

"""Reward-free distillation must not stream reward scores for training rollouts.

Datasets for such runs (e.g. OmniOPD with use_task_rewards=False) may carry no
reward_model/ground-truth fields, and the rule-based scorer raises KeyError on
them. Validation rollouts are still scored so reward-carrying datasets keep
their validation metrics.
"""

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.distillation import need_streaming_reward_score


def make_config(distillation_enabled: bool, use_task_rewards: bool, loss_mode: str = "omniopd_chunk"):
    return OmegaConf.create(
        {
            "distillation": {
                "enabled": distillation_enabled,
                "distillation_loss": {"loss_mode": loss_mode, "use_task_rewards": use_task_rewards},
            }
        }
    )


@pytest.mark.parametrize(
    ("distillation_enabled", "use_task_rewards", "expected"),
    [
        (False, False, True),
        (False, True, True),
        (True, True, True),
        (True, False, False),
    ],
)
def test_need_streaming_reward_score_predicate(distillation_enabled, use_task_rewards, expected):
    assert need_streaming_reward_score(make_config(distillation_enabled, use_task_rewards)) is expected


@pytest.mark.parametrize("loss_mode", ["k1", "k3", "forward_kl_topk"])
def test_existing_distillation_modes_keep_streaming_scores(loss_mode: str) -> None:
    assert need_streaming_reward_score(make_config(True, False, loss_mode)) is True


def test_need_streaming_reward_score_accepts_distillation_node():
    config = make_config(True, False)
    assert need_streaming_reward_score(config.distillation) is False
    assert need_streaming_reward_score(None) is True


def make_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[10],
        response_ids=[20],
        response_mask=[1],
        metrics=AgentLoopMetrics(),
        extra_fields={"min_global_steps": 0, "max_global_steps": 0},
    )


class ScoreRecorder:
    def __init__(self):
        self.calls = 0

    async def record(self, outputs, kwargs):
        self.calls += 1


def make_tq_postprocess_worker(monkeypatch, need_score: bool):
    from verl.single_controller.ray.base import _unwrap_ray_remote
    from verl.trainer.ppo.v1 import agent_loop_tq as agent_loop_tq_module

    worker_class = _unwrap_ray_remote(agent_loop_tq_module.AgentLoopWorkerTQ)
    worker = worker_class.__new__(worker_class)
    worker.need_streaming_reward_score = need_score

    recorder = ScoreRecorder()

    async def fake_compute_score(outputs, kwargs):
        await recorder.record(outputs, kwargs)

    async def fake_compute_teacher_logprobs(output, prompt_ids, response_ids, validate, sample_kwargs=None):
        return None

    worker._compute_score = fake_compute_score
    worker._compute_teacher_logprobs = fake_compute_teacher_logprobs
    worker._compute_multi_modal_inputs = lambda output, input_ids: None

    def fake_position_ids(
        input_ids: torch.Tensor, attention_mask: torch.Tensor, multi_modal_inputs: object
    ) -> torch.Tensor:
        return torch.arange(input_ids.size(1)).expand(1, 4, -1)

    worker._compute_position_ids = fake_position_ids

    put_calls = []

    async def fake_kv_batch_put(
        keys: list[str], fields: TensorDict, tags: list[dict[str, object]], partition_id: str
    ) -> None:
        put_calls.append({"keys": keys, "partition_id": partition_id, "fields": fields})

    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", fake_kv_batch_put)
    return worker, recorder, put_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("need_score", "validate", "expect_score_calls"),
    [
        (False, False, 0),
        (False, True, 1),
        (True, False, 1),
        (True, True, 1),
    ],
)
async def test_tq_postprocess_gates_streaming_reward(
    monkeypatch: pytest.MonkeyPatch, need_score: bool, validate: bool, expect_score_calls: int
) -> None:
    worker, recorder, put_calls = make_tq_postprocess_worker(monkeypatch, need_score)
    output = make_output()
    if not validate:
        output.extra_fields["omniopd_response_role_mask"] = ["assistant_text"]

    await worker._agent_loop_postprocess(
        output,
        validate,
        uid="prompt-0",
        session_id=0,
        global_steps=0,
    )

    assert recorder.calls == expect_score_calls
    assert len(put_calls) == 1
    assert put_calls[0]["keys"] == ["prompt-0_0_0"]
    assert put_calls[0]["partition_id"] == ("val" if validate else "train")
    fields = put_calls[0]["fields"]
    assert fields["position_ids"].shape == (1, 4, 2)
    assert ("omniopd_response_role_mask" in fields.keys()) is not validate


@pytest.mark.asyncio
@pytest.mark.parametrize(("capture", "validate"), [(True, False), (False, False), (True, True)])
async def test_teacher_media_round_trip_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, capture: bool, validate: bool
) -> None:
    from verl.experimental.omniopd.tq_payload import OmniOPDMetadata

    worker, recorder, writes = make_tq_postprocess_worker(monkeypatch, need_score=False)
    worker.capture_omniopd_multimodal_context = capture
    output = make_output()
    output.multi_modal_data = {"images": ["photo"], "videos": ["frames"], "audios": ["sound"]}
    output.mm_processor_kwargs = {"sampling_rate": 16000}
    output.mm_processor_output = [{"format": "processor_output"}]
    await worker._agent_loop_postprocess(
        output,
        validate,
        uid="media",
        session_id=0,
        global_steps=0,
        agent_name="single_turn_agent",
        raw_prompt=[{"role": "user", "content": [{"type": "image"}]}],
        data_source="vision",
        extra_info={},
    )
    assert recorder.calls == int(validate)
    fields = writes[0]["fields"]
    if not capture or validate:
        assert "multi_modal_data" not in fields.keys()
        return
    row = OmniOPDMetadata.from_tq_row(fields, 0, None, ("data_source", "raw_prompt"))
    assert row.multi_modal_data == {**output.multi_modal_data, "mm_processor_output": output.mm_processor_output}
    assert row.mm_processor_kwargs == output.mm_processor_kwargs


def test_worker_init_derives_streaming_reward_attribute():
    """The attribute the postprocess gates on must come from the shared predicate."""
    worker = object.__new__(AgentLoopWorker)
    worker.need_streaming_reward_score = need_streaming_reward_score(make_config(True, False))
    assert worker.need_streaming_reward_score is False
    worker.need_streaming_reward_score = need_streaming_reward_score(make_config(False, False))
    assert worker.need_streaming_reward_score is True
