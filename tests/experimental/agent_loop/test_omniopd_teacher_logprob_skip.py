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

import pytest

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker


class FailingTeacherServerManager:
    async def compute_teacher_logprobs_single(self, **kwargs: object) -> None:
        raise AssertionError("teacher manager should not be called")


class RecordingTeacherServerManager:
    def __init__(self) -> None:
        self.routing_key: object = None
        self.mm_processor_output: object = None

    async def compute_teacher_logprobs_single(self, **kwargs: object) -> tuple[list[int], list[float]]:
        self.routing_key = kwargs["routing_key"]
        self.mm_processor_output = kwargs["mm_processor_output"]
        return [1, 2], [-0.1, -0.2]


def make_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[10],
        response_ids=[20],
        response_mask=[1],
        metrics=AgentLoopMetrics(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("use_teacher", "validate"), [(False, False), (False, True), (True, True)])
async def test_rollout_verification_or_validation_skips_agent_loop_teacher_logprobs(
    use_teacher: bool, validate: bool
) -> None:
    worker = object.__new__(AgentLoopWorker)
    worker.use_agent_loop_teacher_logprobs = use_teacher
    worker.teacher_server_manager = FailingTeacherServerManager()
    output = make_output()

    await worker._compute_teacher_logprobs(
        output,
        prompt_ids=[10],
        response_ids=[20],
        validate=validate,
        sample_kwargs={"data_source": "math"},
    )

    assert output.extra_fields == {}


@pytest.mark.asyncio
async def test_teacher_logprob_distillation_still_uses_agent_loop_teacher_manager() -> None:
    worker = object.__new__(AgentLoopWorker)
    worker.use_agent_loop_teacher_logprobs = True
    worker.teacher_key = "data_source"
    worker.teacher_server_manager = RecordingTeacherServerManager()
    output = make_output()
    output.mm_processor_output = [{"video_grid_thw": [1, 2, 2]}]

    await worker._compute_teacher_logprobs(
        output,
        prompt_ids=[10],
        response_ids=[20],
        validate=False,
        sample_kwargs={"data_source": "math"},
    )

    assert worker.teacher_server_manager.routing_key == "math"
    assert worker.teacher_server_manager.mm_processor_output == output.mm_processor_output
    assert output.extra_fields["teacher_ids"] == [1, 2]
    assert output.extra_fields["teacher_logprobs"] == [-0.1, -0.2]
