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

from types import SimpleNamespace

import pytest

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import ToolResponse
from verl.workers.rollout.replica import TokenOutput


class PlainToolParser:
    @property
    def stop_token_ids(self) -> list[int]:
        return []

    async def extract_tool_calls(self, response_ids: list[int], tools: list[object]) -> tuple[str, list[FunctionCall]]:
        del response_ids, tools
        return "plain", []


class FakeServerManager:
    async def generate(self, **kwargs) -> TokenOutput:
        del kwargs
        return TokenOutput(token_ids=[42], extra_fields={})


def make_agent_data() -> AgentData:
    agent_data = AgentData(
        messages=[{"role": "user", "content": "question"}],
        image_data=[],
        video_data=[],
        audio_data=None,
        mm_processor_kwargs={},
        metrics={},
        request_id="request",
        tools_kwargs={},
    )
    agent_data.omniopd_capture_enabled = True
    agent_data.omniopd_transcript_messages = [{"role": "user", "content": "question"}]
    agent_data.omniopd_active_tool_schemas = [{"type": "function", "function": {"name": "search"}}]
    agent_data.omniopd_all_tool_schemas = [{"type": "function", "function": {"name": "search"}}]
    return agent_data


def make_loop() -> ToolAgentLoop:
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.max_parallel_calls = 4
    loop.response_length = 8
    return loop


def test_tool_agent_omniopd_capture_serializes_assistant_and_tool_context() -> None:
    loop = make_loop()
    agent_data = make_agent_data()
    agent_data.response_mask = [1, 1, 0]
    agent_data.tool_calls = [FunctionCall(name="search", arguments='{"query": "x"}', tool_call_id="call_1")]

    loop.capture_omniopd_assistant_turn(
        agent_data,
        [{"role": "user", "content": "question"}],
        0,
        2,
        "",
    )
    loop.capture_omniopd_tool_results(
        agent_data,
        [{"role": "tool", "content": "answer", "tool_call_id": "call_1"}],
        2,
        3,
    )
    loop.finalize_omniopd_capture(agent_data)

    assert agent_data.extra_fields["omniopd_assistant_turn_spans"] == [
        {"start_token": 0, "end_token": 2, "role": "assistant_tool_call"}
    ]
    assert agent_data.extra_fields["omniopd_response_role_mask"] == [
        "assistant_tool_call",
        "assistant_tool_call",
        "tool_response",
    ]
    assert agent_data.extra_fields["omniopd_message_snapshots"] == [[{"role": "user", "content": "question"}]]
    assistant_message = agent_data.extra_fields["omniopd_assistant_messages"][0]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["tool_calls"][0]["id"] == "call_1"
    assert assistant_message["tool_calls"][0]["function"]["name"] == "search"
    assert agent_data.extra_fields["omniopd_tool_result_messages"] == [
        [{"role": "tool", "content": "answer", "tool_call_id": "call_1"}]
    ]
    assert agent_data.extra_fields["omniopd_active_tool_schemas"] == [
        {"type": "function", "function": {"name": "search"}}
    ]


def test_tool_agent_omniopd_capture_clips_spans_to_response_length() -> None:
    loop = make_loop()
    loop.response_length = 1
    agent_data = make_agent_data()
    agent_data.response_mask = [1, 1]

    loop.capture_omniopd_assistant_turn(
        agent_data,
        [{"role": "user", "content": "question"}],
        0,
        2,
        "answer",
    )
    loop.finalize_omniopd_capture(agent_data)

    assert agent_data.extra_fields["omniopd_assistant_turn_spans"] == [
        {"start_token": 0, "end_token": 1, "role": "assistant_text"}
    ]
    assert agent_data.extra_fields["omniopd_response_role_mask"] == ["assistant_text"]


@pytest.mark.asyncio
async def test_tool_agent_omniopd_generation_limit_does_not_reuse_stale_tool_calls() -> None:
    loop = make_loop()
    loop.enable_continuous_token = False
    loop.tool_parser = PlainToolParser()
    loop.tools = {}
    loop.server_manager = FakeServerManager()
    loop.response_length = 1
    loop.max_assistant_turns = 0
    loop.max_user_turns = 0
    agent_data = make_agent_data()
    agent_data.prompt_ids = [7]
    agent_data.tool_calls = [FunctionCall(name="search", arguments='{"query": "old"}', tool_call_id="old_call")]

    state = await loop._handle_generating_state(agent_data, {})
    loop.finalize_omniopd_capture(agent_data)

    assert state is AgentState.TERMINATED
    assert agent_data.tool_calls == []
    assert agent_data.extra_fields["omniopd_assistant_turn_spans"] == [
        {"start_token": 0, "end_token": 1, "role": "assistant_text"}
    ]
    assert "tool_calls" not in agent_data.extra_fields["omniopd_assistant_messages"][0]


@pytest.mark.asyncio
async def test_tool_agent_omniopd_continuous_limit_captures_tool_results() -> None:
    loop = make_loop()
    loop.enable_continuous_token = True
    loop.tool_schemas = []
    loop.response_length = 4

    async def fake_call_tool(tool_call, tools_kwargs, agent_data):
        del tool_call, tools_kwargs, agent_data
        return ToolResponse(text="answer"), None, {}

    async def fake_ct_merge_non_assistant_msg(*args, **kwargs):
        del args, kwargs
        return SimpleNamespace(token_ids=[7, 8, 9, 10]), [1, 1, 0, 0], None

    loop._call_tool = fake_call_tool
    loop.ct_merge_non_assistant_msg = fake_ct_merge_non_assistant_msg
    agent_data = make_agent_data()
    agent_data.prompt_ids = [7, 8]
    agent_data.response_mask = [1, 1]
    agent_data.tool_calls = [FunctionCall(name="search", arguments='{"query": "x"}', tool_call_id="call_1")]
    loop.capture_omniopd_assistant_turn(
        agent_data,
        [{"role": "user", "content": "question"}],
        0,
        2,
        "",
    )

    state = await loop._handle_processing_tools_state(agent_data)
    loop.finalize_omniopd_capture(agent_data)

    assert state is AgentState.TERMINATED
    assert agent_data.response_mask == [1, 1, 0, 0]
    assert agent_data.extra_fields["omniopd_tool_result_messages"] == [
        [{"role": "tool", "content": "answer", "tool_call_id": "call_1"}]
    ]
    assert agent_data.extra_fields["omniopd_response_role_mask"] == [
        "assistant_tool_call",
        "assistant_tool_call",
        "tool_response",
        "tool_response",
    ]
