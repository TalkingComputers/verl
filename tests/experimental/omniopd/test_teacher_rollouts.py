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
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import AsyncMock, Mock

import pytest
from tokenizers import Tokenizer, decoders, models, processors
from transformers import PreTrainedTokenizerFast

from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.experimental.omniopd.teacher_metrics import validate_teacher_continuation_batch
from verl.experimental.omniopd.teacher_prefix import (
    Message,
    OmniOPDTeacherPrefixCache,
    OmniOPDTeacherPrefixContext,
    OmniOPDTeacherRuntime,
    build_teacher_prefix_cache_key,
    build_teacher_prefix_contexts,
    render_teacher_prefix_ids,
)
from verl.experimental.omniopd.teacher_provider import (
    DefaultVerlTeacherContinuationProvider,
    OmniOPDTeacherContinuationRequest,
    TeacherClientRoute,
    TeacherClientRouter,
    call_teacher_generate_with_retry,
    extract_teacher_multimodal_payload,
    get_teacher_semaphore_set,
    load_teacher_continuation_provider,
    make_teacher_rollout_sampling_params,
)
from verl.experimental.omniopd.teacher_rollout import OmniOPDTeacherRolloutManager, visible_teacher_media
from verl.experimental.teacher_loop.teacher_model import MultiTeacherModelManager
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.sglang.utils.sglang_utils import build_sglang_image_payload


class StudentTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class TeacherTokenizer(StudentTokenizer):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(character) for character in text]


class TemplateCall(TypedDict):
    messages: list[dict[str, object]]
    tokenize: bool
    add_generation_prompt: bool
    continue_final_message: bool
    kwargs: dict[str, object]


class TeacherProcessingClass:
    def __init__(self) -> None:
        self.calls: list[TemplateCall] = []
        self.tokenizer = TeacherTokenizer()

    def apply_chat_template(
        self,
        messages: list[dict[str, object]],
        tokenize: bool,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        **kwargs: object,
    ) -> list[int] | str:
        assert all(isinstance(message, dict) for message in messages)
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "continue_final_message": continue_final_message,
                "kwargs": kwargs,
            }
        )
        if add_generation_prompt and continue_final_message:
            raise AssertionError("chat template flags are mutually exclusive")
        rendered_messages = "|".join(f"{message['role']}:{message['content']}" for message in messages)
        if add_generation_prompt:
            rendered_messages = f"{rendered_messages}|assistant:"
        return self.tokenizer.encode(rendered_messages, add_special_tokens=False) if tokenize else rendered_messages

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


class TrailingWhitespaceTeacherProcessingClass(TeacherProcessingClass):
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return super().decode(token_ids, skip_special_tokens=skip_special_tokens) + " \n"


@pytest.fixture
def qwen_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {chr(index): index for index in range(128)}
    vocab.update({"\n\n": 128, "<bos>": 129, "<eos>": 130})
    backend = Tokenizer(models.BPE(vocab, [("\n", "\n")]))
    backend.decoder = decoders.Fuse()
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 129), ("<eos>", 130)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", clean_up_tokenization_spaces=False
    )
    tokenizer.chat_template = (
        "{{ bos_token }}"
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message.role + '\\n' }}"
        "{% if message.role == 'assistant' and loop.last and '</think>' not in message.content %}"
        "{{ '<think>\\n\\n</think>\\n\\n' }}"
        "{% endif %}"
        "{{ message.content + '<|im_end|>\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\\n' }}"
        "{% if enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}"
        "{% endif %}"
    )
    return tokenizer


class TeacherClient:
    def __init__(self, outputs: list[list[int]]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, object]] = []

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, object],
        image_data: list[object] | None = None,
        video_data: list[object] | None = None,
        audio_data: list[object] | None = None,
        mm_processor_kwargs: dict[str, object] | None = None,
    ) -> TokenOutput:
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
                "audio_data": audio_data,
                "mm_processor_kwargs": mm_processor_kwargs,
            }
        )
        next_output = self.outputs.pop(0)
        return TokenOutput(token_ids=next_output)


class FlakyTeacherClient:
    def __init__(self) -> None:
        self.call_count = 0

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, object],
        image_data: list[object] | None = None,
        video_data: list[object] | None = None,
        audio_data: list[object] | None = None,
        mm_processor_kwargs: dict[str, object] | None = None,
    ) -> TokenOutput:
        self.call_count += 1
        if self.call_count == 1:
            raise ConnectionError("retry")
        return TokenOutput(token_ids=[41, 42])


class FailingConcurrentTeacherClient:
    def __init__(self) -> None:
        self.request_ids: list[str] = []
        self.ready_event = asyncio.Event()
        self.release_event = asyncio.Event()
        self.cancelled_count = 0

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, object],
        image_data: list[object] | None = None,
        video_data: list[object] | None = None,
        audio_data: list[object] | None = None,
        mm_processor_kwargs: dict[str, object] | None = None,
    ) -> TokenOutput:
        self.request_ids.append(request_id)
        if len(self.request_ids) == 2:
            self.ready_event.set()
        await self.ready_event.wait()
        if request_id == self.request_ids[0]:
            raise ValueError("fatal teacher failure")
        try:
            await self.release_event.wait()
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise
        return TokenOutput(token_ids=[65, 66])


class RecordingProvider:
    def __init__(self) -> None:
        self.requests: list[OmniOPDTeacherContinuationRequest] = []

    async def generate_batch(self, request: OmniOPDTeacherContinuationRequest) -> dict[str, object]:
        self.requests.append(request)
        return {
            "texts": [[" alpha\r\n", "beta  "], ["gamma", "delta"]],
            "generated_token_count": None,
            "generated_token_counts": [[3, 3], [3, 3]],
            "max_tokens_enforced": True,
            "usage": {"route": request.route_key, "ok": True},
        }


def make_model_config(model_path: str = "teacher", max_model_len: int | None = 64, max_connections: int = 4):
    return SimpleNamespace(
        model_path=model_path,
        inference=SimpleNamespace(
            name="vllm",
            max_model_len=max_model_len,
            server=SimpleNamespace(max_connections=max_connections),
        ),
    )


def make_chunk(chunk_id: int, start_token: int) -> OmniOPDChunk:
    return {
        "chunk_id": chunk_id,
        "start_token": start_token,
        "end_token": start_token + 1,
        "text": f"chunk {chunk_id}",
        "reason": "high_entropy",
    }


def make_runtime(processing_class: TeacherProcessingClass | None = None) -> OmniOPDTeacherRuntime:
    return OmniOPDTeacherRuntime(
        key="default",
        model_config=make_model_config(),
        client=TeacherClient([[65]]),
        processing_class=processing_class or TeacherProcessingClass(),
        apply_chat_template_kwargs={"enable_thinking": False},
    )


def make_request(
    prefix_context_count: int = 1,
    rollout_count: int = 2,
    max_tokens: int = 3,
    ignore_eos: bool = False,
    require_exact_length: bool = False,
) -> OmniOPDTeacherContinuationRequest:
    prefix_contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65, 66],
        chunks=[make_chunk(index, index) for index in range(prefix_context_count)],
        student_tokenizer=StudentTokenizer(),
        agent_name="single_turn_agent",
    )
    return OmniOPDTeacherContinuationRequest(
        route_key="default",
        teacher_route=None,
        prefix_contexts=tuple(prefix_contexts),
        rollout_count=rollout_count,
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=ignore_eos,
        require_exact_length=require_exact_length,
        request_timeout=1.0,
        max_attempts=1,
        retry_delay=0.0,
        multi_modal_data=None,
        mm_processor_kwargs=None,
    )


def test_multimodal_prefix_preserves_placeholders_without_future_tool_images() -> None:
    prompt = Message(role="user", content=[{"type": "image", "image": object()}])
    tool = {"role": "tool", "content": [{"type": "image", "image": object()}]}
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[prompt],
        response_ids=[65, 66, 67],
        chunks=[make_chunk(0, 0), make_chunk(1, 2)],
        student_tokenizer=StudentTokenizer(),
        agent_name="tool_agent",
        assistant_turn_spans=[{"start_token": 0, "end_token": 1}, {"start_token": 2, "end_token": 3}],
        message_snapshots=[[prompt], [prompt, {"role": "assistant", "content": "A"}, tool]],
        assistant_messages=[{"role": "assistant", "content": "A"}, {"role": "assistant", "content": "C"}],
        response_role_mask=["assistant_text", "tool_response", "assistant_text"],
        tool_result_messages=[[tool]],
    )
    media: dict[str, object] = {"images": ["initial", "from_tool"]}
    assert visible_teacher_media(media, contexts[0]) == {"images": ["initial"]}
    assert visible_teacher_media(media, contexts[1]) == media
    assert contexts[0].messages[0]["content"] == [{"type": "image"}]
    assert build_teacher_prefix_cache_key(make_runtime(), contexts[1], 3)
    with pytest.raises(ValueError, match="missing image"):
        visible_teacher_media({"images": ["initial"]}, contexts[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("spans", [True, False])
async def test_omitted_tool_media_preserves_later_user_indices(spans: bool) -> None:
    history = [
        Message(role="user", content=[{"type": "audio"}]),
        Message(role="tool", content=[{"type": "image"}, {"type": "audio"}, {"type": "video"}]),
        Message(role="user", content=[{"type": "image"}, {"type": "audio"}]),
    ]
    provider = Mock()
    provider.generate_batch = AsyncMock(
        return_value={"texts": [["ok"]], "generated_token_count": 1, "max_tokens_enforced": True}
    )
    manager = OmniOPDTeacherRolloutManager(None, provider, 5.0, 1, 0.0)
    await manager.generate_rollouts_for_prefixes(
        raw_prompt=history,
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name="tool_agent" if spans else "single_turn_agent",
        rollout_count=1,
        max_tokens=3,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=False,
        require_exact_length=False,
        assistant_turn_spans=[{"start_token": 0, "end_token": 1}] if spans else None,
        message_snapshots=[history] if spans else None,
        assistant_messages=[{"role": "assistant", "content": "A"}],
        tool_result_messages=[],
        response_role_mask=["assistant_text"],
        include_tool_results=False,
        multi_modal_data={
            "images": ["tool image", "user image"],
            "audio": ["first", "tool audio", "last"],
            "videos": ["tool video"],
        },
    )
    sent = provider.generate_batch.await_args.args[0]
    assert sent.multi_modal_data == {"images": ["user image"], "audio": ["first", "last"]}
    context = sent.prefix_contexts[0]
    assert [message.role for message in context.raw_prompt] == ["user", "user"]
    assert [message["role"] for message in context.messages] == ["user", "user"]
    assert context.tool_result_messages == ()
    with pytest.raises(ValueError, match="missing image"):
        visible_teacher_media({"audio": ["first", "tool", "last"], "images": ["tool only"]}, context)


def test_teacher_client_router_matches_distillation_routing_semantics() -> None:
    default_config = make_model_config()
    client = TeacherClient([[65]])
    router = TeacherClientRouter({"default": default_config}, {"default": client}, "teacher_key")

    route = router.select("ignored")

    assert route.key == "default"
    assert route.model_config is default_config
    assert route.client is client
    assert router.route_keys() == frozenset({"default"})

    multi_router = TeacherClientRouter(
        {"math": make_model_config("math"), "code": make_model_config("code")},
        {"math": TeacherClient([[65]]), "code": TeacherClient([[66]])},
        "teacher_key",
    )
    assert multi_router.select("code").key == "code"
    with pytest.raises(ValueError, match="Routing key is required for multi-teacher distillation"):
        multi_router.select(None)
    with pytest.raises(ValueError, match="No teacher configured for routing key 'unknown'"):
        multi_router.select("unknown")
    with pytest.raises(ValueError, match="teacher client keys .* do not match teacher routing keys"):
        TeacherClientRouter({"default": default_config}, {}, "teacher_key")


def test_prefix_contexts_render_single_turn_assistant_prefixes_and_fail_for_tool_agent() -> None:
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="system", content="system"), Message(role="user", content="question")],
        response_ids=[65, 66, 67],
        chunks=[make_chunk(0, 0), make_chunk(1, 2)],
        student_tokenizer=StudentTokenizer(),
        agent_name=None,
    )

    assert contexts[0].partial_assistant_text == ""
    assert [message["role"] for message in contexts[0].messages] == ["system", "user"]
    assert contexts[1].partial_assistant_text == "AB"
    assert contexts[1].messages[-1] == {"role": "assistant", "content": "AB"}
    assert contexts[1].response_prefix_ids == (65, 66)

    dict_prompt_contexts = build_teacher_prefix_contexts(
        raw_prompt=[{"role": "user", "content": "question"}],
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name="single_turn_agent",
    )
    assert isinstance(dict_prompt_contexts[0].raw_prompt[0], Message)

    single_turn_contexts_with_optional_spans = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name="single_turn_agent",
        assistant_turn_spans=[],
        message_snapshots=[],
        response_role_mask=[],
    )
    assert single_turn_contexts_with_optional_spans[0].messages == ({"role": "user", "content": "question"},)

    with pytest.raises(ValueError, match="requires message-span context for tool_agent rows"):
        build_teacher_prefix_contexts(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65],
            chunks=[make_chunk(0, 0)],
            student_tokenizer=StudentTokenizer(),
            agent_name="tool_agent",
        )
    custom_agent_contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name="custom_agent",
    )
    assert custom_agent_contexts[0].messages == ({"role": "user", "content": "question"},)
    custom_agent_span_contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65, 66],
        chunks=[make_chunk(0, 1)],
        student_tokenizer=StudentTokenizer(),
        agent_name="custom_agent",
        assistant_turn_spans=[{"start_token": 0, "end_token": 2, "role": "assistant_text"}],
        message_snapshots=[[{"role": "user", "content": "question"}]],
        assistant_messages=[{"role": "assistant", "content": "AB"}],
        tool_result_messages=[],
        response_role_mask=["assistant_text", "assistant_text"],
    )
    assert custom_agent_span_contexts[0].assistant_turn_index == 0


def test_prefix_contexts_replay_snapshot_tool_call_without_id() -> None:
    # verl's _build_assistant_message omits tool-call `id` when the parser has
    # none; the prefix builder must render such captured snapshots as chat-template
    # dicts without imposing the strict Message/OpenAIFunctionToolCall schema.
    snapshot_with_tool_call = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Use the calculator.",
            "tool_calls": [{"type": "function", "function": {"name": "calculator", "arguments": "48 + 24"}}],
        },
        {"role": "tool", "content": "72", "name": "calculator", "tool_call_id": None},
    ]
    schemas = [{"type": "function", "function": {"name": "calculator", "strict": False, "description": "Compute."}}]
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[67, 84, 65, 66],
        chunks=[make_chunk(0, 3)],
        student_tokenizer=StudentTokenizer(),
        agent_name="tool_agent",
        assistant_turn_spans=[{"start_token": 0, "end_token": 1}, {"start_token": 2, "end_token": 4}],
        message_snapshots=[snapshot_with_tool_call[:1], snapshot_with_tool_call],
        assistant_messages=[snapshot_with_tool_call[1], {"role": "assistant", "content": "AB"}],
        tool_result_messages=[[snapshot_with_tool_call[2]]],
        active_tool_schemas=schemas,
        tool_schema_policy="active",
        response_role_mask=["assistant_tool_call", "tool_response", "assistant_text", "assistant_text"],
    )

    rendered = contexts[0].messages
    assert rendered[1]["tool_calls"][0]["function"]["name"] == "calculator"
    assert "id" not in rendered[1]["tool_calls"][0]
    # None-valued fields (tool_call_id) are dropped rather than forced through a schema.
    assert "tool_call_id" not in rendered[2]
    processor = TeacherProcessingClass()
    prefix_ids = render_teacher_prefix_ids(make_runtime(processor), OmniOPDTeacherPrefixCache(1), contexts, 1)
    assert processor.calls[0]["messages"] == [
        *snapshot_with_tool_call[:2],
        {"role": "tool", "content": "72", "name": "calculator"},
    ]
    assert processor.calls[0]["kwargs"]["tools"] == schemas
    assert processor.decode(prefix_ids[0]) == "user:question|assistant:|tool:72|assistant:A"


def test_prefix_contexts_replay_message_span_tool_agent_context() -> None:
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65, 66, 67],
        chunks=[make_chunk(0, 1)],
        student_tokenizer=StudentTokenizer(),
        agent_name="tool_agent",
        assistant_turn_spans=[{"start_token": 0, "end_token": 2, "role": "assistant_text"}],
        message_snapshots=[[{"role": "user", "content": "question"}]],
        assistant_messages=[{"role": "assistant", "content": "AB"}],
        tool_result_messages=[],
        active_tool_schemas=[{"type": "function", "function": {"name": "search"}}],
        response_role_mask=["assistant_text", "assistant_text", "tool_response"],
        tool_schema_policy="active",
    )

    assert contexts[0].partial_assistant_text == "A"
    assert [message["role"] for message in contexts[0].messages] == ["user", "assistant"]
    assert contexts[0].messages[-1]["content"] == "A"
    assert contexts[0].tool_schemas == ({"type": "function", "function": {"name": "search"}},)
    assert contexts[0].chunk_role == "assistant_text"
    assert contexts[0].assistant_turn_index == 0
    with pytest.raises(ValueError, match="chunk start_token must be in \\[0, len\\(response_ids\\)\\]"):
        build_teacher_prefix_contexts(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65],
            chunks=[make_chunk(0, 2)],
            student_tokenizer=StudentTokenizer(),
            agent_name="single_turn_agent",
        )


def test_prefix_contexts_respect_tool_schema_policy_and_max_prefix_messages() -> None:
    common_kwargs = {
        "raw_prompt": [Message(role="user", content="question")],
        "response_ids": [65, 66],
        "chunks": [make_chunk(0, 1)],
        "student_tokenizer": StudentTokenizer(),
        "agent_name": "tool_agent",
        "assistant_turn_spans": [{"start_token": 0, "end_token": 2, "role": "assistant_text"}],
        "message_snapshots": [
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
                {"role": "tool", "content": "tool"},
                {"role": "user", "content": "latest"},
            ]
        ],
        "assistant_messages": [{"role": "assistant", "content": "AB"}],
        "tool_result_messages": [],
        "active_tool_schemas": [{"type": "function", "function": {"name": "active"}}],
        "all_tool_schemas": [{"type": "function", "function": {"name": "all"}}],
        "response_role_mask": ["assistant_text", "assistant_text"],
        "max_prefix_messages": 2,
    }

    no_tools = build_teacher_prefix_contexts(**common_kwargs, tool_schema_policy="none")
    active_tools = build_teacher_prefix_contexts(**common_kwargs, tool_schema_policy="active")
    all_tools = build_teacher_prefix_contexts(**common_kwargs, tool_schema_policy="all")

    assert no_tools[0].tool_schemas == ()
    assert active_tools[0].tool_schemas == ({"type": "function", "function": {"name": "active"}},)
    assert all_tools[0].tool_schemas == ({"type": "function", "function": {"name": "all"}},)
    assert [message["content"] for message in active_tools[0].messages] == ["system", "A"]
    assert [message["role"] for message in active_tools[0].messages] == ["system", "assistant"]
    for policy in ("active", "all"):
        missing = dict(common_kwargs)
        del missing[f"{policy}_tool_schemas"]
        with pytest.raises(ValueError, match=f"requires captured {policy}_tool_schemas"):
            build_teacher_prefix_contexts(**missing, tool_schema_policy=policy)
        missing[f"{policy}_tool_schemas"] = []
        explicit_empty = build_teacher_prefix_contexts(**missing, tool_schema_policy=policy)
        assert explicit_empty[0].tool_schemas == ()


@pytest.mark.parametrize("policy", ["active", "all"])
def test_single_turn_schema_selection_distinguishes_absent_empty_and_disabled(policy: str) -> None:
    def build_context(requested: str, schemas: list[dict[str, object]] | None) -> OmniOPDTeacherPrefixContext:
        other = [{"type": "function", "function": {"name": "other"}}]
        return build_teacher_prefix_contexts(
            raw_prompt=[
                Message(role="user", content="question"),
                Message(role="assistant", content="", reasoning_content="Run search."),
                Message(role="tool", content="result", name="search", tool_call_id="call-1"),
            ],
            response_ids=[65, 66],
            chunks=[make_chunk(0, 1)],
            student_tokenizer=StudentTokenizer(),
            agent_name="single_turn_agent",
            active_tool_schemas=schemas if policy == "active" else other,
            all_tool_schemas=schemas if policy == "all" else other,
            tool_schema_policy=requested,
        )[0]

    with pytest.raises(ValueError, match=f"requires captured {policy}_tool_schemas"):
        build_context(policy, None)
    schemas: list[dict[str, object]] = [{"type": "function", "function": {"name": "search"}}]
    contexts = [build_context("none", None), build_context(policy, []), build_context(policy, schemas)]
    processor = TeacherProcessingClass()
    render_teacher_prefix_ids(make_runtime(processor), OmniOPDTeacherPrefixCache(3), contexts, 1)
    assert [call["kwargs"]["tools"] for call in processor.calls] == [None, [], schemas]
    assert processor.calls[2]["messages"][1]["reasoning_content"] == "Run search."
    assert processor.calls[2]["messages"][2] == {
        "role": "tool",
        "content": "result",
        "name": "search",
        "tool_call_id": "call-1",
    }


def test_prefix_cache_returns_copies_and_evicts_old_entries() -> None:
    cache = OmniOPDTeacherPrefixCache(max_entries=2)
    cache.put("a", [1])
    cache.put("b", [2])
    cached = cache.get("a")
    assert cached == [1]
    cached.append(9)
    assert cache.get("a") == [1]

    cache.put("c", [3])

    assert cache.get("b") is None
    assert cache.get("a") == [1]
    assert cache.get("c") == [3]
    with pytest.raises(ValueError, match="teacher prefix ids must not be empty"):
        cache.put("empty", [])


def test_prefix_cache_key_rejects_non_json_values() -> None:
    runtime = make_runtime()
    context = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name=None,
    )[0]
    valid_key = build_teacher_prefix_cache_key(runtime, context, max_new_tokens=3)
    assert '"teacher_key":"default"' in valid_key

    bad_runtime = OmniOPDTeacherRuntime(
        key="default",
        model_config=make_model_config(),
        client=TeacherClient([[65]]),
        processing_class=TeacherProcessingClass(),
        apply_chat_template_kwargs={"bad": object()},
    )
    with pytest.raises(TypeError, match="teacher prefix cache key contains non-json value"):
        build_teacher_prefix_cache_key(bad_runtime, context, max_new_tokens=3)


def test_render_teacher_prefix_ids_templates_only_history_and_caches_prefixes() -> None:
    processing_class = TeacherProcessingClass()
    runtime = make_runtime(processing_class)
    cache = OmniOPDTeacherPrefixCache(max_entries=4)
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65, 66],
        chunks=[make_chunk(0, 0), make_chunk(1, 2)],
        student_tokenizer=StudentTokenizer(),
        agent_name="single_turn_agent",
    )

    first_render = render_teacher_prefix_ids(runtime, cache, contexts, max_new_tokens=3)
    second_render = render_teacher_prefix_ids(runtime, cache, contexts, max_new_tokens=3)

    assert first_render == second_render
    assert len(processing_class.calls) == 2
    assert [call["tokenize"] for call in processing_class.calls] == [True, False]
    for call in processing_class.calls:
        assert call["add_generation_prompt"] is True
        assert call["continue_final_message"] is False
        assert call["kwargs"]["enable_thinking"] is False
        assert call["messages"] == [{"role": "user", "content": "question"}]
    assert [processing_class.decode(ids) for ids in first_render] == [
        "user:question|assistant:",
        "user:question|assistant:AB",
    ]


@pytest.mark.parametrize(
    ("partial", "enable_thinking"),
    [
        ("", True),
        ("<think>\nWorking on", True),
        ("<think>\nDone\n</think>\n\nAnswer", True),
        ("\n  \tanswer  \r\n", True),
        (" \n\t", True),
        ("Plain text", True),
        ("Plain text", False),
        ('<tool_call>\n{"name": "search", "arguments": ', True),
    ],
)
def test_qwen_prefix_is_exact_generation_prompt_plus_partial(
    qwen_tokenizer: PreTrainedTokenizerFast, partial: str, enable_thinking: bool
) -> None:
    runtime = OmniOPDTeacherRuntime(
        key="default",
        model_config=make_model_config(max_model_len=512),
        client=TeacherClient([[65]]),
        processing_class=qwen_tokenizer,
        apply_chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    partial_ids = qwen_tokenizer.encode(partial, add_special_tokens=False)
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[*partial_ids, ord("!")],
        chunks=[make_chunk(0, len(partial_ids))],
        student_tokenizer=qwen_tokenizer,
        agent_name="single_turn_agent",
    )
    prefix_ids = render_teacher_prefix_ids(runtime, OmniOPDTeacherPrefixCache(1), contexts, max_new_tokens=2)[0]
    prompt = "<bos><|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n"
    if not enable_thinking:
        prompt += "<think>\n\n</think>\n\n"
    assert qwen_tokenizer.decode(prefix_ids, skip_special_tokens=False) == prompt + partial
    assert prefix_ids == qwen_tokenizer.encode(prompt + partial, add_special_tokens=False)


def test_render_teacher_prefix_ids_validates_max_model_len() -> None:
    runtime = OmniOPDTeacherRuntime(
        key="default",
        model_config=make_model_config(max_model_len=2),
        client=TeacherClient([[65]]),
        processing_class=TeacherProcessingClass(),
        apply_chat_template_kwargs={},
    )
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65],
        chunks=[make_chunk(0, 0)],
        student_tokenizer=StudentTokenizer(),
        agent_name=None,
    )

    with pytest.raises(ValueError, match="teacher prefix plus rollout length exceeds teacher max_model_len"):
        render_teacher_prefix_ids(runtime, OmniOPDTeacherPrefixCache(2), contexts, max_new_tokens=1)


def test_render_teacher_prefix_ids_allows_whitespace_normalized_partial_suffix() -> None:
    runtime = make_runtime(TrailingWhitespaceTeacherProcessingClass())
    contexts = build_teacher_prefix_contexts(
        raw_prompt=[Message(role="user", content="question")],
        response_ids=[65, 66],
        chunks=[make_chunk(1, 2)],
        student_tokenizer=StudentTokenizer(),
        agent_name="single_turn_agent",
    )
    render_teacher_prefix_ids(runtime, OmniOPDTeacherPrefixCache(2), contexts, max_new_tokens=2)


def test_make_teacher_rollout_sampling_params_uses_generation_not_prompt_logprobs() -> None:
    params = make_teacher_rollout_sampling_params(max_tokens=5, temperature=0.7, top_p=0.9, ignore_eos=True)
    exact_params = make_teacher_rollout_sampling_params(
        max_tokens=5,
        temperature=0.7,
        top_p=0.9,
        ignore_eos=False,
        require_exact_length=True,
    )

    assert params == {
        "max_tokens": 5,
        "temperature": 0.7,
        "top_p": 0.9,
        "ignore_eos": True,
        "min_tokens": 5,
    }
    assert exact_params == {
        "max_tokens": 5,
        "temperature": 0.7,
        "top_p": 0.9,
        "ignore_eos": False,
        "min_tokens": 5,
    }
    assert "prompt_logprobs" not in params


def test_call_teacher_generate_with_retry_uses_token_outputs_and_metrics() -> None:
    async def run_test() -> None:
        runtime = OmniOPDTeacherRuntime(
            key="default",
            model_config=make_model_config(),
            client=FlakyTeacherClient(),
            processing_class=TeacherProcessingClass(),
            apply_chat_template_kwargs={},
        )

        token_ids, metrics = await call_teacher_generate_with_retry(
            teacher_runtime=runtime,
            request_id="request-1",
            prompt_ids=[11, 12],
            sampling_params={"max_tokens": 2},
            timeout=1.0,
            max_attempts=2,
            retry_delay=0.0,
        )

        assert token_ids == [41, 42]
        assert metrics["request_count"] == 2
        assert metrics["retry_count"] == 1
        assert metrics["timeout_count"] == 0
        assert metrics["failure_count"] == 0
        assert len(metrics["latency_seconds"]) == 2

    asyncio.run(run_test())


def test_extract_teacher_multimodal_payload_accepts_one_schema_and_rejects_mixed_keys() -> None:
    canonical_payload = extract_teacher_multimodal_payload({"image": ["image"], "video": ["video"], "audio": ["audio"]})
    legacy_payload = extract_teacher_multimodal_payload({"images": ["image"], "videos": ["video"], "audios": ["audio"]})

    assert canonical_payload.image_data == ["image"]
    assert canonical_payload.video_data == ["video"]
    assert canonical_payload.audio_data == ["audio"]
    assert legacy_payload.image_data == ["image"]
    assert legacy_payload.video_data == ["video"]
    assert legacy_payload.audio_data == ["audio"]
    for bad_payload in ([], "", False):
        with pytest.raises(TypeError, match="teacher multi_modal_data must be a mapping"):
            extract_teacher_multimodal_payload(bad_payload)
    with pytest.raises(ValueError, match="multi_modal_data must not contain both 'image' and 'images'"):
        extract_teacher_multimodal_payload({"image": [], "images": ["image"]})
    with pytest.raises(TypeError, match="teacher multi_modal_data values must be lists"):
        extract_teacher_multimodal_payload({"image": "image"})


def test_loop_local_teacher_semaphores_are_created_only_inside_running_loop() -> None:
    with pytest.raises(RuntimeError, match="omniopd teacher semaphores require a running event loop"):
        get_teacher_semaphore_set({}, 2, {"default": 1})

    async def run_test() -> None:
        semaphore_sets = {}
        first_set = get_teacher_semaphore_set(semaphore_sets, 2, {"default": 1})
        second_set = get_teacher_semaphore_set(semaphore_sets, 2, {"default": 1})
        assert first_set is second_set
        assert first_set.loop is asyncio.get_running_loop()

    asyncio.run(run_test())


def test_generate_one_rollout_does_not_hold_global_semaphore_while_waiting_for_route_limit() -> None:
    async def run_test() -> None:
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=1,
            teacher_concurrency_by_key={"default": 1},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=8,
            apply_chat_template_kwargs={},
        )
        semaphore_set = get_teacher_semaphore_set({}, 1, {"default": 1})
        route_semaphore = semaphore_set.route_semaphores["default"]
        await route_semaphore.acquire()

        task = asyncio.create_task(
            provider.generate_one_rollout(
                semaphore_set,
                make_runtime(),
                "default",
                "request-prefix",
                0,
                0,
                [11, 12],
                {"max_tokens": 1},
                make_request(prefix_context_count=1, rollout_count=1, max_tokens=1),
            )
        )
        await asyncio.sleep(0)

        await asyncio.wait_for(semaphore_set.global_semaphore.acquire(), timeout=0.1)
        semaphore_set.global_semaphore.release()
        route_semaphore.release()
        chunk_index, rollout_index, generated_ids, metrics = await asyncio.wait_for(task, timeout=1.0)

        assert (chunk_index, rollout_index, generated_ids) == (0, 0, [65])
        assert metrics["request_count"] == 1

    asyncio.run(run_test())


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop", "completed", "aborted", "abort", "length", None])
async def test_builtin_provider_distinguishes_immediate_eos_from_failed_generation(
    monkeypatch: pytest.MonkeyPatch, reason: str | None
) -> None:
    client = TeacherClient([])
    calls: list[str] = []

    async def generate(request_id: str, **kwargs: object) -> TokenOutput:
        calls.append(request_id)
        return TokenOutput(token_ids=[], stop_reason=reason)

    monkeypatch.setattr(client, "generate", generate)
    route = TeacherClientRoute("default", make_model_config(), client)
    provider = DefaultVerlTeacherContinuationProvider(1, {}, frozenset({"default"}), 4, {})
    runtime = replace(make_runtime(), client=client)
    monkeypatch.setattr(provider.runtime_cache, "get_runtime", lambda route: runtime)
    request = replace(make_request(rollout_count=1), teacher_route=route)
    if reason not in {"stop", "completed"}:
        with pytest.raises(ValueError, match="did not complete|without a natural stop"):
            await provider.generate_batch(request)
        return
    batch = await provider.generate_batch(request)
    texts, metrics = validate_teacher_continuation_batch(request, batch)
    assert texts == [[""]]
    assert len(calls) == metrics["empty_continuation_count"] == 1
    assert metrics["generated_token_count"] == 0
    assert metrics["generated_token_count_is_measured"] is True
    assert metrics["rollout_window"][0] <= metrics["rollout_window"][1]
    with pytest.raises(ValueError, match="length must equal"):
        await provider.generate_batch(replace(request, require_exact_length=True))


def test_validate_teacher_continuation_batch_accepts_empty_text_under_natural_eos() -> None:
    request = make_request(prefix_context_count=1, rollout_count=2, max_tokens=3)

    texts, metrics = validate_teacher_continuation_batch(
        request,
        {
            "texts": [["  ", "beta"]],
            "generated_token_count": 1,
            "max_tokens_enforced": True,
        },
    )

    assert texts == [["", "beta"]]
    assert metrics["empty_continuation_count"] == 1


def test_validate_teacher_continuation_batch_rejects_empty_text_with_exact_lengths() -> None:
    request = make_request(prefix_context_count=1, rollout_count=1, max_tokens=3, require_exact_length=True)

    with pytest.raises(ValueError, match="returned empty text"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["   "]],
                "generated_token_count": 3,
                "generated_token_counts": [[3]],
                "max_tokens_enforced": True,
            },
        )


def test_validate_teacher_continuation_batch_normalizes_texts_and_exact_lengths() -> None:
    request = make_request(prefix_context_count=1, rollout_count=2, max_tokens=3, require_exact_length=True)

    texts, metrics = validate_teacher_continuation_batch(
        request,
        {
            "texts": [[" alpha\r\n", "beta  "]],
            "generated_token_count": 6,
            "generated_token_counts": [[3, 3]],
            "max_tokens_enforced": True,
            "usage": {"provider": "unit"},
        },
    )

    assert texts == [["alpha", "beta"]]
    assert metrics["empty_continuation_count"] == 0
    assert metrics["projected_generated_token_count"] == 6
    assert metrics["generated_token_count"] == 6
    assert metrics["generated_token_count_is_measured"] is True
    assert metrics["max_tokens_enforced"] is True
    assert metrics["provider_usage"] == {"provider": "unit"}

    for generated_token_count in (6.9, True):
        with pytest.raises(TypeError, match="teacher generated_token_count must be an int"):
            validate_teacher_continuation_batch(
                request,
                {
                    "texts": [["alpha", "beta"]],
                    "generated_token_count": generated_token_count,
                    "generated_token_counts": [[3, 3]],
                    "max_tokens_enforced": True,
                },
            )
    with pytest.raises(ValueError, match="teacher generated_token_count must equal generated_token_counts total"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha", "beta"]],
                "generated_token_count": 3,
                "generated_token_counts": [[3, 3]],
                "max_tokens_enforced": True,
            },
        )
    bool_count_request = make_request(prefix_context_count=1, rollout_count=1, max_tokens=1, require_exact_length=True)
    with pytest.raises(TypeError, match="teacher generated_token_counts values must be ints"):
        validate_teacher_continuation_batch(
            bool_count_request,
            {
                "texts": [["alpha"]],
                "generated_token_count": 1,
                "generated_token_counts": [[True]],
                "max_tokens_enforced": True,
            },
        )
    with pytest.raises(ValueError, match="teacher rollout length must equal chunk_token_count"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha", "beta"]],
                "generated_token_count": 5,
                "generated_token_counts": [[3, 2]],
                "max_tokens_enforced": True,
            },
        )
    with pytest.raises(ValueError, match="teacher generated_token_count must be non-negative"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha", "beta"]],
                "generated_token_count": -1,
                "generated_token_counts": [[3, 3]],
                "max_tokens_enforced": True,
            },
        )
    with pytest.raises(TypeError, match="max_tokens_enforced must be a bool"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha", "beta"]],
                "generated_token_count": 6,
                "generated_token_counts": [[3, 3]],
                "max_tokens_enforced": "true",
            },
        )


def test_validate_teacher_continuation_batch_enforces_ignore_eos_lengths() -> None:
    request = make_request(prefix_context_count=1, rollout_count=1, max_tokens=3, ignore_eos=True)

    with pytest.raises(ValueError, match="teacher rollout length must equal chunk_token_count"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha"]],
                "generated_token_count": 2,
                "generated_token_counts": [[2]],
                "max_tokens_enforced": True,
            },
        )

    with pytest.raises(ValueError, match="teacher rollout length must equal chunk_token_count"):
        validate_teacher_continuation_batch(
            request,
            {
                "texts": [["alpha"]],
                "generated_token_count": None,
                "max_tokens_enforced": False,
            },
        )


def test_load_teacher_continuation_provider_loads_external_provider_without_adapter(tmp_path: Path) -> None:
    provider_file = tmp_path / "provider_module.py"
    provider_file.write_text(
        "class CustomProvider:\n"
        "    def __init__(self, marker):\n"
        "        self.marker = marker\n"
        "    async def generate_batch(self, request):\n"
        "        return {'texts': [['ok']], 'generated_token_count': None, 'max_tokens_enforced': False}\n"
        "\n"
        "class SyncProvider:\n"
        "    def generate_batch(self, request):\n"
        "        return {'texts': [['sync']], 'generated_token_count': None, 'max_tokens_enforced': False}\n"
        "\n"
        "class AsyncGenerateBatchWrapper:\n"
        "    def __init__(self, marker):\n"
        "        self.marker = marker\n"
        "    async def __call__(self, request):\n"
        "        return {'texts': [[self.marker]], 'generated_token_count': None, 'max_tokens_enforced': False}\n"
        "\n"
        "class WrappedProvider:\n"
        "    def __init__(self, marker):\n"
        "        self.marker = marker\n"
        "        self.generate_batch = AsyncGenerateBatchWrapper(marker)\n"
        "\n"
        "not_provider = object()\n"
    )

    provider = load_teacher_continuation_provider(
        provider_path=str(provider_file),
        provider_name="CustomProvider",
        provider_kwargs={"marker": "unit"},
        teacher_concurrency=1,
        teacher_concurrency_by_key={},
        teacher_route_keys=None,
        prefix_cache_max_entries=2,
        apply_chat_template_kwargs={},
    )

    assert provider.marker == "unit"
    wrapped_provider = load_teacher_continuation_provider(
        provider_path=str(provider_file),
        provider_name="WrappedProvider",
        provider_kwargs={"marker": "wrapped"},
        teacher_concurrency=1,
        teacher_concurrency_by_key={},
        teacher_route_keys=None,
        prefix_cache_max_entries=2,
        apply_chat_template_kwargs={},
    )
    assert wrapped_provider.marker == "wrapped"
    with pytest.raises(TypeError, match="teacher continuation provider must implement generate_batch"):
        load_teacher_continuation_provider(
            provider_path=str(provider_file),
            provider_name="not_provider",
            provider_kwargs={},
            teacher_concurrency=1,
            teacher_concurrency_by_key={},
            teacher_route_keys=None,
            prefix_cache_max_entries=2,
            apply_chat_template_kwargs={},
        )

    with pytest.raises(TypeError, match="teacher continuation provider generate_batch must be async"):
        load_teacher_continuation_provider(
            provider_path=str(provider_file),
            provider_name="SyncProvider",
            provider_kwargs={},
            teacher_concurrency=1,
            teacher_concurrency_by_key={},
            teacher_route_keys=None,
            prefix_cache_max_entries=2,
            apply_chat_template_kwargs={},
        )

    with pytest.raises(
        ValueError,
        match="teacher_rollout.continuation_provider_name must be DefaultVerlTeacherContinuationProvider",
    ):
        load_teacher_continuation_provider(
            provider_path=None,
            provider_name="CustomProvider",
            provider_kwargs={},
            teacher_concurrency=1,
            teacher_concurrency_by_key={},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=2,
            apply_chat_template_kwargs={},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("student", "teacher"), [("vllm", "sglang"), ("sglang", "vllm")])
async def test_mixed_backend_teacher_processes_media_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, student: str, teacher: str
) -> None:
    model = make_model_config(max_model_len=128)
    model.inference.name = teacher
    server = Mock()
    send = AsyncMock(return_value=TokenOutput(token_ids=[65], stop_reason="completed"))
    server.generate.remote = send
    balancer = Mock()
    balancer.require_acquire_fields.remote = AsyncMock(return_value=[])
    balancer.require_release_fields.remote = AsyncMock(return_value=[])
    balancer.acquire_server.remote = AsyncMock(return_value=("server", server))
    manager = Mock(spec=MultiTeacherModelManager)
    manager.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(name=student)))
    manager.distillation_config = SimpleNamespace(teacher_models={"default": model})
    manager.teacher_model_managers = {"default": SimpleNamespace(load_balancer_handle=balancer)}
    client = MultiTeacherModelManager.get_client(manager)["default"]
    route = TeacherClientRoute("default", model, client)
    processor = Mock(
        image_token="<image>",
        image_token_id=42,
        image_processor=SimpleNamespace(model_input_names=["pixel_values"]),
        tokenizer=TeacherTokenizer(),
        decode=TeacherTokenizer().decode,
        return_value={
            "input_ids": [[1, 42, 42, 42, 2, 65]],
            "pixel_values": ["teacher image"],
            "pixel_values_videos": ["teacher video"],
            "video_grid_thw": [[1, 2, 2]],
        },
    )
    processor.apply_chat_template.return_value = "<image><video>assistant:"
    monkeypatch.setattr("verl.experimental.omniopd.teacher_prefix.hf_processor", lambda path: processor)
    provider = DefaultVerlTeacherContinuationProvider(1, {}, frozenset({"default"}), 4, {})
    media = {"images": ["raw image"], "videos": ["raw video"], "mm_processor_output": ["wrong student features"]}
    options = {"images_kwargs": {"max_pixels": 2048}}
    request = make_request(prefix_context_count=2, rollout_count=1)
    context = request.prefix_contexts[1]
    request = replace(
        request, prefix_contexts=(context,), teacher_route=route, multi_modal_data=media, mm_processor_kwargs=options
    )
    await provider.generate_batch(request)
    processor.assert_called_once_with(
        text=["<image><video>assistant:A"],
        images=media["images"],
        videos=media["videos"],
        return_tensors="pt",
        add_special_tokens=False,
        **options,
    )
    assert send.await_args is not None
    sent = send.await_args.kwargs
    assert sent["prompt_ids"] == [1, 42, 42, 42, 2, 65]
    assert sent["mm_processor_kwargs"] == options
    assert not provider.prefix_cache.entries
    if teacher == "sglang":
        assert sent["video_data"] == [
            {"format": "processor_output", "pixel_values_videos": ["teacher video"], "video_grid_thw": [[1, 2, 2]]}
        ]
        assert build_sglang_image_payload(processor, sent["image_data"], sent["prompt_ids"], options) == [
            {"format": "processor_output", "pixel_values": ["teacher image"]}
        ]
    else:
        assert sent["video_data"] == ["raw video"]
    processor.return_value["input_ids"] = [[1, 42, 42, 2, 65]]
    await provider.generate_batch(replace(request, multi_modal_data={**media, "images": ["smaller"]}))
    assert send.await_args.kwargs["prompt_ids"] == [1, 42, 42, 2, 65]


def test_default_verl_teacher_provider_generates_decoded_texts_with_admission_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_test() -> None:
        tokenizer = TeacherTokenizer()
        processor = Mock(
            tokenizer=tokenizer,
            decode=tokenizer.decode,
            side_effect=lambda text, **kwargs: {"input_ids": tokenizer.encode(text[0], add_special_tokens=False)},
        )
        processor.apply_chat_template = TeacherProcessingClass().apply_chat_template
        monkeypatch.setattr("verl.experimental.omniopd.teacher_prefix.hf_processor", lambda model_path: processor)
        client = TeacherClient([[65, 66], [67, 68], [69, 70], [71, 72]])
        route = TeacherClientRoute("default", make_model_config(max_connections=2), client)
        contexts = build_teacher_prefix_contexts(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65, 66],
            chunks=[make_chunk(0, 0), make_chunk(1, 1)],
            student_tokenizer=StudentTokenizer(),
            agent_name=None,
        )
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=2,
            teacher_concurrency_by_key={"default": 1},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=8,
            apply_chat_template_kwargs={},
        )

        batch = await provider.generate_batch(
            OmniOPDTeacherContinuationRequest(
                route_key="default",
                teacher_route=route,
                prefix_contexts=tuple(contexts),
                rollout_count=2,
                max_tokens=2,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=False,
                require_exact_length=True,
                request_timeout=1.0,
                max_attempts=1,
                retry_delay=0.0,
                multi_modal_data={"image": ["image"]},
                mm_processor_kwargs={"size": 14},
            )
        )

        assert batch["texts"] == [["AB", "CD"], ["EF", "GH"]]
        assert batch["generated_token_count"] == 8
        assert batch["generated_token_counts"] == [[2, 2], [2, 2]]
        assert batch["max_tokens_enforced"] is True
        assert [call["sampling_params"]["min_tokens"] for call in client.calls] == [2, 2, 2, 2]
        assert [call["image_data"] for call in client.calls] == [["image"], ["image"], ["image"], ["image"]]
        assert [call["mm_processor_kwargs"] for call in client.calls] == [{"size": 14}] * 4

    asyncio.run(run_test())


def test_default_verl_teacher_provider_uses_unique_request_ids_between_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_test() -> None:
        processing_class = TeacherProcessingClass()
        monkeypatch.setattr("verl.experimental.omniopd.teacher_prefix.hf_processor", lambda model_path: None)
        monkeypatch.setattr(
            "verl.experimental.omniopd.teacher_prefix.hf_tokenizer",
            lambda model_path: processing_class,
        )
        client = TeacherClient([[65, 66], [67, 68]])
        route = TeacherClientRoute("default", make_model_config(max_connections=2), client)
        contexts = build_teacher_prefix_contexts(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65],
            chunks=[make_chunk(0, 0)],
            student_tokenizer=StudentTokenizer(),
            agent_name=None,
        )
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=2,
            teacher_concurrency_by_key={},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=8,
            apply_chat_template_kwargs={},
        )
        request = OmniOPDTeacherContinuationRequest(
            route_key="default",
            teacher_route=route,
            prefix_contexts=tuple(contexts),
            rollout_count=1,
            max_tokens=2,
            temperature=1.0,
            top_p=1.0,
            ignore_eos=True,
            require_exact_length=True,
            request_timeout=1.0,
            max_attempts=1,
            retry_delay=0.0,
            multi_modal_data=None,
            mm_processor_kwargs=None,
        )

        await provider.generate_batch(request)
        await provider.generate_batch(request)

        request_ids = [call["request_id"] for call in client.calls]
        assert len(request_ids) == len(set(request_ids))

    asyncio.run(run_test())


def test_default_verl_teacher_provider_cancels_sibling_calls_after_fanout_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_test() -> None:
        processing_class = TeacherProcessingClass()
        monkeypatch.setattr("verl.experimental.omniopd.teacher_prefix.hf_processor", lambda model_path: None)
        monkeypatch.setattr(
            "verl.experimental.omniopd.teacher_prefix.hf_tokenizer",
            lambda model_path: processing_class,
        )
        client = FailingConcurrentTeacherClient()
        route = TeacherClientRoute("default", make_model_config(max_connections=2), client)
        contexts = build_teacher_prefix_contexts(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65, 66],
            chunks=[make_chunk(0, 0)],
            student_tokenizer=StudentTokenizer(),
            agent_name=None,
        )
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=2,
            teacher_concurrency_by_key={},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=8,
            apply_chat_template_kwargs={},
        )
        request = OmniOPDTeacherContinuationRequest(
            route_key="default",
            teacher_route=route,
            prefix_contexts=tuple(contexts),
            rollout_count=2,
            max_tokens=2,
            temperature=1.0,
            top_p=1.0,
            ignore_eos=True,
            require_exact_length=True,
            request_timeout=1.0,
            max_attempts=1,
            retry_delay=0.0,
            multi_modal_data=None,
            mm_processor_kwargs=None,
        )

        with pytest.raises(ValueError, match="fatal teacher failure"):
            await provider.generate_batch(request)
        await asyncio.sleep(0)
        assert client.cancelled_count == 1

    asyncio.run(run_test())


def test_default_verl_teacher_provider_rejects_concurrency_above_server_limit() -> None:
    async def run_test() -> None:
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=3,
            teacher_concurrency_by_key={},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=8,
            apply_chat_template_kwargs={},
        )
        request = make_request(prefix_context_count=1, rollout_count=1, max_tokens=2)
        request = OmniOPDTeacherContinuationRequest(
            route_key="default",
            teacher_route=TeacherClientRoute(
                "default",
                make_model_config(max_connections=2),
                TeacherClient([[65, 66]]),
            ),
            prefix_contexts=request.prefix_contexts,
            rollout_count=request.rollout_count,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            ignore_eos=request.ignore_eos,
            require_exact_length=request.require_exact_length,
            request_timeout=request.request_timeout,
            max_attempts=request.max_attempts,
            retry_delay=request.retry_delay,
            multi_modal_data=request.multi_modal_data,
            mm_processor_kwargs=request.mm_processor_kwargs,
        )

        with pytest.raises(
            ValueError,
            match="teacher_rollout concurrency exceeds teacher inference server max_connections",
        ):
            await provider.generate_batch(request)

    asyncio.run(run_test())


def test_rollout_manager_builds_requests_and_validates_external_provider_results() -> None:
    async def run_test() -> None:
        provider = RecordingProvider()
        manager = OmniOPDTeacherRolloutManager(
            router=None,
            continuation_provider=provider,
            request_timeout=1.0,
            max_attempts=1,
            retry_delay=0.0,
        )

        texts, metrics = await manager.generate_rollouts_for_prefixes(
            raw_prompt=[Message(role="user", content="question")],
            response_ids=[65, 66],
            chunks=[make_chunk(0, 0), make_chunk(1, 1)],
            student_tokenizer=StudentTokenizer(),
            agent_name="single_turn_agent",
            rollout_count=2,
            max_tokens=3,
            temperature=0.8,
            top_p=0.9,
            ignore_eos=False,
            require_exact_length=True,
            routing_key="external",
        )

        assert texts == [["alpha", "beta"], ["gamma", "delta"]]
        assert provider.requests[0].route_key == "external"
        assert provider.requests[0].teacher_route is None
        assert provider.requests[0].prefix_contexts[1].partial_assistant_text == "A"
        assert metrics["projected_generated_token_count"] == 12
        assert metrics["generated_token_count_is_measured"] is False
        assert metrics["provider_usage"] == {"route": "external", "ok": True}

    asyncio.run(run_test())


def test_real_small_teacher_continuation_server_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    ray = pytest.importorskip("ray")

    from verl.experimental.teacher_loop import teacher_model as teacher_model_module
    from verl.workers.config import (
        DistillationConfig,
        DistillationLossConfig,
        DistillationTeacherModelConfig,
        OmniOPDChunkingConfig,
        OmniOPDConfig,
        OmniOPDTeacherRolloutConfig,
        OmniOPDVerifierConfig,
        RolloutConfig,
    )
    from verl.workers.rollout.router import get_router_handle

    @ray.remote
    class FakeTeacherServer:
        def __init__(self, token_ids: list[int], delay_seconds: float = 0.0) -> None:
            self.token_ids = token_ids
            self.delay_seconds = delay_seconds

        async def generate(self, **kwargs: object) -> TokenOutput:
            if self.delay_seconds > 0.0:
                await asyncio.sleep(self.delay_seconds)
            return TokenOutput(token_ids=list(self.token_ids))

    class FakeTeacherModelManager:
        def __init__(self, distillation_config, teacher_model_config, resource_pool) -> None:
            outputs = {"math": [77, 49], "code": [67, 50], "slow": [83, 76]}
            delay_seconds = 0.2 if teacher_model_config.key == "slow" else 0.0
            server_handle = FakeTeacherServer.remote(outputs[teacher_model_config.key], delay_seconds)
            server_address = f"fake://{teacher_model_config.key}"
            self.server_handles = [server_handle]
            self.server_addresses = [server_address]
            self.load_balancer_handle = get_router_handle(servers={server_address: server_handle})

    rollout = RolloutConfig(
        name="vllm",
        prompt_length=8,
        response_length=4,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        max_model_len=256,
    )
    distillation_config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=3,
        nnodes=1,
        teacher_key="teacher_route",
        teacher_models={
            "teacher_model": DistillationTeacherModelConfig(
                model_path="placeholder",
                inference=rollout,
                num_replicas=1,
            ),
            "teacher_model_math": DistillationTeacherModelConfig(
                key="math", model_path="math-model", inference=rollout, num_replicas=1
            ),
            "teacher_model_code": DistillationTeacherModelConfig(
                key="code", model_path="code-model", inference=rollout, num_replicas=1
            ),
            "teacher_model_slow": DistillationTeacherModelConfig(
                key="slow", model_path="slow-model", inference=rollout, num_replicas=1
            ),
        },
        distillation_loss=DistillationLossConfig(loss_mode="omniopd_chunk", use_policy_gradient=False),
        omniopd=OmniOPDConfig(
            chunking=OmniOPDChunkingConfig(max_chunks=4, token_count=2),
            teacher_rollout=OmniOPDTeacherRolloutConfig(rollouts_per_chunk=1),
            verifier=OmniOPDVerifierConfig(path="tests.fake_verifier"),
        ),
    )
    processing_class = TeacherProcessingClass()
    monkeypatch.setattr("verl.experimental.omniopd.teacher_prefix.hf_processor", lambda model_path: None)
    monkeypatch.setattr(
        "verl.experimental.omniopd.teacher_prefix.hf_tokenizer",
        lambda model_path: processing_class,
    )
    monkeypatch.setattr(
        teacher_model_module,
        "split_resource_pool",
        lambda resource_pool, split_size: [SimpleNamespace(world_size=size) for size in split_size],
    )
    monkeypatch.setattr(
        teacher_model_module,
        "omega_conf_to_dataclass",
        lambda *args, **kwargs: distillation_config,
    )
    monkeypatch.setattr(teacher_model_module, "TeacherModelManager", FakeTeacherModelManager)

    ray.init(num_cpus=2, ignore_reinit_error=True)
    try:
        manager = MultiTeacherModelManager(
            config=SimpleNamespace(distillation={}, actor_rollout_ref=SimpleNamespace(rollout=rollout)),
            resource_pool=SimpleNamespace(world_size=3),
        )
        router = TeacherClientRouter(
            teacher_model_configs=manager.distillation_config.teacher_models,
            teacher_client=manager.get_client(),
            teacher_key=manager.distillation_config.teacher_key,
        )
        provider = load_teacher_continuation_provider(
            provider_path=None,
            provider_name="DefaultVerlTeacherContinuationProvider",
            provider_kwargs={},
            teacher_concurrency=2,
            teacher_concurrency_by_key={"math": 1, "code": 1, "slow": 1},
            teacher_route_keys=router.route_keys(),
            prefix_cache_max_entries=16,
            apply_chat_template_kwargs={},
        )

        async def run_test() -> None:
            rollout_manager = OmniOPDTeacherRolloutManager(
                router=router,
                continuation_provider=provider,
                request_timeout=60.0,
                max_attempts=1,
                retry_delay=0.0,
            )
            math_texts, math_metrics = await rollout_manager.generate_rollouts_for_prefixes(
                raw_prompt=[Message(role="user", content="math prompt")],
                response_ids=[65],
                chunks=[make_chunk(0, 0)],
                student_tokenizer=StudentTokenizer(),
                agent_name="single_turn_agent",
                rollout_count=1,
                max_tokens=2,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=False,
                require_exact_length=True,
                routing_key="math",
            )
            code_texts, _ = await rollout_manager.generate_rollouts_for_prefixes(
                raw_prompt=[Message(role="user", content="code prompt")],
                response_ids=[65, 66],
                chunks=[make_chunk(0, 1)],
                student_tokenizer=StudentTokenizer(),
                agent_name="single_turn_agent",
                rollout_count=1,
                max_tokens=2,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=False,
                require_exact_length=True,
                routing_key="code",
            )
            assert math_texts == [["M1"]]
            assert code_texts == [["C2"]]
            assert all(length + 2 <= 256 for length in math_metrics["prefix_token_lengths"])

            timeout_manager = OmniOPDTeacherRolloutManager(
                router=router,
                continuation_provider=provider,
                request_timeout=0.01,
                max_attempts=1,
                retry_delay=0.0,
            )
            with pytest.raises(TimeoutError):
                await timeout_manager.generate_rollouts_for_prefixes(
                    raw_prompt=[Message(role="user", content="slow prompt")],
                    response_ids=[65],
                    chunks=[make_chunk(0, 0)],
                    student_tokenizer=StudentTokenizer(),
                    agent_name="single_turn_agent",
                    rollout_count=1,
                    max_tokens=2,
                    temperature=1.0,
                    top_p=1.0,
                    ignore_eos=False,
                    require_exact_length=True,
                    routing_key="slow",
                )

        asyncio.run(run_test())
    finally:
        ray.shutdown()
