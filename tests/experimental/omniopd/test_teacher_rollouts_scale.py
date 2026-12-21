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
from unittest.mock import Mock

import pytest

from verl.experimental.omniopd.chunking import OmniOPDChunk
from verl.experimental.omniopd.teacher_prefix import Message, OmniOPDTeacherRuntime, build_teacher_prefix_contexts
from verl.experimental.omniopd.teacher_provider import (
    DefaultVerlTeacherContinuationProvider,
    OmniOPDTeacherContinuationRequest,
    TeacherClientRoute,
)
from verl.workers.rollout.replica import TokenOutput

MAX_CHUNKS = 10
ROLLOUTS_PER_CHUNK = 10
CHUNK_TOKEN_COUNT = 50
PROMPT_TEXT_LENGTH = 2048
RESPONSE_LENGTH = 512
ROUTE_CONCURRENCY = 8


class ScaleStudentTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class ScaleTeacherProcessingClass:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.encoded_lengths: list[int] = []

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
                "message_count": len(messages),
                "add_generation_prompt": add_generation_prompt,
                "continue_final_message": continue_final_message,
                "kwargs": dict(kwargs),
                "messages_are_dicts": all(isinstance(message, dict) for message in messages),
            }
        )
        rendered = "|".join(f"{message['role']}:{message['content']}" for message in messages)
        if add_generation_prompt:
            rendered = f"{rendered}|assistant:"
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        self.encoded_lengths.append(len(text))
        return [ord(character) for character in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class ScaleTeacherClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.active_count = 0
        self.max_active_count = 0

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
        self.active_count += 1
        self.max_active_count = max(self.max_active_count, self.active_count)
        try:
            await asyncio.sleep(0.001)
            call_index = len(self.calls)
            token_id = ord("a") + (call_index % 26)
            token_ids = [token_id] * CHUNK_TOKEN_COUNT
            self.calls.append(
                {
                    "request_id": request_id,
                    "prompt_length": len(prompt_ids),
                    "sampling_params": dict(sampling_params),
                    "image_data": image_data,
                    "video_data": video_data,
                    "audio_data": audio_data,
                    "mm_processor_kwargs": mm_processor_kwargs,
                    "generated_length": len(token_ids),
                }
            )
            return TokenOutput(token_ids=token_ids)
        finally:
            self.active_count -= 1


def make_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_path="scale-teacher",
        inference=SimpleNamespace(
            name="vllm",
            max_model_len=4096,
            server=SimpleNamespace(max_connections=ROUTE_CONCURRENCY),
        ),
    )


def make_chunks() -> list[OmniOPDChunk]:
    return [
        {
            "chunk_id": chunk_id,
            "start_token": chunk_id * CHUNK_TOKEN_COUNT,
            "end_token": (chunk_id + 1) * CHUNK_TOKEN_COUNT,
            "text": f"chunk-{chunk_id}",
            "reason": "high_entropy",
        }
        for chunk_id in range(MAX_CHUNKS)
    ]


@pytest.mark.parametrize("with_media", [False, True])
def test_default_teacher_provider_handles_paper_scale_continuations_and_long_prefixes(with_media: bool) -> None:
    async def run_test() -> None:
        raw_prompt = [
            Message(role="system", content="S" * 128),
            Message(role="user", content="P" * PROMPT_TEXT_LENGTH),
        ]
        response_ids = [ord("a") + (index % 26) for index in range(RESPONSE_LENGTH)]
        chunks = make_chunks()
        processing_class = ScaleTeacherProcessingClass()

        def process(text: list[str], **kwargs: object) -> dict[str, list[int]]:
            assert kwargs["images"] == ["image"] and kwargs["videos"] == ["video"]
            assert kwargs["audio"] == ["audio"] and kwargs["size"] == 224
            assert kwargs["sampling_rate"] == 16000
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": processing_class.encode(text[0], add_special_tokens=False)}

        processor = Mock(
            tokenizer=processing_class,
            feature_extractor=SimpleNamespace(sampling_rate=16000),
            apply_chat_template=processing_class.apply_chat_template,
            decode=processing_class.decode,
            side_effect=process,
        )
        teacher_client = ScaleTeacherClient()
        route = TeacherClientRoute("default", make_model_config(), teacher_client)
        prefix_contexts = build_teacher_prefix_contexts(
            raw_prompt=raw_prompt,
            response_ids=response_ids,
            chunks=chunks,
            student_tokenizer=ScaleStudentTokenizer(),
            agent_name="single_turn_agent",
        )
        provider = DefaultVerlTeacherContinuationProvider(
            teacher_concurrency=32,
            teacher_concurrency_by_key={"default": ROUTE_CONCURRENCY},
            teacher_route_keys=frozenset({"default"}),
            prefix_cache_max_entries=MAX_CHUNKS,
            apply_chat_template_kwargs={"enable_thinking": False},
        )
        provider.runtime_cache.runtimes["default"] = OmniOPDTeacherRuntime(
            key="default",
            model_config=route.model_config,
            client=teacher_client,
            processing_class=processor if with_media else processing_class,
            apply_chat_template_kwargs={"enable_thinking": False},
        )
        request = OmniOPDTeacherContinuationRequest(
            route_key="default",
            teacher_route=route,
            prefix_contexts=tuple(prefix_contexts),
            rollout_count=ROLLOUTS_PER_CHUNK,
            max_tokens=CHUNK_TOKEN_COUNT,
            temperature=1.0,
            top_p=1.0,
            ignore_eos=False,
            require_exact_length=True,
            request_timeout=5.0,
            max_attempts=1,
            retry_delay=0.0,
            multi_modal_data={"image": ["image"], "video": ["video"], "audio": ["audio"]} if with_media else None,
            mm_processor_kwargs={"size": 224} if with_media else None,
        )

        first_batch = await provider.generate_batch(request)
        chat_template_calls_after_first_batch = len(processing_class.calls)
        second_batch = await provider.generate_batch(request)

        for batch in (first_batch, second_batch):
            assert len(batch["texts"]) == MAX_CHUNKS
            assert all(len(teacher_texts) == ROLLOUTS_PER_CHUNK for teacher_texts in batch["texts"])
            assert batch["generated_token_count"] == MAX_CHUNKS * ROLLOUTS_PER_CHUNK * CHUNK_TOKEN_COUNT
            assert batch["generated_token_counts"] == [
                [CHUNK_TOKEN_COUNT for rollout_index in range(ROLLOUTS_PER_CHUNK)] for chunk_id in range(MAX_CHUNKS)
            ]
            metrics = batch["metrics"]
            assert metrics["request_count"] == MAX_CHUNKS * ROLLOUTS_PER_CHUNK
            assert metrics["generated_token_count"] == MAX_CHUNKS * ROLLOUTS_PER_CHUNK * CHUNK_TOKEN_COUNT
            assert metrics["projected_generated_token_count"] == MAX_CHUNKS * ROLLOUTS_PER_CHUNK * CHUNK_TOKEN_COUNT
            assert metrics["generated_token_count_is_measured"] is True
            assert metrics["max_tokens_enforced"] is True
            assert metrics["failure_count"] == 0
            assert metrics["retry_count"] == 0
            assert metrics["timeout_count"] == 0
            assert len(metrics["prefix_token_lengths"]) == MAX_CHUNKS * ROLLOUTS_PER_CHUNK
            assert min(metrics["prefix_token_lengths"]) > PROMPT_TEXT_LENGTH
            assert max(metrics["prefix_token_lengths"]) < route.model_config.inference.max_model_len

        assert chat_template_calls_after_first_batch == MAX_CHUNKS
        renders = 2 if with_media else 1
        assert len(processing_class.calls) == renders * MAX_CHUNKS
        assert processor.call_count == (2 * MAX_CHUNKS if with_media else 0)
        assert all(call["messages_are_dicts"] for call in processing_class.calls)
        assert all(call["message_count"] == len(raw_prompt) for call in processing_class.calls)
        prompt_length = len("system:|user:|assistant:") + 128 + PROMPT_TEXT_LENGTH
        assert processing_class.encoded_lengths == [prompt_length + chunk["start_token"] for chunk in chunks] * renders
        assert len(teacher_client.calls) == 2 * MAX_CHUNKS * ROLLOUTS_PER_CHUNK
        assert len({call["request_id"] for call in teacher_client.calls}) == len(teacher_client.calls)
        assert teacher_client.max_active_count <= ROUTE_CONCURRENCY
        assert teacher_client.max_active_count == ROUTE_CONCURRENCY
        assert all(call["generated_length"] == CHUNK_TOKEN_COUNT for call in teacher_client.calls)
        assert all(call["sampling_params"]["max_tokens"] == CHUNK_TOKEN_COUNT for call in teacher_client.calls)
        assert all(call["sampling_params"]["min_tokens"] == CHUNK_TOKEN_COUNT for call in teacher_client.calls)
        assert all(call["sampling_params"]["ignore_eos"] is False for call in teacher_client.calls)
        for kind in ("image", "video", "audio"):
            assert all(call[f"{kind}_data"] == ([kind] if with_media else None) for call in teacher_client.calls)
        assert prefix_contexts[0].partial_assistant_text == ""
        assert prefix_contexts[-1].partial_assistant_text == ScaleStudentTokenizer().decode(
            response_ids[: chunks[-1]["start_token"]], skip_special_tokens=True
        )

    asyncio.run(run_test())
