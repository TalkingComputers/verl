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
import torch
from tensordict import TensorDict

from verl.experimental.omniopd.reference_kl import OMNIOPD_REFERENCE_KL_KEY
from verl.trainer.distillation import losses as distillation_losses
from verl.trainer.distillation.losses import compute_omniopd_chunk_loss, distillation_ppo_loss
from verl.utils.tensor.tensordict_utils import assign_non_tensor
from verl.workers.config import (
    ActorConfig,
    DistillationConfig,
    DistillationLossConfig,
    OmniOPDConfig,
    OmniOPDTeacherRolloutConfig,
    OmniOPDVerifierConfig,
)


def make_actor_config() -> ActorConfig:
    return ActorConfig(strategy="fsdp", rollout_n=1, loss_agg_mode="seq-mean-token-sum")


def make_distillation_config(
    use_task_rewards: bool = False,
    distillation_loss_coef: float = 1.0,
    loss_max_clamp: float | None = None,
) -> DistillationConfig:
    return DistillationConfig(
        enabled=True,
        n_gpus_per_node=0,
        nnodes=0,
        teacher_models={},
        distillation_loss=DistillationLossConfig(
            loss_mode="omniopd_chunk",
            use_policy_gradient=False,
            use_task_rewards=use_task_rewards,
            distillation_loss_coef=distillation_loss_coef,
            reference_kl_coef=0.1,
            loss_max_clamp=loss_max_clamp,
        ),
        omniopd=OmniOPDConfig(
            teacher_rollout=OmniOPDTeacherRolloutConfig(continuation_provider_path="tests.fake_provider"),
            verifier=OmniOPDVerifierConfig(path="tests.fake_verifier"),
        ),
    )


def make_omniopd_batch() -> TensorDict:
    data = TensorDict(
        {
            "prompts": torch.tensor([[1, 2], [3, 4]]),
            "responses": torch.tensor([[5, 6, 7], [8, 9, 0]]),
            "attention_mask": torch.ones(2, 5, dtype=torch.long),
            "response_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
            "omniopd_chunk_ids": torch.tensor([[0, 1, -1], [-1, 0, -1]], dtype=torch.long),
            "omniopd_chunk_targets": torch.tensor([[0.5, 0.25], [0.75, 0.0]], dtype=torch.float32),
            "omniopd_audited_mask": torch.tensor([[True, True, False], [False, True, False]]),
        },
        batch_size=[2],
    )
    assign_non_tensor(data, dp_size=1, global_batch_size=2)
    return data


def make_model_output() -> dict[str, torch.Tensor]:
    return {
        "log_probs": torch.tensor([0.0, -0.2, -0.4, -0.6, 0.0, 0.0, -0.1, -0.3, -0.5, 0.0]),
        OMNIOPD_REFERENCE_KL_KEY: torch.tensor([0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0]),
    }


@pytest.mark.parametrize("precomputed", [False, True])
def test_omniopd_logits_require_colocated_reference(precomputed: bool) -> None:
    values = torch.zeros(1, 10, 2)
    with pytest.raises(ValueError, match="requires colocated reference KL loss wrapper"):
        distillation_ppo_loss(
            config=make_actor_config(),
            distillation_config=make_distillation_config(),
            data=make_omniopd_batch(),
            student_logits=None if precomputed else values,
            student_topk_log_probs=values if precomputed else None,
        )


def test_omniopd_chunk_loss_combines_audited_targets_and_reference_kl_anchor() -> None:
    losses, metrics = compute_omniopd_chunk_loss(
        config=make_actor_config(),
        distillation_config=make_distillation_config(),
        model_output=make_model_output(),
        data=make_omniopd_batch(),
    )

    expected = torch.tensor([[0.1, 0.1, 0.3], [0.4, 0.225, 0.0]])
    torch.testing.assert_close(losses, expected)
    assert metrics["omniopd/audited_token_ratio"] == pytest.approx(3 / 5)
    assert metrics["omniopd/reference_kl_mean"] == pytest.approx(3.5)


@pytest.mark.parametrize("dp_size", [1, 2])
def test_omniopd_split_batch_matches_global_gradients(dp_size: int) -> None:
    data = make_omniopd_batch()
    outputs = {key: value.requires_grad_() for key, value in make_model_output().items()}
    config = make_distillation_config()
    actor = make_actor_config()
    full_loss, full_metrics = distillation_ppo_loss(actor, config, outputs, data)
    expected = torch.autograd.grad(full_loss, tuple(outputs.values()))
    assign_non_tensor(data, dp_size=dp_size)
    pieces = []
    for row in range(2):
        model_output = {key: value[row * 5 : (row + 1) * 5] for key, value in outputs.items()}
        piece, metrics = distillation_ppo_loss(actor, config, model_output, data[row : row + 1])
        assert metrics.keys() == full_metrics.keys()
        pieces.append(piece)
    total = torch.stack(pieces).sum() / dp_size
    torch.testing.assert_close(total, full_loss)
    torch.testing.assert_close(torch.autograd.grad(total, tuple(outputs.values())), expected)


def test_omniopd_padding_microbatch_has_zero_loss() -> None:
    data = make_omniopd_batch()
    data["response_mask"].zero_()
    loss, metrics = distillation_ppo_loss(make_actor_config(), make_distillation_config(), make_model_output(), data)
    assert loss.item() == 0.0
    assert metrics["omniopd/audited_token_ratio"] == 0.0


def test_omniopd_chunk_loss_aligns_wider_build_width_tensors_to_microbatch_width() -> None:
    data = make_omniopd_batch()
    data["omniopd_chunk_ids"] = torch.tensor([[0, 1, -1, -1, -1], [-1, 0, -1, -1, -1]], dtype=torch.long)
    data["omniopd_audited_mask"] = torch.tensor([[True, True, False, False, False], [False, True, False, False, False]])

    losses, metrics = compute_omniopd_chunk_loss(
        config=make_actor_config(),
        distillation_config=make_distillation_config(),
        model_output=make_model_output(),
        data=data,
    )

    expected = torch.tensor([[0.1, 0.1, 0.3], [0.4, 0.225, 0.0]])
    torch.testing.assert_close(losses, expected)
    assert metrics["omniopd/audited_token_ratio"] == pytest.approx(3 / 5)


def test_omniopd_chunk_loss_rejects_dropped_audited_data_beyond_response_width() -> None:
    data = make_omniopd_batch()
    data["omniopd_chunk_ids"] = torch.tensor([[0, 1, -1, 0, -1], [-1, 0, -1, -1, -1]], dtype=torch.long)
    data["omniopd_audited_mask"] = torch.tensor([[True, True, False, True, False], [False, True, False, False, False]])

    with pytest.raises(ValueError, match="beyond the model response width"):
        compute_omniopd_chunk_loss(
            config=make_actor_config(),
            distillation_config=make_distillation_config(),
            model_output=make_model_output(),
            data=data,
        )


def test_omniopd_no_task_reward_distillation_loss_skips_ppo(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_ppo(*args: object, **kwargs: object) -> None:
        raise AssertionError("ppo_loss should not run without task rewards")

    monkeypatch.setattr(distillation_losses, "ppo_loss", fail_ppo)
    loss, metrics = distillation_ppo_loss(
        config=make_actor_config(),
        distillation_config=make_distillation_config(use_task_rewards=False),
        model_output=make_model_output(),
        data=make_omniopd_batch(),
    )

    assert loss.detach().item() == pytest.approx(0.5625)
    assert "distillation/loss" in metrics


def test_omniopd_distillation_loss_ignores_generic_loss_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_ppo(*args: object, **kwargs: object) -> None:
        raise AssertionError("ppo_loss should not run without task rewards")

    monkeypatch.setattr(distillation_losses, "ppo_loss", fail_ppo)
    loss, metrics = distillation_ppo_loss(
        config=make_actor_config(),
        distillation_config=make_distillation_config(use_task_rewards=False, loss_max_clamp=0.01),
        model_output=make_model_output(),
        data=make_omniopd_batch(),
    )

    assert loss.detach().item() == pytest.approx(0.5625)
    assert "distillation/loss" in metrics


def test_omniopd_task_reward_distillation_loss_adds_existing_ppo_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ppo(
        config: ActorConfig,
        model_output: dict[str, torch.Tensor],
        data: TensorDict,
        dp_group: torch.distributed.ProcessGroup | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return torch.tensor(2.0), {"actor/ppo_loss": 2.0}

    monkeypatch.setattr(distillation_losses, "ppo_loss", fake_ppo)
    loss, metrics = distillation_ppo_loss(
        config=make_actor_config(),
        distillation_config=make_distillation_config(use_task_rewards=True, distillation_loss_coef=0.25),
        model_output=make_model_output(),
        data=make_omniopd_batch(),
    )

    assert loss.detach().item() == pytest.approx(2.0 + 0.5625 * 0.25)
    assert metrics["actor/ppo_loss"] == 2.0
    assert "distillation/loss" in metrics
