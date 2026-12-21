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

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.trainer.distillation import get_distillation_loss_settings
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class ConcretePPOTrainer(PPOTrainer):
    def on_step_end(self):
        return

    def on_sample_end(self):
        return


def test_omniopd_forces_actor_rollout_ref_without_lora_or_reward_kl(monkeypatch):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"lora": {"rank": 0}, "lora_rank": 0, "lora_adapter_path": None},
                "actor": {"use_kl_loss": False},
            },
            "algorithm": {"use_kl_in_reward": False, "adv_estimator": "gae"},
            "critic": {"enable": False},
            "reward": {"reward_model": {"enable_resource_pool": False}},
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "distillation": {
                "enabled": True,
                "distillation_loss": {"loss_mode": "omniopd_chunk"},
                "omniopd": {"teacher_rollout": {"continuation_provider_path": "tests.fake_provider"}},
            },
        }
    )
    monkeypatch.setattr(trainer_base.ray, "remote", lambda cls: cls)
    monkeypatch.setattr(trainer_base, "ResourcePoolManager", lambda **kwargs: kwargs)

    trainer = ConcretePPOTrainer.__new__(ConcretePPOTrainer)
    trainer.config = config
    trainer._init_resource_pool_mgr()

    assert Role.ActorRolloutRef in trainer.role_worker_mapping
    assert Role.ActorRollout not in trainer.role_worker_mapping
    assert Role.TeacherModel not in trainer.mapping


def test_omniopd_checkpoint_restores_reference_and_streaming_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step_dir = tmp_path / "global_step_4"
    config = OmegaConf.create(
        {
            "data": {},
            "actor_rollout_ref": {"actor": {}},
            "trainer": {
                "default_local_dir": str(tmp_path),
                "default_hdfs_dir": None,
                "resume_mode": "resume_path",
                "resume_from_path": str(step_dir),
                "del_local_ckpt_after_load": False,
            },
            "distillation": {"enabled": True, "distillation_loss": {"loss_mode": "omniopd_chunk"}},
        }
    )
    monkeypatch.setattr(trainer_base.ray, "get", lambda value: value)
    trainer = ConcretePPOTrainer.__new__(ConcretePPOTrainer)
    trainer.config = config
    trainer.global_steps = 4
    trainer.use_critic = False
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.compute_omniopd_policy_fingerprint.return_value = ["initial", "initial"]
    trainer.omniopd_initial_actor_fingerprint = "initial"
    trainer.streaming_dataloader = MagicMock()
    trainer.checkpoint_callback = MagicMock()

    trainer._save_checkpoint()

    trainer.streaming_dataloader.save_checkpoint.remote.assert_called_once_with(str(step_dir), 4)
    trainer.actor_rollout_wg.compute_omniopd_policy_fingerprint.assert_called_once_with("reference")
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "4"

    resumed = ConcretePPOTrainer.__new__(ConcretePPOTrainer)
    resumed.config = config
    resumed.actor_rollout_wg = MagicMock()
    resumed.use_critic = False
    resumed._load_checkpoint()

    resumed.actor_rollout_wg.load_checkpoint.assert_called_once_with(
        local_path=str(step_dir / "actor"), del_local_after_load=False
    )
    assert resumed.global_steps == 4
    assert resumed._resume_checkpoint_dir == str(step_dir)
    assert resumed.omniopd_resumed_from_checkpoint
    assert resumed.omniopd_initial_actor_fingerprint == resumed.omniopd_reference_fingerprint == "initial"


@pytest.mark.parametrize(
    ("mode", "logits_mode", "topk"),
    [("omniopd_chunk", "reference_kl", False), ("forward_kl_topk", "topk_logprobs", True)],
)
def test_actor_receives_distillation_and_score_centering_metadata(mode: str, logits_mode: str, topk: bool) -> None:
    trainer = ConcretePPOTrainer.__new__(ConcretePPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 1,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "ppo_epochs": 1,
                    "data_loader_seed": 1,
                    "shuffle": False,
                    "policy_loss": {"rollout_correction": {"score_centering": False}},
                },
                "rollout": {"n": 1, "temperature": 1.0},
            },
            "distillation": {"enabled": True},
        }
    )
    trainer.distillation_config = MagicMock()
    loss = trainer.distillation_config.distillation_loss
    loss.loss_settings = get_distillation_loss_settings(mode)
    loss.use_task_rewards = False
    loss.use_policy_gradient = False
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"mfu": 0.0}}
    batch = KVBatchMeta(partition_id="train", keys=["prompt_0_0"], tags=[{}])

    trainer._update_actor(batch, {})

    assert batch.extra_info["distillation_logits_mode"] == logits_mode
    assert batch.extra_info["distillation_use_topk"] is topk
    assert batch.extra_info["distillation_only"] is topk
    assert batch.extra_info["score_centering"] is False
