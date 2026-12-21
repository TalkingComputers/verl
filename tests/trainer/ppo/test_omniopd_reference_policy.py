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

from omegaconf import OmegaConf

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
