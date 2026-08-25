#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Tests for the learner's resume logic (see #3584)."""

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("grpc")

from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig  # noqa: E402
from lerobot.rl.learner import handle_resume_logic  # noqa: E402
from lerobot.rl.train_rl import TrainRLServerPipelineConfig  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    CHECKPOINTS_DIR,
    LAST_CHECKPOINT_LINK,
    PRETRAINED_MODEL_DIR,
)


def make_cfg(output_dir, resume=False):
    cfg = TrainRLServerPipelineConfig()
    cfg.policy = GaussianActorConfig()
    cfg.output_dir = output_dir
    cfg.resume = resume
    return cfg


def write_checkpoint(output_dir):
    """Lay out `<output_dir>/checkpoints/last/pretrained_model/train_config.json` like save_checkpoint."""
    pretrained_dir = output_dir / CHECKPOINTS_DIR / LAST_CHECKPOINT_LINK / PRETRAINED_MODEL_DIR
    pretrained_dir.mkdir(parents=True)
    make_cfg(output_dir).save_pretrained(pretrained_dir)
    return pretrained_dir


def test_handle_resume_logic_points_policy_at_checkpoint(tmp_path):
    """Resuming must restore the checkpoint paths that reloading train_config.json discards.

    Policy weights are only restored through `make_policy` from `policy.pretrained_path`
    (algorithm state deliberately excludes them), so a resumed config that leaves it unset
    silently reinitializes the policy from scratch.
    """
    pretrained_dir = write_checkpoint(tmp_path)

    resumed = handle_resume_logic(make_cfg(tmp_path, resume=True))

    assert resumed.resume is True
    assert resumed.checkpoint_path == tmp_path / CHECKPOINTS_DIR / LAST_CHECKPOINT_LINK
    assert resumed.policy is not None
    assert resumed.policy.pretrained_path == pretrained_dir


def test_handle_resume_logic_without_checkpoint_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No model checkpoint found"):
        handle_resume_logic(make_cfg(tmp_path, resume=True))


def test_handle_resume_logic_fresh_run_passthrough(tmp_path):
    cfg = make_cfg(tmp_path / "new_run", resume=False)
    assert handle_resume_logic(cfg) is cfg


def test_handle_resume_logic_fresh_run_with_existing_checkpoint_raises(tmp_path):
    write_checkpoint(tmp_path)
    with pytest.raises(RuntimeError, match="already exists"):
        handle_resume_logic(make_cfg(tmp_path, resume=False))
