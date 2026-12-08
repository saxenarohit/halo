#!/usr/bin/env python
"""Halo Environmental GRPO launcher with the ``authrl`` environment registered.

Usage inside the Halo Docker image (ensure the repo root is on ``PYTHONPATH`` so Ray actors can import ``authrl``):
    PYTHONPATH=$PWD torchrun --nproc_per_node=1 authrl/train_env_grpo.py \\
        authrl/configs/gemma4-26b-a4b-authrl-lora-grpo.yaml
"""

from __future__ import annotations

import authrl.halo_env  # noqa: F401  registers "authrl" in halo.environments.registry
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
