#!/usr/bin/env python
"""Halo eval-env launcher with the ``authrl`` environment registered.

Usage inside the Halo Docker image:
    PYTHONPATH=$PWD python authrl/eval_env.py --env_type authrl --dataset data/eval_ood.jsonl \\
        --split train --context_fields task cell domain --base_url http://localhost:8000/v1 \\
        --model google/gemma-4-26B-A4B-it --num_examples 40
"""

from __future__ import annotations

import authrl.halo_env  # noqa: F401  registers "authrl" in halo.environments.registry
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
