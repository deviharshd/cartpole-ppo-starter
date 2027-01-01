"""Helpers for reproducible CartPole environment experiments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


def make_seeded_env(
    seed: int,
    render_mode: str | None = None,
) -> tuple[gym.Env, np.ndarray, dict[str, Any]]:
    """Create CartPole-v1 with its environment and action space seeded.

    Gymnasium seeds the environment RNG through the first reset(seed=...).
    The action space has a separate RNG, so it is seeded explicitly as well.
    Subsequent resets should omit seed to continue the seeded RNG stream.

    The caller owns the returned environment and must close it.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    env = gym.make("CartPole-v1", render_mode=render_mode)
    try:
        observation, info = env.reset(seed=seed)
        env.action_space.seed(seed)
    except Exception:
        env.close()
        raise

    return env, observation, info
