"""Determinism regression tests for the CartPole Gymnasium environment."""

from __future__ import annotations

import numpy as np
import pytest

from cartpole.reproducibility import make_seeded_env


SEED = 2027


def _close_all(*envs) -> None:
    for env in envs:
        env.close()


def test_same_seed_reproduces_initial_observation() -> None:
    env_a, obs_a, _ = make_seeded_env(SEED)
    env_b, obs_b, _ = make_seeded_env(SEED)
    try:
        np.testing.assert_array_equal(obs_a, obs_b)
    finally:
        _close_all(env_a, env_b)


def test_action_space_sampling_is_reproducible() -> None:
    env_a, _, _ = make_seeded_env(SEED)
    env_b, _, _ = make_seeded_env(SEED)
    try:
        actions_a = [env_a.action_space.sample() for _ in range(50)]
        actions_b = [env_b.action_space.sample() for _ in range(50)]
        assert actions_a == actions_b
    finally:
        _close_all(env_a, env_b)


def test_fixed_actions_reproduce_complete_trajectory() -> None:
    env_a, _, _ = make_seeded_env(SEED)
    env_b, _, _ = make_seeded_env(SEED)
    try:
        trajectory_a = []
        trajectory_b = []
        for action in [0, 1] * 250:
            obs_a, reward_a, terminated_a, truncated_a, _ = env_a.step(action)
            obs_b, reward_b, terminated_b, truncated_b, _ = env_b.step(action)

            np.testing.assert_array_equal(obs_a, obs_b)
            assert reward_a == reward_b
            assert terminated_a == terminated_b
            assert truncated_a == truncated_b
            trajectory_a.append((reward_a, terminated_a, truncated_a))
            trajectory_b.append((reward_b, terminated_b, truncated_b))

            if terminated_a or truncated_a:
                break

        assert trajectory_a == trajectory_b
    finally:
        _close_all(env_a, env_b)


def test_unseeded_resets_continue_reproducible_rng_stream() -> None:
    env_a, _, _ = make_seeded_env(SEED)
    env_b, _, _ = make_seeded_env(SEED)
    try:
        # Do not reseed subsequent episodes: both environments advance
        # through the same RNG stream established by their first reset.
        for _ in range(5):
            obs_a, _ = env_a.reset()
            obs_b, _ = env_b.reset()
            np.testing.assert_array_equal(obs_a, obs_b)
    finally:
        _close_all(env_a, env_b)


@pytest.mark.parametrize("invalid_seed", [-1, True, 1.5, "42", None])
def test_invalid_seed_is_rejected(invalid_seed) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        make_seeded_env(invalid_seed)
