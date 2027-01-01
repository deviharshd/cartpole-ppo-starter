"""Robust, reproducible evaluation for a trained CartPole PPO policy.

Run from the repository root:
    python cartpole/cartpole_eval_robust.py --episodes 100 --seed 42
    python cartpole/cartpole_eval_robust.py --episodes 100 --seed 42 --csv results.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ENV_ID = "CartPole-v1"
DEFAULT_MODEL_NAME = "cartpole_ppo_model"
SOLVED_THRESHOLD = 475.0


def evaluate(
    model_name: str = DEFAULT_MODEL_NAME,
    episodes: int = 100,
    seed: int = 42,
    render: bool = False,
) -> list[dict[str, float | int]]:
    """Evaluate a policy on reproducibly seeded, independent episodes."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    model_path = Path(__file__).resolve().parent / "models" / f"{model_name}.zip"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train a model before evaluating it."
        )

    model = PPO.load(str(model_path))
    env = gym.make(ENV_ID, render_mode="human" if render else None)
    results: list[dict[str, float | int]] = []

    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            observation, _ = env.reset(seed=episode_seed)
            terminated = truncated = False
            total_reward = 0.0

            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)

            results.append(
                {"episode": episode + 1, "seed": episode_seed, "return": total_reward}
            )
    finally:
        env.close()

    return results


def summarize(results: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Calculate descriptive statistics and a normal-approximation 95% CI."""
    if not results:
        raise ValueError("Cannot summarize an empty evaluation")

    returns = [float(row["return"]) for row in results]
    average = mean(returns)
    sample_std = stdev(returns) if len(returns) > 1 else 0.0
    standard_error = sample_std / np.sqrt(len(returns))

    return {
        "episodes": len(returns),
        "mean_return": average,
        "std_return": sample_std,
        "min_return": min(returns),
        "max_return": max(returns),
        "median_return": float(np.median(returns)),
        "solved_rate_pct": 100.0
        * sum(value >= SOLVED_THRESHOLD for value in returns)
        / len(returns),
        "ci95_low": average - 1.96 * standard_error,
        "ci95_high": average + 1.96 * standard_error,
    }


def write_csv(results: list[dict[str, float | int]], output: Path) -> None:
    """Write per-episode results to a CSV file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["episode", "seed", "return"])
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a CartPole PPO model across reproducible episode seeds."
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path for per-episode CSV results.",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    results = evaluate(
        model_name=args.model_name,
        episodes=args.episodes,
        seed=args.seed,
        render=args.render,
    )
    stats = summarize(results)

    print("\nRobust PPO evaluation")
    print("---------------------")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key:16s}: {value:.2f}")
        else:
            print(f"{key:16s}: {value}")

    print(
        f"\nSolved threshold: return >= {SOLVED_THRESHOLD:.0f} "
               f"(CartPole-v1 benchmark threshold; not a guarantee of robustness)."
    )
    if args.csv is not None:
        write_csv(results, args.csv)
        print(f"Per-episode results saved to: {args.csv}")


if __name__ == "__main__":
    main()
