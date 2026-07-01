"""Run Project 2 contextual bandit experiments.

Usage
-----
python main_experiments.py
python main_experiments.py --n-rounds 1000 --n-seeds 5 --live-plot
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

from agents.neural_bandit import NeuralContextualBandit
from env.contextual_env import ContextualEcommerceEnv
from utils.metrics import instantaneous_expected_regret, paired_improvement, summarize_runs
from utils.plotting import (
    plot_ctr,
    plot_cumulative_regret,
    plot_cumulative_reward,
    plot_segment_policy,
)


class RandomAgent:
    """Uniform random baseline."""

    def __init__(self, n_actions: int, seed: Optional[int] = None):
        self.n_actions = int(n_actions)
        self.seed = seed
        self.name = "Random"
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)

    def select_action(self, context: np.ndarray) -> int:
        return int(self.rng.integers(self.n_actions))

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        return None


class FixedBestGlobalAgent:
    """Non-contextual fixed policy: always show the globally best ad."""

    def __init__(self, fixed_action: int):
        self.fixed_action = int(fixed_action)
        self.name = f"FixedBestGlobal(ad={self.fixed_action})"

    def reset(self, seed: Optional[int] = None) -> None:
        return None

    def select_action(self, context: np.ndarray) -> int:
        return self.fixed_action

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        return None


class TabularEpsilonGreedyAgent:
    """P1-style epsilon-greedy baseline that ignores user context."""

    def __init__(
        self,
        n_actions: int,
        epsilon: float = 0.10,
        epsilon_decay: Optional[float] = None,
        seed: Optional[int] = None,
    ):
        self.n_actions = int(n_actions)
        self.initial_epsilon = float(epsilon)
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.name = f"TabularEpsilonGreedy(eps={epsilon})"
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.q_values = np.zeros(self.n_actions, dtype=np.float64)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)
        self.epsilon = self.initial_epsilon

    def select_action(self, context: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        best = np.flatnonzero(self.q_values == self.q_values.max())
        return int(self.rng.choice(best))

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.q_values[action] += (reward - self.q_values[action]) / self.counts[action]
        if self.epsilon_decay is not None:
            self.epsilon *= self.epsilon_decay


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_agent_factories(
    env: ContextualEcommerceEnv,
    n_rounds: int,
    fixed_action: int,
) -> List[Callable[[int], object]]:
    """Create fresh agents per seed so neural weights never leak across runs."""

    return [
        lambda seed: RandomAgent(n_actions=env.n_actions, seed=seed),
        lambda seed: FixedBestGlobalAgent(fixed_action=fixed_action),
        lambda seed: TabularEpsilonGreedyAgent(n_actions=env.n_actions, epsilon=0.10, epsilon_decay=None, seed=seed),
        lambda seed: NeuralContextualBandit(
            context_dim=env.context_dim,
            n_actions=env.n_actions,
            hidden_sizes=(128, 64),
            lr=1e-3,
            batch_size=128,
            buffer_capacity=max(5000, n_rounds * 4),
            warm_start=min(256, max(64, n_rounds // 10)),
            train_every=1,
            updates_per_step=1,
            epsilon_start=0.60,
            epsilon_end=0.03,
            epsilon_decay=0.9975,
            dropout_p=0.10,
            uncertainty_bonus=0.15,
            mc_dropout_samples=8,
            seed=seed,
        ),
    ]


def maybe_update_live_plot(
    live_state: Optional[Dict[str, object]],
    dfs_partial: Dict[str, List[float]],
    step: int,
    interval: int,
) -> None:
    if live_state is None or step % interval != 0:
        return
    ax = live_state["ax"]
    fig = live_state["fig"]
    ax.clear()
    for name, rewards in dfs_partial.items():
        if rewards:
            ctr = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
            ax.plot(ctr, label=name)
    ax.set_title("Live cumulative CTR during seed 0")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative CTR")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.canvas.draw()
    fig.canvas.flush_events()


def run_experiments(
    n_rounds: int,
    n_seeds: int,
    output_dir: Path,
    prior_samples: int,
    live_plot: bool = False,
    live_interval: int = 50,
) -> Dict[str, pd.DataFrame]:
    probe_env = ContextualEcommerceEnv(seed=123, stochastic_rewards=False)
    global_ctrs = probe_env.estimate_global_ctrs(n_samples=prior_samples, seed=987)
    fixed_action = int(np.argmax(global_ctrs))
    factories = build_agent_factories(probe_env, n_rounds=n_rounds, fixed_action=fixed_action)

    records: Dict[str, List[Dict[str, object]]] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    live_state = None
    if live_plot:
        import matplotlib.pyplot as plt

        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 5))
        live_state = {"fig": fig, "ax": ax}

    for seed in range(n_seeds):
        set_global_seed(seed)
        agents = [factory(seed) for factory in factories]
        live_rewards = {agent.name: [] for agent in agents}

        for agent in agents:
            env = ContextualEcommerceEnv(seed=seed, stochastic_rewards=True)
            context = env.reset(seed=seed)
            agent.reset(seed) if hasattr(agent, "reset") else None
            cum_reward = 0.0
            cum_regret = 0.0
            cum_oracle_prob = 0.0

            records.setdefault(agent.name, [])
            for step in range(1, n_rounds + 1):
                action = int(agent.select_action(context))
                next_context, reward, info = env.step(action)
                loss = agent.update(context, action, reward)

                instant_regret = instantaneous_expected_regret(info["optimal_prob"], info["chosen_prob"])
                cum_reward += reward
                cum_regret += instant_regret
                cum_oracle_prob += info["optimal_prob"]

                records[agent.name].append(
                    {
                        "agent": agent.name,
                        "seed": seed,
                        "step": step,
                        "action": action,
                        "optimal_action": info["optimal_action"],
                        "reward": reward,
                        "cum_reward": cum_reward,
                        "chosen_prob": info["chosen_prob"],
                        "optimal_prob": info["optimal_prob"],
                        "instant_regret": instant_regret,
                        "cum_regret": cum_regret,
                        "cum_ctr": cum_reward / step,
                        "oracle_ctr": cum_oracle_prob / step,
                        "epsilon": getattr(agent, "epsilon", np.nan),
                        "loss": np.nan if loss is None else loss,
                        "category": info["category"],
                        "device": info["device"],
                        "hour": info["hour"],
                    }
                )

                if live_plot and seed == 0:
                    live_rewards[agent.name].append(reward)
                    maybe_update_live_plot(live_state, live_rewards, step, live_interval)

                context = next_context

            print(
                f"seed={seed:02d} agent={agent.name:<32} "
                f"reward={cum_reward:.0f} regret={cum_regret:.2f} ctr={cum_reward / n_rounds:.3f}"
            )

    dfs = {name: pd.DataFrame(rows) for name, rows in records.items()}
    for name, df in dfs.items():
        safe_name = name.replace(" ", "_").replace("=", "").replace("(", "").replace(")", "")
        df.to_csv(output_dir / f"{safe_name}.csv", index=False)

    all_rows = pd.concat(dfs.values(), ignore_index=True)
    all_rows.to_csv(output_dir / "all_runs.csv", index=False)
    pd.DataFrame({"ad": list(range(len(global_ctrs))), "estimated_global_ctr": global_ctrs}).to_csv(
        output_dir / "estimated_global_ctrs.csv",
        index=False,
    )
    return dfs


def generate_outputs(dfs: Dict[str, pd.DataFrame], n_rounds: int, output_dir: Path) -> pd.DataFrame:
    summary = summarize_runs(dfs, n_rounds=n_rounds)
    summary.to_csv(output_dir / "summary.csv", index=False)

    plot_cumulative_reward(dfs, str(output_dir / "cumulative_reward.png"))
    plot_cumulative_regret(dfs, str(output_dir / "cumulative_expected_regret.png"))
    plot_ctr(dfs, str(output_dir / "rolling_ctr.png"), window=max(25, n_rounds // 40))

    all_rows = pd.concat(dfs.values(), ignore_index=True)
    if "NeuralContextualBandit" in dfs:
        plot_segment_policy(all_rows, str(output_dir / "neural_policy_by_category.png"), "NeuralContextualBandit")

    if "NeuralContextualBandit" in set(summary["Agent"]) and "TabularEpsilonGreedy(eps=0.1)" in set(summary["Agent"]):
        improvement = paired_improvement(summary, "NeuralContextualBandit", "TabularEpsilonGreedy(eps=0.1)")
        pd.DataFrame([improvement]).to_csv(output_dir / "neural_vs_tabular_improvement.csv", index=False)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contextual Neural Bandit experiments for Project 2.")
    parser.add_argument("--n-rounds", type=int, default=3000, help="Rounds per independent seed.")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of independent random seeds.")
    parser.add_argument("--prior-samples", type=int, default=12000, help="Samples used to estimate fixed global best ad.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV and plots.")
    parser.add_argument("--live-plot", action="store_true", help="Show a live CTR plot for screen recording.")
    parser.add_argument("--live-interval", type=int, default=50, help="Rounds between live plot refreshes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Running contextual e-commerce bandit experiments...")
    print(f"rounds={args.n_rounds} seeds={args.n_seeds} output_dir={args.output_dir}")
    dfs = run_experiments(
        n_rounds=args.n_rounds,
        n_seeds=args.n_seeds,
        output_dir=args.output_dir,
        prior_samples=args.prior_samples,
        live_plot=args.live_plot,
        live_interval=args.live_interval,
    )
    summary = generate_outputs(dfs, n_rounds=args.n_rounds, output_dir=args.output_dir)
    print("\nFinal summary:")
    print(summary.to_markdown(index=False))
    print(f"\nDone. Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
