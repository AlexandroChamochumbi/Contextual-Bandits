"""Metrics for contextual bandit experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def instantaneous_expected_regret(optimal_prob: float, chosen_prob: float) -> float:
    """Expected contextual regret for one round."""

    return float(max(0.0, optimal_prob - chosen_prob))


def cumulative_ctr(rewards: np.ndarray) -> np.ndarray:
    """Return cumulative click-through rate after each step."""

    rewards = np.asarray(rewards, dtype=float)
    steps = np.arange(1, len(rewards) + 1, dtype=float)
    return np.cumsum(rewards) / steps


def rolling_ctr(series: pd.Series, window: int = 100) -> pd.Series:
    """Smoothed CTR from binary rewards."""

    return series.rolling(window=window, min_periods=1).mean()


def summarize_runs(dfs: Dict[str, pd.DataFrame], n_rounds: int) -> pd.DataFrame:
    """Create a final comparison table across agents and seeds."""

    rows = []
    for name, df in dfs.items():
        final = df[df["step"] == n_rounds]
        reward_by_seed = final.groupby("seed")["cum_reward"].mean()
        regret_by_seed = final.groupby("seed")["cum_regret"].mean()
        ctr_by_seed = final.groupby("seed")["cum_ctr"].mean()
        oracle_ctr_by_seed = final.groupby("seed")["oracle_ctr"].mean()
        rows.append(
            {
                "Agent": name,
                "Mean_Cum_Reward": round(float(reward_by_seed.mean()), 3),
                "Std_Cum_Reward": round(float(reward_by_seed.std(ddof=1)), 3),
                "Mean_Cum_Regret": round(float(regret_by_seed.mean()), 3),
                "Std_Cum_Regret": round(float(regret_by_seed.std(ddof=1)), 3),
                "Mean_CTR": round(float(ctr_by_seed.mean()), 4),
                "Mean_Oracle_CTR": round(float(oracle_ctr_by_seed.mean()), 4),
                "CTR_Efficiency": round(float(ctr_by_seed.mean() / oracle_ctr_by_seed.mean()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean_Cum_Regret").reset_index(drop=True)


def paired_improvement(summary: pd.DataFrame, candidate: str, baseline: str) -> Dict[str, float]:
    """Compute high-level improvement ratios from a summary table."""

    candidate_row = summary.loc[summary["Agent"] == candidate].iloc[0]
    baseline_row = summary.loc[summary["Agent"] == baseline].iloc[0]
    return {
        "reward_lift_pct": 100.0
        * (candidate_row["Mean_Cum_Reward"] - baseline_row["Mean_Cum_Reward"])
        / max(baseline_row["Mean_Cum_Reward"], 1e-9),
        "regret_reduction_pct": 100.0
        * (baseline_row["Mean_Cum_Regret"] - candidate_row["Mean_Cum_Regret"])
        / max(baseline_row["Mean_Cum_Regret"], 1e-9),
        "ctr_lift_pct": 100.0
        * (candidate_row["Mean_CTR"] - baseline_row["Mean_CTR"])
        / max(baseline_row["Mean_CTR"], 1e-9),
    }
