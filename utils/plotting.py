"""Plotting utilities for Project 2 experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def _prepare_output(output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)


def plot_cumulative_reward(dfs: Dict[str, pd.DataFrame], output_path: str) -> None:
    _prepare_output(output_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["cum_reward"].agg(["mean", "std"])
        ax.plot(grouped.index, grouped["mean"], label=name, linewidth=2)
        ax.fill_between(grouped.index, grouped["mean"] - grouped["std"], grouped["mean"] + grouped["std"], alpha=0.15)
    ax.set_title("Cumulative Clicks by Agent")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative clicks")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_cumulative_regret(dfs: Dict[str, pd.DataFrame], output_path: str) -> None:
    _prepare_output(output_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["cum_regret"].agg(["mean", "std"])
        ax.plot(grouped.index, grouped["mean"], label=name, linewidth=2)
        ax.fill_between(grouped.index, grouped["mean"] - grouped["std"], grouped["mean"] + grouped["std"], alpha=0.15)
    ax.set_title("Cumulative Expected Contextual Regret")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative regret")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_ctr(dfs: Dict[str, pd.DataFrame], output_path: str, window: int = 100) -> None:
    _prepare_output(output_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, df in dfs.items():
        grouped = df.groupby("step")["reward"].mean()
        smoothed = grouped.rolling(window=window, min_periods=1).mean()
        ax.plot(smoothed.index, smoothed, label=name, linewidth=2)
    ax.set_title(f"Rolling CTR (window={window})")
    ax.set_xlabel("Round")
    ax.set_ylabel("Click-through rate")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_segment_policy(df: pd.DataFrame, output_path: str, agent_name: str) -> None:
    """Heatmap-like matrix of selected ads by interest category for one agent."""

    _prepare_output(output_path)
    sub = df[df["agent"] == agent_name]
    matrix = pd.crosstab(sub["category"], sub["action"], normalize="index")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    image = ax.imshow(matrix.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([f"Ad {col}" for col in matrix.columns])
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_title(f"Policy Personalization by Category: {agent_name}")
    ax.set_xlabel("Selected ad")
    ax.set_ylabel("User interest category")
    fig.colorbar(image, ax=ax, label="Selection share")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
