"""Neural contextual bandit agent implemented with PyTorch."""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import nn


@dataclass
class Transition:
    context: np.ndarray
    action: int
    reward: float


class ReplayBuffer:
    """Fixed-size replay memory for contextual bandit transitions."""

    def __init__(self, capacity: int, seed: Optional[int] = None):
        self.capacity = int(capacity)
        self.memory: Deque[Transition] = deque(maxlen=self.capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.memory)

    def push(self, context: np.ndarray, action: int, reward: float) -> None:
        self.memory.append(Transition(np.asarray(context, dtype=np.float32), int(action), float(reward)))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if batch_size > len(self.memory):
            raise ValueError("Cannot sample more transitions than the buffer contains.")
        indices = self.rng.choice(len(self.memory), size=batch_size, replace=False)
        batch = [self.memory[int(i)] for i in indices]
        contexts = np.stack([item.context for item in batch]).astype(np.float32)
        actions = np.array([item.action for item in batch], dtype=np.int64)
        rewards = np.array([item.reward for item in batch], dtype=np.float32)
        return contexts, actions, rewards


class CTRNetwork(nn.Module):
    """MLP that predicts one click logit per ad."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (128, 64),
        dropout_p: float = 0.10,
    ):
        super().__init__()
        layers: Iterable[nn.Module] = []
        previous = input_dim
        modules = []
        for hidden in hidden_sizes:
            modules.extend(
                [
                    nn.Linear(previous, hidden),
                    nn.LayerNorm(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                ]
            )
            previous = hidden
        modules.append(nn.Linear(previous, output_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        return self.net(contexts)


class NeuralContextualBandit:
    """Neural contextual bandit with replay training and decaying exploration.

    The model estimates ``P(click | context, ad)`` for every ad. During training
    the BCE loss is applied only to the logit associated with the selected action,
    matching the partial-feedback nature of bandit learning.
    """

    def __init__(
        self,
        context_dim: int,
        n_actions: int,
        hidden_sizes: Sequence[int] = (128, 64),
        lr: float = 1e-3,
        batch_size: int = 128,
        buffer_capacity: int = 50000,
        warm_start: int = 256,
        train_every: int = 1,
        updates_per_step: int = 1,
        epsilon_start: float = 0.60,
        epsilon_end: float = 0.03,
        epsilon_decay: float = 0.9975,
        dropout_p: float = 0.10,
        uncertainty_bonus: float = 0.15,
        mc_dropout_samples: int = 8,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.context_dim = int(context_dim)
        self.n_actions = int(n_actions)
        self.hidden_sizes = tuple(hidden_sizes)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.buffer_capacity = int(buffer_capacity)
        self.warm_start = int(warm_start)
        self.train_every = int(train_every)
        self.updates_per_step = int(updates_per_step)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.dropout_p = float(dropout_p)
        self.uncertainty_bonus = float(uncertainty_bonus)
        self.mc_dropout_samples = int(mc_dropout_samples)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.name = "NeuralContextualBandit"
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(0 if self.seed is None else int(self.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0 if self.seed is None else int(self.seed))
        self.model = CTRNetwork(
            input_dim=self.context_dim,
            output_dim=self.n_actions,
            hidden_sizes=self.hidden_sizes,
            dropout_p=self.dropout_p,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.replay = ReplayBuffer(self.buffer_capacity, seed=self.seed)
        self.epsilon = self.epsilon_start
        self.t = 0
        self.last_loss: Optional[float] = None

    def select_action(self, context: np.ndarray) -> int:
        self.t += 1
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        scores = self.predict_ctr(context, include_uncertainty=True)
        best = np.flatnonzero(scores == scores.max())
        return int(self.rng.choice(best))

    def predict_ctr(self, context: np.ndarray, include_uncertainty: bool = False) -> np.ndarray:
        context_tensor = torch.as_tensor(context, dtype=torch.float32, device=self.device).unsqueeze(0)
        if include_uncertainty and self.mc_dropout_samples > 1 and self.uncertainty_bonus > 0:
            self.model.train()
            samples = []
            with torch.no_grad():
                for _ in range(self.mc_dropout_samples):
                    samples.append(torch.sigmoid(self.model(context_tensor)).squeeze(0).detach().cpu().numpy())
            sample_array = np.stack(samples)
            mean = sample_array.mean(axis=0)
            std = sample_array.std(axis=0)
            return mean + self.uncertainty_bonus * std

        self.model.eval()
        with torch.no_grad():
            logits = self.model(context_tensor).squeeze(0)
            return torch.sigmoid(logits).detach().cpu().numpy()

    def update(self, context: np.ndarray, action: int, reward: float) -> Optional[float]:
        self.replay.push(context, action, reward)
        loss_value = None

        if len(self.replay) >= self.warm_start and self.t % self.train_every == 0:
            for _ in range(self.updates_per_step):
                loss_value = self._train_step()

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.last_loss = loss_value if loss_value is not None else self.last_loss
        return loss_value

    def _train_step(self) -> float:
        contexts, actions, rewards = self.replay.sample(min(self.batch_size, len(self.replay)))
        context_tensor = torch.as_tensor(contexts, dtype=torch.float32, device=self.device)
        action_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)

        self.model.train()
        logits = self.model(context_tensor)
        chosen_logits = logits.gather(1, action_tensor).squeeze(1)
        loss = self.loss_fn(chosen_logits, reward_tensor)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()
        return float(loss.detach().cpu().item())
