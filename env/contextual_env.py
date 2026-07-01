"""Advanced contextual bandit environment for e-commerce ad recommendation.

The environment models a one-step decision problem: at each round a user arrives,
the agent observes a context vector, selects one ad, and receives a Bernoulli
click reward. The hidden click probability is non-stationary with respect to the
context, not with respect to time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AdProfile:
    """Latent commercial profile of an ad arm."""

    name: str
    target_category: int
    age_center: float
    income_center: float
    loyalty_weight: float
    recency_weight: float
    base_logit: float
    device_weights: Tuple[float, float, float]
    evening_weight: float
    weekend_weight: float


class ContextualEcommerceEnv:
    """Simulated contextual bandit for ad recommendation.

    State vector
    ------------
    The context vector is continuous/multidimensional and combines demographic,
    behavioral, temporal, device, and interest features:

    ``[age_norm, income_norm, loyalty, recency, hour_sin, hour_cos, is_weekend,
    device_desktop, device_mobile, device_tablet, cat_electronics, cat_fashion,
    cat_home, cat_sports, cat_beauty, cat_gaming]``.

    Actions
    -------
    Each action is an ad profile. The reward distribution is Bernoulli with
    parameter ``p(click | context, ad)``.
    """

    categories: List[str] = [
        "electronics",
        "fashion",
        "home",
        "sports",
        "beauty",
        "gaming",
    ]
    devices: List[str] = ["desktop", "mobile", "tablet"]

    def __init__(self, seed: Optional[int] = None, stochastic_rewards: bool = True):
        self.rng = np.random.default_rng(seed)
        self.stochastic_rewards = stochastic_rewards
        self.feature_names = [
            "age_norm",
            "income_norm",
            "loyalty",
            "recency",
            "hour_sin",
            "hour_cos",
            "is_weekend",
            "device_desktop",
            "device_mobile",
            "device_tablet",
            "cat_electronics",
            "cat_fashion",
            "cat_home",
            "cat_sports",
            "cat_beauty",
            "cat_gaming",
        ]
        self.ad_profiles = self._build_ad_profiles()
        self.n_actions = len(self.ad_profiles)
        self.context_dim = len(self.feature_names)
        self.current_context: Optional[np.ndarray] = None
        self.current_metadata: Optional[Dict[str, object]] = None

    @property
    def n_ads(self) -> int:
        return self.n_actions

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset the RNG if requested and return the first user context."""

        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return self.sample_context()

    def sample_context(self) -> np.ndarray:
        """Generate and store a new realistic e-commerce user context."""

        hour = int(self.rng.integers(0, 24))
        is_weekend = float(self.rng.random() < 2.0 / 7.0)

        age_segment = self.rng.choice(["young", "adult", "senior"], p=[0.42, 0.43, 0.15])
        if age_segment == "young":
            age = self.rng.normal(26, 5)
        elif age_segment == "adult":
            age = self.rng.normal(40, 8)
        else:
            age = self.rng.normal(58, 6)
        age = float(np.clip(age, 18, 70))
        age_norm = (age - 18.0) / 52.0

        income_noise = self.rng.normal(0.0, 0.12)
        income_norm = np.clip(0.18 + 0.55 * age_norm + income_noise, 0.0, 1.0)

        loyalty_alpha = 1.8 + 2.0 * income_norm
        loyalty_beta = 3.2 - 1.2 * is_weekend
        loyalty = float(self.rng.beta(loyalty_alpha, max(loyalty_beta, 0.5)))

        recency = float(np.clip(self.rng.beta(1.2 + 2.2 * loyalty, 2.5), 0.0, 1.0))

        device_probs = self._device_distribution(age_norm, hour, is_weekend)
        device_idx = int(self.rng.choice(len(self.devices), p=device_probs))

        category_probs = self._category_distribution(
            age_norm=age_norm,
            income_norm=income_norm,
            loyalty=loyalty,
            hour=hour,
            device_idx=device_idx,
            is_weekend=is_weekend,
        )
        category_idx = int(self.rng.choice(len(self.categories), p=category_probs))

        hour_angle = 2.0 * np.pi * hour / 24.0
        device_one_hot = np.eye(len(self.devices), dtype=np.float32)[device_idx]
        category_one_hot = np.eye(len(self.categories), dtype=np.float32)[category_idx]

        context = np.concatenate(
            [
                np.array(
                    [
                        age_norm,
                        income_norm,
                        loyalty,
                        recency,
                        np.sin(hour_angle),
                        np.cos(hour_angle),
                        is_weekend,
                    ],
                    dtype=np.float32,
                ),
                device_one_hot,
                category_one_hot,
            ]
        ).astype(np.float32)

        self.current_context = context
        self.current_metadata = {
            "age": age,
            "hour": hour,
            "is_weekend": bool(is_weekend),
            "device": self.devices[device_idx],
            "device_id": device_idx,
            "category": self.categories[category_idx],
            "category_id": category_idx,
            "category_probs": category_probs,
        }
        return context

    def expected_rewards(self, context: np.ndarray) -> np.ndarray:
        """Return true CTR probabilities for all ads under a context."""

        context = np.asarray(context, dtype=np.float32)
        return np.array([self._click_probability(context, ad) for ad in self.ad_profiles], dtype=np.float32)

    def optimal_action(self, context: np.ndarray) -> Tuple[int, float]:
        """Return the best ad and its true expected CTR for a context."""

        probs = self.expected_rewards(context)
        action = int(np.argmax(probs))
        return action, float(probs[action])

    def step(self, action: int) -> Tuple[np.ndarray, float, Dict[str, object]]:
        """Take one bandit step and return ``next_context, reward, info``."""

        if not 0 <= action < self.n_actions:
            raise ValueError(f"Action {action} out of range [0, {self.n_actions}).")

        if self.current_context is None:
            self.sample_context()

        context = np.asarray(self.current_context, dtype=np.float32)
        metadata = dict(self.current_metadata or {})
        probs = self.expected_rewards(context)
        chosen_prob = float(probs[action])
        optimal_action = int(np.argmax(probs))
        optimal_prob = float(probs[optimal_action])

        if self.stochastic_rewards:
            reward = float(self.rng.random() < chosen_prob)
        else:
            reward = chosen_prob

        info = {
            "chosen_prob": chosen_prob,
            "optimal_prob": optimal_prob,
            "optimal_action": optimal_action,
            "expected_regret": optimal_prob - chosen_prob,
            "ad_name": self.ad_profiles[action].name,
            "optimal_ad_name": self.ad_profiles[optimal_action].name,
            **metadata,
        }
        next_context = self.sample_context()
        return next_context, reward, info

    def estimate_global_ctrs(self, n_samples: int = 10000, seed: Optional[int] = None) -> np.ndarray:
        """Estimate non-contextual mean CTRs by Monte Carlo over the user mix."""

        probe = ContextualEcommerceEnv(seed=seed, stochastic_rewards=False)
        probs = []
        for _ in range(n_samples):
            probs.append(probe.expected_rewards(probe.sample_context()))
        return np.mean(np.asarray(probs), axis=0)

    def _build_ad_profiles(self) -> List[AdProfile]:
        return [
            AdProfile("Premium Electronics", 0, 0.42, 0.72, 0.35, 0.35, -2.45, (0.35, 0.15, 0.05), 0.15, 0.05),
            AdProfile("Fashion Flash Sale", 1, 0.24, 0.42, 0.10, 0.65, -2.35, (0.05, 0.45, 0.10), 0.45, 0.20),
            AdProfile("Smart Home Bundle", 2, 0.55, 0.62, 0.50, 0.20, -2.50, (0.30, 0.10, 0.25), 0.05, 0.35),
            AdProfile("Sports Performance", 3, 0.34, 0.48, 0.25, 0.45, -2.40, (0.05, 0.30, 0.05), 0.25, 0.45),
            AdProfile("Beauty Care", 4, 0.30, 0.45, 0.30, 0.60, -2.38, (0.05, 0.42, 0.12), 0.35, 0.25),
            AdProfile("Gaming Weekend Deal", 5, 0.20, 0.38, 0.05, 0.70, -2.55, (0.20, 0.30, 0.02), 0.65, 0.55),
        ]

    def _device_distribution(self, age_norm: float, hour: int, is_weekend: float) -> np.ndarray:
        work_hours = 1.0 if 9 <= hour <= 17 and not is_weekend else 0.0
        evening = 1.0 if hour >= 18 or hour <= 1 else 0.0
        desktop = 0.35 + 0.30 * work_hours + 0.12 * age_norm
        mobile = 0.45 + 0.22 * evening + 0.12 * is_weekend - 0.18 * age_norm
        tablet = 0.12 + 0.12 * age_norm + 0.08 * evening
        probs = np.clip(np.array([desktop, mobile, tablet], dtype=np.float64), 0.01, None)
        return probs / probs.sum()

    def _category_distribution(
        self,
        age_norm: float,
        income_norm: float,
        loyalty: float,
        hour: int,
        device_idx: int,
        is_weekend: float,
    ) -> np.ndarray:
        evening = 1.0 if hour >= 18 or hour <= 1 else 0.0
        mobile = 1.0 if self.devices[device_idx] == "mobile" else 0.0
        desktop = 1.0 if self.devices[device_idx] == "desktop" else 0.0

        logits = np.array(
            [
                0.25 + 0.70 * income_norm + 0.25 * desktop,
                0.35 + 0.40 * mobile + 0.25 * evening - 0.20 * age_norm,
                0.10 + 0.55 * age_norm + 0.35 * income_norm + 0.25 * loyalty,
                0.15 + 0.35 * is_weekend + 0.25 * mobile,
                0.10 + 0.30 * mobile + 0.20 * evening,
                0.25 + 0.55 * (1.0 - age_norm) + 0.30 * evening + 0.35 * is_weekend,
            ],
            dtype=np.float64,
        )
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / exp_logits.sum()

    def _click_probability(self, context: np.ndarray, ad: AdProfile) -> float:
        age_norm = float(context[0])
        income_norm = float(context[1])
        loyalty = float(context[2])
        recency = float(context[3])
        hour_sin = float(context[4])
        is_weekend = float(context[6])
        device_vec = context[7:10]
        category_vec = context[10:16]
        target_interest = float(category_vec[ad.target_category])
        evening_signal = max(0.0, -hour_sin)

        category_match = 2.05 * target_interest
        age_fit = -1.25 * abs(age_norm - ad.age_center)
        income_fit = -0.80 * abs(income_norm - ad.income_center)
        device_fit = float(np.dot(device_vec, np.asarray(ad.device_weights, dtype=np.float32)))
        behavioral_fit = ad.loyalty_weight * loyalty + ad.recency_weight * recency
        temporal_fit = ad.evening_weight * evening_signal + ad.weekend_weight * is_weekend

        cross_sell = 0.0
        if target_interest > 0.5 and recency > 0.65:
            cross_sell += 0.35
        if ad.target_category in (1, 4, 5) and device_vec[1] > 0.5:
            cross_sell += 0.22
        if ad.target_category in (2, 3, 5) and is_weekend > 0.5:
            cross_sell += 0.18
        if ad.target_category == 0 and income_norm > 0.70 and loyalty > 0.55:
            cross_sell += 0.25

        logit = (
            ad.base_logit
            + category_match
            + age_fit
            + income_fit
            + device_fit
            + behavioral_fit
            + temporal_fit
            + cross_sell
        )
        probability = 1.0 / (1.0 + np.exp(-logit))
        return float(np.clip(probability, 0.01, 0.85))
