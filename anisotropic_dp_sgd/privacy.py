from __future__ import annotations

from dataclasses import dataclass

from opacus.accountants import RDPAccountant


@dataclass(frozen=True)
class PrivacyConfig:
    """Configuration for the DP accountant."""

    delta: float

    def __post_init__(self) -> None:
        if not (0.0 < self.delta < 1.0):
            raise ValueError("delta must be in the open interval (0, 1)")


class PrivacyTracker:
    """Thin wrapper around Opacus's RDP accountant."""

    def __init__(self, config: PrivacyConfig):
        self.config = config
        self.accountant = RDPAccountant()

    def step(self, *, noise_multiplier: float, sample_rate: float) -> None:
        if noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        if not (0.0 < sample_rate <= 1.0):
            raise ValueError("sample_rate must be in the interval (0, 1]")

        self.accountant.step(
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
        )

    def epsilon(self) -> float:
        return float(self.accountant.get_epsilon(delta=self.config.delta))
