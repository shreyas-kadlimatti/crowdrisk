"""Optional temporal alert confirmation state machine with hysteresis.

Kept strictly separate from the raw LSTM classification and risk score so
model outputs remain transparent while transient single-window spikes can be
filtered when Confirmed Alert mode is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ConfirmationSnapshot:
    """Current state of the temporal alert confirmation state machine."""

    status: str  # "INITIALIZING", "NORMAL", "MONITORING", or "RISK"
    elevated_elapsed_sec: float
    recovery_elapsed_sec: float
    confirm_duration_sec: float
    recovery_duration_sec: float
    entry_threshold: float
    exit_threshold: float


class AlertConfirmationPolicy:
    """State machine: NORMAL <-> MONITORING -> RISK with hysteresis & recovery."""

    def __init__(
        self,
        entry_threshold: float = 0.67,
        exit_threshold: float = 0.45,
        confirm_duration_sec: float = 0.75,
        recovery_duration_sec: float = 1.00,
    ):
        self.entry_threshold = float(entry_threshold)
        self.exit_threshold = float(min(exit_threshold, entry_threshold))
        self.confirm_duration_sec = max(0.0, float(confirm_duration_sec))
        self.recovery_duration_sec = max(0.0, float(recovery_duration_sec))

        self.state: str = "NORMAL"
        self._elevated_start_t: Optional[float] = None
        self._recovery_start_t: Optional[float] = None
        self._last_t: float = 0.0

    def reset(self) -> None:
        self.state = "NORMAL"
        self._elevated_start_t = None
        self._recovery_start_t = None
        self._last_t = 0.0

    def configure(
        self,
        entry_threshold: Optional[float] = None,
        exit_threshold: Optional[float] = None,
        confirm_duration_sec: Optional[float] = None,
        recovery_duration_sec: Optional[float] = None,
    ) -> None:
        if entry_threshold is not None:
            self.entry_threshold = float(entry_threshold)
        if exit_threshold is not None:
            self.exit_threshold = float(exit_threshold)
        if self.exit_threshold > self.entry_threshold:
            self.exit_threshold = max(0.10, round(self.entry_threshold - 0.15, 2))
        if confirm_duration_sec is not None:
            self.confirm_duration_sec = max(0.0, float(confirm_duration_sec))
        if recovery_duration_sec is not None:
            self.recovery_duration_sec = max(0.0, float(recovery_duration_sec))

    def update(
        self,
        raw_risk_score: Optional[float],
        timestamp_sec: float,
        is_new_eval: bool,
    ) -> ConfirmationSnapshot:
        """Advance state machine ONLY on newly evaluated LSTM windows."""
        if raw_risk_score is None:
            return ConfirmationSnapshot(
                status="INITIALIZING",
                elevated_elapsed_sec=0.0,
                recovery_elapsed_sec=0.0,
                confirm_duration_sec=self.confirm_duration_sec,
                recovery_duration_sec=self.recovery_duration_sec,
                entry_threshold=self.entry_threshold,
                exit_threshold=self.exit_threshold,
            )

        t = float(timestamp_sec)
        self._last_t = t

        if is_new_eval:
            if self.state == "NORMAL":
                if raw_risk_score >= self.entry_threshold:
                    if self.confirm_duration_sec <= 0.0:
                        self.state = "RISK"
                        self._elevated_start_t = None
                    else:
                        self.state = "MONITORING"
                        self._elevated_start_t = t
                    self._recovery_start_t = None

            elif self.state == "MONITORING":
                if raw_risk_score >= self.entry_threshold:
                    if self._elevated_start_t is None:
                        self._elevated_start_t = t
                    if (t - self._elevated_start_t) >= self.confirm_duration_sec:
                        self.state = "RISK"
                        self._elevated_start_t = None
                        self._recovery_start_t = None
                else:
                    self.state = "NORMAL"
                    self._elevated_start_t = None
                    self._recovery_start_t = None

            elif self.state == "RISK":
                if raw_risk_score <= self.exit_threshold:
                    if self._recovery_start_t is None:
                        self._recovery_start_t = t
                    if (t - self._recovery_start_t) >= self.recovery_duration_sec:
                        self.state = "NORMAL"
                        self._elevated_start_t = None
                        self._recovery_start_t = None
                else:
                    self._recovery_start_t = None

        elevated_elapsed = (
            max(0.0, t - self._elevated_start_t)
            if (self.state == "MONITORING" and self._elevated_start_t is not None)
            else 0.0
        )
        recovery_elapsed = (
            max(0.0, t - self._recovery_start_t)
            if (self.state == "RISK" and self._recovery_start_t is not None)
            else 0.0
        )

        return ConfirmationSnapshot(
            status=self.state,
            elevated_elapsed_sec=elevated_elapsed,
            recovery_elapsed_sec=recovery_elapsed,
            confirm_duration_sec=self.confirm_duration_sec,
            recovery_duration_sec=self.recovery_duration_sec,
            entry_threshold=self.entry_threshold,
            exit_threshold=self.exit_threshold,
        )
