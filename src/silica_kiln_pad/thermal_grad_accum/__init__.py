"""Kiln heat-loss gradient accumulation, norm clipping, and schedule decay."""

from .contracts import (
    AccumulatorState,
    GradStepResult,
    StaleAccumulatorError,
    ThermalGradError,
)
from .service import ThermalGradAccumService

__all__ = [
    "AccumulatorState",
    "GradStepResult",
    "StaleAccumulatorError",
    "ThermalGradAccumService",
    "ThermalGradError",
]
