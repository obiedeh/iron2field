"""Tasks: scenarios, reward terms and observations, independent of the machine model."""

from iron2field.tasks.dig import (
    ACT_DIM,
    OBS_DIM,
    OBS_LAYOUT,
    DigPotential,
    DigTask,
    DigTaskParams,
    Scenario,
    ShapingParams,
)

__all__ = ["ACT_DIM", "OBS_DIM", "OBS_LAYOUT", "DigPotential", "DigTask", "DigTaskParams",
           "Scenario", "ShapingParams"]
