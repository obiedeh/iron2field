"""Bucket and soil interaction: cutting resistance and bucket fill.

Cutting resistance uses the fundamental earthmoving equation (Reece, "The
fundamental equation of earth-moving mechanics", Proc. Inst. Mech. Eng. 179,
1964; McKyes, *Soil Cutting and Tillage*, 1985):

    F = w * (gamma * g * d^2 * N_gamma + c * d * N_c + q * d * N_q)

for tool width ``w``, cutting depth ``d``, soil unit weight ``gamma * g``,
cohesion ``c`` and surcharge ``q``. The N factors depend on rake angle and
soil friction; here they are fixed constants per soil, not computed from a
failure-wedge solution, and that is a stated simplification. The force acts
against the tip's velocity and only while the tip is below the ground.

Fill grows with the area the tip sweeps below ground (depth times distance
travelled, times width) until the bucket is full.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from iron2field.kinematics import GRAVITY


@dataclass(frozen=True)
class SoilParams:
    """Soil density (kg/m^3), cohesion (Pa) and fixed N factors."""

    density: float = 1800.0
    cohesion: float = 10e3
    n_gamma: float = 1.0
    n_cohesion: float = 2.0
    n_surcharge: float = 1.0
    surcharge: float = 0.0


def cutting_force(depth: torch.Tensor, width: float, density: torch.Tensor,
                  cohesion: torch.Tensor, soil: SoilParams) -> torch.Tensor:
    """Magnitude of cutting resistance (N); zero at or above the ground."""
    d = depth.clamp(min=0.0)
    return width * (
        density * GRAVITY * d**2 * soil.n_gamma
        + cohesion * d * soil.n_cohesion
        + soil.surcharge * d * soil.n_surcharge
    )


def fill_rate(depth: torch.Tensor, tip_speed: torch.Tensor,
              width: float) -> torch.Tensor:
    """Volume per second swept into the bucket (m^3/s) while below ground."""
    return width * depth.clamp(min=0.0) * tip_speed
