"""Bucket and soil interaction: cutting resistance and bucket fill.

Cutting resistance uses the fundamental earthmoving equation (Reece, 1964,
"The fundamental equation of earth-moving mechanics"; McKyes, 1985, *Soil
Cutting and Tillage*), without its adhesion term:

    F = w * (gamma * g * d^2 * N_gamma + c * d * N_c + q * d * N_q)

for tool width ``w``, cutting depth ``d``, soil unit weight ``gamma * g``,
cohesion ``c`` and surcharge ``q``. The N factors depend on rake angle and
soil friction; here they are fixed constants per soil, not computed from a
failure-wedge solution, and that is a stated simplification. The environment
applies the force against the tip's intended motion, only while the tip is
below the ground.

Fill grows with the area the tip sweeps below ground (depth times the
distance travelled toward the cavity opening, times width) until the bucket
is full. Motion along the teeth or sideways does not fill the bucket.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from iron2field.physics.kinematics import GRAVITY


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


def scoop_speed(tip_velocity: torch.Tensor, bucket_angle: torch.Tensor) -> torch.Tensor:
    """Tip speed toward the bucket cavity opening, zero when moving away.

    ``tip_velocity`` is (..., 2) in the boom plane (radial, height). For a
    backhoe bucket whose teeth point along ``bucket_angle``, the cavity opens
    toward ``bucket_angle - pi/2``.
    """
    cavity = torch.stack((torch.sin(bucket_angle), -torch.cos(bucket_angle)), -1)
    return (tip_velocity * cavity).sum(dim=-1).clamp(min=0.0)
