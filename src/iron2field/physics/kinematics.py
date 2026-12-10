"""Planar boom, stick and bucket kinematics with a swing axis, batched.

Joint angles: ``q[..., 0]`` boom angle from horizontal, ``q[..., 1]`` stick
angle relative to the boom, ``q[..., 2]`` bucket angle relative to the stick,
all in radians, counterclockwise positive in the boom plane (radial outward,
height up). The swing angle rotates that plane about the vertical axis and is
handled by the environment.

Gravity loads use point masses at link midpoints (bucket and its contents at
the bucket midpoint). A positive joint torque raises the link outboard of the
joint, so gravity on an outward-reaching arm opposes positive motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

GRAVITY = 9.81


@dataclass(frozen=True)
class ArmGeometry:
    """Link lengths (m), boom pivot position (m) and link masses (kg)."""

    boom_length: float = 5.7
    stick_length: float = 2.9
    bucket_length: float = 1.5
    pivot_radius: float = 0.5
    pivot_height: float = 2.0
    boom_mass: float = 1800.0
    stick_mass: float = 900.0
    bucket_mass: float = 700.0


def _lengths(geom: ArmGeometry, like: torch.Tensor) -> torch.Tensor:
    """Return the three link lengths as a tensor on the device of ``like``."""
    return like.new_tensor([geom.boom_length, geom.stick_length, geom.bucket_length])


def joint_points(q: torch.Tensor, geom: ArmGeometry) -> torch.Tensor:
    """Return (..., 4, 2) points: boom pivot, stick pivot, bucket pivot, tip."""
    absolute = torch.cumsum(q, dim=-1)
    lengths = _lengths(geom, q)
    steps = torch.stack(
        (lengths * torch.cos(absolute), lengths * torch.sin(absolute)), dim=-1
    )
    base = q.new_tensor([geom.pivot_radius, geom.pivot_height]).expand(
        *q.shape[:-1], 1, 2
    )
    return torch.cat((base, base + torch.cumsum(steps, dim=-2)), dim=-2)


def tip_jacobian(q: torch.Tensor, geom: ArmGeometry) -> torch.Tensor:
    """Return d(tip radial, tip height)/dq with shape (..., 2, 3)."""
    points = joint_points(q, geom)
    tip = points[..., 3, :]
    lever = tip.unsqueeze(-2) - points[..., :3, :]
    # Rotation about joint i moves the tip by omega x (tip - joint_i).
    return torch.stack((-lever[..., 1], lever[..., 0]), dim=-2)


def gravity_torque(q: torch.Tensor, geom: ArmGeometry,
                   payload_mass: torch.Tensor) -> torch.Tensor:
    """Torque each joint must supply to hold the arm, (..., 3).

    Positive values oppose positive joint motion. ``payload_mass`` (...,) is
    the material in the bucket, placed at the bucket midpoint.
    """
    points = joint_points(q, geom)
    mids = 0.5 * (points[..., :3, :] + points[..., 1:, :])
    masses = torch.stack(
        (
            torch.full_like(payload_mass, geom.boom_mass),
            torch.full_like(payload_mass, geom.stick_mass),
            geom.bucket_mass + payload_mass,
        ),
        dim=-1,
    )
    torques = []
    for joint in range(3):
        arm = mids[..., joint:, 0] - points[..., joint, 0].unsqueeze(-1)
        torques.append(GRAVITY * (masses[..., joint:] * arm).sum(dim=-1))
    return torch.stack(torques, dim=-1)
