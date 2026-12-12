"""Distance from the machine to a person's exclusion zone.

The zone is everything within ``exclusion_radius`` of a standing person: a
vertical segment from the ground to ``person_height`` above the person's
position. Distance from a point at height ``h`` and horizontal gap ``g`` is
``sqrt(g**2 + max(h - person_height, 0)**2)``, the test the dig task applies
to the bucket tip.

``arm_clearance`` applies the same test along the boom, stick and bucket,
each sampled at ``samples`` evenly spaced points including both ends. Between
two samples a link point is at most half the spacing from the nearest sample,
so a sampled clearance overstates the true clearance by at most
``sample_error`` (half the longest link's spacing). The arm is treated as a
line; its width is not modelled.
"""

from __future__ import annotations

import torch

from iron2field.machine.spec import MachineSpec
from iron2field.physics.kinematics import joint_points
from iron2field.tasks.dig import DigTaskParams, Scenario

LINKS = ("boom", "stick", "bucket")
ARM_SAMPLES = 41


def sample_error(spec: MachineSpec, samples: int = ARM_SAMPLES) -> float:
    """Largest amount a sampled clearance can overstate the true one (m)."""
    g = spec.geometry
    return 0.5 * max(g.boom_length, g.stick_length, g.bucket_length) / (samples - 1)


def link_clearance(q: torch.Tensor, swing: torch.Tensor, scenario: Scenario,
                   spec: MachineSpec, task: DigTaskParams,
                   samples: int = ARM_SAMPLES) -> torch.Tensor:
    """Per-link distance to the zone's edge (m), shape (n, 3); +inf with no person.

    Negative means that link is inside the zone. Column order is ``LINKS``.
    """
    points = joint_points(q, spec.geometry)                       # (n, 4, 2)
    start, end = points[:, :3], points[:, 1:]
    s = torch.linspace(0.0, 1.0, samples, device=q.device).view(1, 1, samples, 1)
    along = start.unsqueeze(2) + (end - start).unsqueeze(2) * s    # (n, 3, K, 2)
    radial, height = along[..., 0], along[..., 1]
    cos, sin = torch.cos(swing).view(-1, 1, 1), torch.sin(swing).view(-1, 1, 1)
    px = scenario.person_xy[:, 0].view(-1, 1, 1)
    py = scenario.person_xy[:, 1].view(-1, 1, 1)
    gap = torch.sqrt((radial * cos - px) ** 2 + (radial * sin - py) ** 2)
    vertical = (height - task.person_height).clamp(min=0.0)
    distance = (torch.sqrt(gap**2 + vertical**2) - task.exclusion_radius).amin(dim=-1)
    return torch.where(scenario.person_present.view(-1, 1), distance,
                       torch.full_like(distance, float("inf")))


def arm_clearance(q: torch.Tensor, swing: torch.Tensor, scenario: Scenario,
                  spec: MachineSpec, task: DigTaskParams,
                  samples: int = ARM_SAMPLES) -> torch.Tensor:
    """Distance from the nearest point of the arm to the zone's edge (m), shape (n,)."""
    return link_clearance(q, swing, scenario, spec, task, samples).amin(dim=-1)
