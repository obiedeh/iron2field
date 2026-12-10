"""A scripted dig-and-load cycle: the solvability check and first classical reference.

A per-environment state machine sets joint and swing targets from the
observation, and a proportional law turns target errors into spool commands.
It reads only the observation and the machine's design data (the sign of each
cylinder's moment arm), never the simulator's internal state. It is not tuned
for productivity and it ignores the person, so it is not a safety baseline.
"""

from __future__ import annotations

import torch

from iron2field.machine.spec import MachineSpec, SiteGeometry
from iron2field.tasks.dig import obs_slice

# Phases: 0 reach into the trench, 1 drag, 2 curl, 3 lift, 4 swing to truck,
# 5 dump, 6 swing back.
REACH, DRAG, CURL, LIFT, SWING_OUT, DUMP, SWING_BACK = range(7)

_Q = obs_slice("q")
_SWING = obs_slice("swing_sin_cos")
_FILL = obs_slice("fill_fraction")
_HEIGHT = obs_slice("tip_height_over_5")


class ScriptedDigger:
    """Vectorized state machine for the dig-and-load task."""

    def __init__(self, num_envs: int, spec: MachineSpec, site: SiteGeometry,
                 device: torch.device | str = "cpu", gain: float = 4.0) -> None:
        """Start every environment at REACH."""
        self.spec = spec
        self.site = site
        self.gain = gain
        self.arm_sign = torch.sign(torch.tensor(spec.moment_arms[:3], device=device))
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Restart the cycle for environments that were reset."""
        self.phase[idx] = REACH

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Return spool commands for the observation and advance phases."""
        site = self.site
        q = obs[:, _Q]
        swing = torch.atan2(obs[:, _SWING][:, 0], obs[:, _SWING][:, 1])
        fill = obs[:, _FILL][:, 0] * self.spec.bucket_capacity
        height = obs[:, _HEIGHT][:, 0] * 5.0
        n = obs.shape[0]
        target = q.clone()
        p = self.phase
        full = fill >= 0.9 * self.spec.bucket_capacity

        def at(values: tuple[float, float, float], tol: float = 0.08) -> torch.Tensor:
            """Return True where joints are within ``tol`` of the given targets."""
            return ((q - q.new_tensor(values)).abs() < tol).all(dim=-1)

        reach = (0.15, -1.1, -0.9)
        lift = (0.95, -1.3, -2.2)
        p = torch.where((p == REACH) & at(reach) & (swing.abs() < 0.05), DRAG, p)
        p = torch.where((p == DRAG) & (full | (q[:, 1] < -2.45)), CURL, p)
        p = torch.where((p == CURL) & (q[:, 2] < -2.1), LIFT, p)
        p = torch.where((p == LIFT) & (height > site.truck_height + 1.5), SWING_OUT, p)
        p = torch.where((p == SWING_OUT) & ((swing - site.truck_angle).abs() < 0.05), DUMP, p)
        p = torch.where((p == DUMP) & (fill < 0.02), SWING_BACK, p)
        p = torch.where((p == SWING_BACK) & (swing.abs() < 0.1), REACH, p)
        self.phase = p

        target[p == REACH] = q.new_tensor(reach)
        # Drag: pull the stick in while lowering the boom so the tip stays
        # in the ground; pulling the stick in also curls the bucket toward the
        # machine, then the bucket closes fully before the lift.
        drag = p == DRAG
        target[drag] = torch.stack((torch.full((n,), -0.15, device=q.device),
                                    torch.full((n,), -2.6, device=q.device),
                                    torch.full((n,), -0.6, device=q.device)), -1)[drag]
        target[p == CURL, 2] = -2.3
        for phase in (LIFT, SWING_OUT, SWING_BACK):
            target[p == phase] = q.new_tensor(lift)
        target[p == DUMP] = q.new_tensor((0.95, -1.3, 0.6))
        swing_target = torch.where((p == SWING_OUT) | (p == DUMP),
                                   torch.full_like(swing, site.truck_angle),
                                   torch.where(p == LIFT, swing, torch.zeros_like(swing)))
        # Signed moment arms: a positive spool command moves a joint in the
        # direction of its arm's sign.
        joint_cmd = (self.gain * (target - q) * self.arm_sign).clamp(-1, 1)
        swing_cmd = (self.gain * (swing_target - swing)).clamp(-1, 1)
        return torch.cat((joint_cmd, swing_cmd.unsqueeze(-1)), dim=-1)
