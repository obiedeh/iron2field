"""A scripted dig-and-load cycle: the task's solvability check and baseline.

A per-environment state machine sets joint and swing targets, and a
proportional law turns target errors into spool commands. It is not tuned
for productivity; it exists to show the task can be completed under the
physics as written, and later as the classical reference the learned
policies are scored against.
"""

from __future__ import annotations

import torch

from iron2field.envs.excavator_dig import ExcavatorDigEnv

# Phases: 0 reach into the trench, 1 drag, 2 curl, 3 lift, 4 swing to truck,
# 5 dump, 6 swing back.
REACH, DRAG, CURL, LIFT, SWING_OUT, DUMP, SWING_BACK = range(7)


class ScriptedDigger:
    """Vectorized state machine for ``ExcavatorDigEnv``."""

    def __init__(self, env: ExcavatorDigEnv, gain: float = 4.0) -> None:
        """Bind to an environment; phases start at REACH."""
        self.env = env
        self.gain = gain
        self.phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset_idx(self, idx: torch.Tensor) -> None:
        """Restart the cycle for environments that were reset."""
        self.phase[idx] = REACH

    def act(self) -> torch.Tensor:
        """Return spool commands for the current state and advance phases."""
        env, cfg = self.env, self.env.cfg
        q, swing, fill = env.q, env._wrap(env.swing), env.fill
        _, height, _ = env.tip_world()
        n = env.num_envs
        target = q.clone()
        swing_target = swing.clone()
        p = self.phase
        full = fill >= 0.9 * cfg.bucket_capacity

        def at(values, tol=0.08):
            """Return True where joints are within ``tol`` of the given targets."""
            return ((q - q.new_tensor(values)).abs() < tol).all(dim=-1)

        reach = (0.15, -1.1, -0.9)
        lift = (0.95, -1.3, -2.2)
        # Transitions.
        p = torch.where((p == REACH) & at(reach) & (swing.abs() < 0.05), DRAG, p)
        p = torch.where((p == DRAG) & (full | (q[:, 1] < -2.45)), CURL, p)
        p = torch.where((p == CURL) & (q[:, 2] < -2.1), LIFT, p)
        p = torch.where((p == LIFT) & (height > cfg.truck_height + 1.5), SWING_OUT, p)
        p = torch.where((p == SWING_OUT) & ((swing - cfg.truck_angle).abs() < 0.05), DUMP, p)
        p = torch.where((p == DUMP) & (fill < 0.02), SWING_BACK, p)
        p = torch.where((p == SWING_BACK) & (swing.abs() < 0.1), REACH, p)
        self.phase = p

        def set_rows(mask, values):
            """Set joint targets on rows in ``mask``."""
            target[mask] = q.new_tensor(values)

        set_rows(p == REACH, reach)
        # Drag: pull the stick in while lowering the boom so the tip stays
        # in the ground; pulling the stick in also curls the bucket toward the
        # machine, then the bucket closes fully before the lift.
        drag = p == DRAG
        target[drag] = torch.stack((torch.full((n,), -0.15, device=q.device),
                                    torch.full((n,), -2.6, device=q.device),
                                    torch.full((n,), -0.6, device=q.device)), -1)[drag]
        curl = p == CURL
        target[curl, 2] = -2.3
        set_rows(p == LIFT, lift)
        set_rows(p == SWING_OUT, lift)
        dump = p == DUMP
        target[dump] = q.new_tensor((0.95, -1.3, 0.6))
        set_rows(p == SWING_BACK, lift)
        swing_target = torch.where((p == SWING_OUT) | (p == DUMP),
                                   torch.full_like(swing, cfg.truck_angle),
                                   torch.where(p == LIFT, swing, torch.zeros_like(swing)))
        # Signed moment arms: a positive spool command moves a joint in the
        # direction of its arm's sign.
        joint_cmd = (self.gain * (target - q) * torch.sign(env._arms[:3])).clamp(-1, 1)
        swing_cmd = (self.gain * (swing_target - swing)).clamp(-1, 1)
        return torch.cat((joint_cmd, swing_cmd.unsqueeze(-1)), dim=-1)
