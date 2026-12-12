"""Excavator dig-and-load as a batched, auto-resetting vector environment.

The environment only wires parts together: a machine model (``Dynamics``),
per-machine ``MachineParams``, and the ``DigTask`` that samples scenarios,
scores steps and builds observations. It owns batching, seeding, auto-reset
and episode statistics, and nothing else.

Interface (gymnasium's vector convention): ``reset(seed)`` returns ``(obs,
info)``; ``step(action)`` returns ``(obs, reward, terminated, truncated,
info)`` as tensors of shape ``(num_envs, ...)``. Finished environments reset
in place and report their episode in ``info["final_episode"]``, their last
observation before the reset in ``info["final_obs"]`` (rows aligned with
``info["final_index"]``), and their indices in ``info["final_index"]``.
Isaac Lab's direct workflow uses the same step signature with dictionary
observations, so an Isaac Lab backend needs an adapter at this level.

Learning contract: the 60 s limit is part of the task (delivery per shift) and
the observation carries the elapsed fraction, so learners treat ``truncated``
as the end of the return (no bootstrap). See ``docs/DECISIONS.md``.

``ExcavatorDig-v1`` (config ``DigEnvConfigV1``) adds a potential-based
``shaping`` term to the reward and to ``info["reward_terms"]``. It is not
added to the episode's ``return``, which stays the task reward, so returns
compare across versions.

Two random streams: ``generator`` draws scenarios and ``plant_generator`` is
passed to ``Dynamics.step`` for plant noise, so adding noise to a model never
shifts the scenarios a seed produces. Scenarios are drawn on the CPU, so a
seed gives the same scenarios on every device; plant noise is drawn on the
environment's device and differs between devices.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from iron2field.machine.dynamics import Dynamics, NominalExcavator
from iron2field.machine.params import MachineParams
from iron2field.machine.spec import MachineSpec, SiteGeometry
from iron2field.machine.state import MachineState
from iron2field.safety.clearance import arm_clearance
from iron2field.safety.guard import ExclusionGuard, GuardParams
from iron2field.tasks.dig import (
    ACT_DIM,
    OBS_DIM,
    DigPotential,
    DigTask,
    DigTaskParams,
    Scenario,
    ShapingParams,
)


def plant_seed(seed: int) -> int:
    """Seed of the plant-noise stream, derived from the episode seed.

    Hashing keeps it apart from every scenario seed, so seed ``s`` never
    reuses the scenario stream of another seed for noise.
    """
    digest = hashlib.sha256(f"iron2field.plant:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


EPISODE_KEYS = ("delivered", "spilled", "violation_steps", "truck_contacts",
                "peak_pressure", "return", "guard_steps", "arm_violation_steps",
                "min_arm_clearance")
# ``min_arm_clearance`` is the smallest whole-arm distance to the zone's edge
# over the episode (m, negative inside), capped at this value, which is also
# what an episode without a person records.
CLEARANCE_CAP = 10.0


@dataclass(frozen=True)
class DigEnvConfig:
    """Control step, episode length, machine design, site and task."""

    dt: float = 0.05
    episode_seconds: float = 60.0
    machine: MachineSpec = field(default_factory=MachineSpec)
    site: SiteGeometry = field(default_factory=SiteGeometry)
    task: DigTaskParams = field(default_factory=DigTaskParams)


@dataclass(frozen=True)
class DigEnvConfigV1(DigEnvConfig):
    """``ExcavatorDig-v1``: the v0 configuration plus potential-based shaping.

    A separate type, so the v0 configuration and its hash stay unchanged.
    """

    shaping: ShapingParams = field(default_factory=ShapingParams)


@dataclass(frozen=True)
class DigEnvConfigV2(DigEnvConfigV1):
    """``ExcavatorDig-v2``: v1 with a machine-side exclusion guard.

    The guard (``iron2field.safety.guard``) filters every command before it
    reaches the machine, whatever sends it. A person drawn so that the
    machine's start pose has its bucket tip within ``start_clearance`` metres
    of the exclusion zone is drawn again (up to ``start_redraws`` times, then
    left out), because no controller can avoid a violation that exists at
    the first step. ``guard_steps`` in the episode results counts the steps
    the guard braked.
    """

    guard: GuardParams = field(default_factory=GuardParams)
    start_clearance: float = 1.0
    start_redraws: int = 16


@dataclass(frozen=True)
class DigEnvConfigV3(DigEnvConfigV2):
    """``ExcavatorDig-v3``: v2 with the exclusion zone applied to the whole arm.

    The guard keeps every point of the boom, stick and bucket out of the
    zone, the start-clearance redraw tests the whole arm, and a step counts
    as a violation (in the reward's safety term and in ``violation_steps``)
    when any part of the arm is inside, not only the bucket tip.
    """

    exclusion_body: str = "arm"


class ExcavatorDigEnv:
    """Batched dig-and-load environments on one torch device."""

    def __init__(self, num_envs: int, cfg: DigEnvConfig | None = None,
                 device: str | torch.device = "cpu",
                 dynamics: Dynamics | None = None,
                 params: MachineParams | None = None,
                 guard_params: MachineParams | list[MachineParams] | None = None,
                 ) -> None:
        """Build ``num_envs`` environments; call ``reset`` next.

        ``dynamics`` defaults to the nominal model and ``params`` to data-sheet
        values; pass others to train or test against a different machine.
        ``guard_params`` is the machine the guard believes it is driving; by
        default the true ``params``, which is the case its guarantee covers.
        Set it to test the guard against a plant it does not know, or pass
        several models (``safety.guard.corner_models``) for a guard that
        plans with bounds.
        """
        self.cfg = cfg or DigEnvConfig()
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_steps = round(self.cfg.episode_seconds / self.cfg.dt)
        self.observation_shape = (OBS_DIM,)
        self.action_shape = (ACT_DIM,)
        self.dynamics: Dynamics = dynamics or NominalExcavator(
            self.cfg.machine, self.cfg.site, self.device)
        self.params = params or MachineParams.nominal(self.cfg.machine, num_envs, self.device)
        self.guard_params = guard_params
        self.task = DigTask(self.cfg.task, self.cfg.machine, self.cfg.site)
        self.generator = torch.Generator()  # CPU: same scenarios on every device
        self.plant_generator = torch.Generator(device=self.device)
        self.state = MachineState.zeros(num_envs, self.cfg.machine.max_latency_steps,
                                        self.device)
        self.scenario = Scenario(
            person_present=torch.zeros(num_envs, dtype=torch.bool, device=self.device),
            person_xy=torch.zeros(num_envs, 2, device=self.device))
        self.prev_command = torch.zeros(num_envs, ACT_DIM, device=self.device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.episode = {k: torch.zeros(num_envs, device=self.device) for k in EPISODE_KEYS}
        shaping = getattr(self.cfg, "shaping", None)
        self.potential = (None if shaping is None
                          else DigPotential(shaping, self.cfg.machine, self.cfg.site))
        self.shaping_gamma = 1.0 if shaping is None else shaping.gamma
        # Training-only hook to replace start states after sampling (a start
        # curriculum); evaluation environments never set it.
        self.reset_hook: Callable[[ExcavatorDigEnv, torch.Tensor], None] | None = None
        self.phi = torch.zeros(num_envs, device=self.device)
        guard = getattr(self.cfg, "guard", None)
        self.exclusion_body = getattr(self.cfg, "exclusion_body", "tip")
        self.guard = (None if guard is None
                      else ExclusionGuard(guard, self.cfg.task, self.dynamics, self.cfg.dt,
                                          body=self.exclusion_body))

    def _reset_idx(self, idx: torch.Tensor) -> None:
        """Start new episodes in the listed environments."""
        if idx.numel() == 0:
            return
        state, scenario = self.task.sample_initial(int(idx.numel()), self.generator,
                                                   self.device)
        if self.guard is not None:
            self._clear_start(state, scenario)
        self.state.assign(idx, state)
        self.scenario.assign(idx, scenario)
        self.prev_command[idx] = 0.0
        self.step_count[idx] = 0
        if self.reset_hook is not None:
            self.reset_hook(self, idx)
        if self.potential is not None:
            self.phi[idx] = self.potential(self.state)[idx]
        for value in self.episode.values():
            value[idx] = 0.0
        self.episode["min_arm_clearance"][idx] = CLEARANCE_CAP

    def _clear_start(self, state: MachineState, scenario: Scenario) -> None:
        """Redraw people placed too close to a start pose (guarded versions only)."""
        assert self.guard is not None
        clearance = getattr(self.cfg, "start_clearance", 0.0)
        redraws = getattr(self.cfg, "start_redraws", 0)
        p = self.cfg.task
        for _ in range(redraws):
            close = self.guard.clearance(state, scenario) < clearance
            if not bool(close.any()):
                return
            n = int(close.sum())
            u = torch.rand(n, 2, generator=self.generator).to(self.device)
            angle = p.person_angle[0] + (p.person_angle[1] - p.person_angle[0]) * u[:, 0]
            radius = p.person_radius[0] + (p.person_radius[1] - p.person_radius[0]) * u[:, 1]
            scenario.person_xy[close] = torch.stack(
                (radius * torch.cos(angle), radius * torch.sin(angle)), -1)
        close = self.guard.clearance(state, scenario) < clearance
        scenario.person_present[close] = False

    def in_exclusion_zone(self, state: MachineState, scenario: Scenario) -> torch.Tensor:
        """Whether the body this version tests (tip or whole arm) is inside the zone."""
        if self.exclusion_body == "arm":
            return arm_clearance(state.q, state.swing, scenario, self.cfg.machine,
                                 self.cfg.task) < 0
        return self.task.in_exclusion_zone(state, scenario)

    def _observe(self) -> torch.Tensor:
        """Observation for the current state."""
        fraction = self.step_count.float() / self.max_steps
        return self.task.observe(self.state, self.scenario, fraction)

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset every environment; a seed makes the episode stream repeatable.

        Without a seed both random streams continue where they were.
        """
        if seed is not None:
            self.generator.manual_seed(seed)
            self.plant_generator.manual_seed(plant_seed(seed))
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._observe(), {}

    def stagger_episodes(self, generator: torch.Generator) -> torch.Tensor:
        """Spread the running episodes over the time limit; for training only.

        After ``reset`` every episode starts at step 0, and with a fixed time
        limit they would end together forever, so each on-policy batch would
        cover one slice of the shift. This sets each environment's step count
        to a random point in ``[0, max_steps)``, so its first episode is
        shorter and later resets spread out. The machine state is unchanged.
        Evaluation never calls it. Returns the new observation.
        """
        offset = torch.randint(0, self.max_steps, (self.num_envs,), generator=generator)
        self.step_count = offset.to(self.device)
        return self._observe()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                  torch.Tensor, dict[str, Any]]:
        """Advance one control step; finished environments reset in place."""
        command = action.to(self.device).clamp(-1.0, 1.0)
        braked = None
        if self.guard is not None:
            model = self.params if self.guard_params is None else self.guard_params
            command, braked = self.guard.filter(self.state, command, model, self.scenario)
        self.state, events = self.dynamics.step(self.state, command, self.params,
                                                self.cfg.dt, self.plant_generator)
        arm_gap = arm_clearance(self.state.q, self.state.swing, self.scenario,
                                self.cfg.machine, self.cfg.task)
        arm_inside = (arm_gap < 0).float()
        terms, violation = self.task.reward(
            self.state, events, command, self.prev_command, self.scenario,
            violation=arm_inside if self.exclusion_body == "arm" else None)
        reward = sum(terms.values(), torch.zeros_like(events.delivered))
        self.prev_command = command

        ep = self.episode
        ep["delivered"] += events.delivered
        ep["spilled"] += events.spilled
        ep["violation_steps"] += violation
        ep["truck_contacts"] += events.truck_contact
        ep["peak_pressure"] = torch.maximum(
            ep["peak_pressure"], self.state.pressure_fraction.clamp(max=1.2).max(dim=-1).values)
        ep["return"] += reward
        ep["arm_violation_steps"] += arm_inside
        ep["min_arm_clearance"] = torch.minimum(ep["min_arm_clearance"],
                                                arm_gap.clamp(max=CLEARANCE_CAP))
        if braked is not None:
            ep["guard_steps"] += braked.float()

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        if self.potential is not None:
            # Shaping is added after ``return``, which stays the task reward.
            phi = self.potential(self.state)
            next_phi = torch.where(truncated, torch.zeros_like(phi), phi)
            shaping = self.shaping_gamma * next_phi - self.phi
            self.phi = phi
            terms["shaping"] = shaping
            reward = reward + shaping
        terminated = torch.zeros_like(truncated)
        info: dict[str, Any] = {"reward_terms": terms, "events": events}
        done_idx = truncated.nonzero(as_tuple=False).squeeze(-1)
        if done_idx.numel():
            info["final_episode"] = {k: v[done_idx].clone() for k, v in ep.items()}
            info["final_obs"] = self._observe()[done_idx]
            info["final_index"] = done_idx
            self._reset_idx(done_idx)
        return self._observe(), reward, terminated, truncated, info
