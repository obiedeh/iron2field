"""The Dynamics contract: purity, batching, delay line and state helpers."""

import dataclasses

import torch

from iron2field.machine import MachineParams, MachineSpec, MachineState, NominalExcavator
from iron2field.machine.spec import SiteGeometry
from iron2field.tasks import OBS_DIM, OBS_LAYOUT
from iron2field.tasks.dig import obs_slice


def _state(n, latency=0):
    """Return a batch of machines in a carry pose."""
    state = MachineState.zeros(n, latency)
    state.q[:] = torch.tensor([0.8, -1.4, -2.0])
    return state


def test_step_does_not_modify_its_input():
    """A planner can roll forward from a state without changing it."""
    spec = MachineSpec()
    model = NominalExcavator(spec, SiteGeometry())
    state = _state(3)
    before = state.clone()
    model.step(state, torch.ones(3, 4), MachineParams.nominal(spec, 3), 0.05)
    for f in dataclasses.fields(state):
        assert torch.equal(getattr(state, f.name), getattr(before, f.name))


def test_repeated_batch_matches_single_rollouts():
    """Sampling-style batches (repeat_interleave) give the same rows as one machine."""
    spec = MachineSpec()
    model = NominalExcavator(spec, SiteGeometry())
    params = MachineParams.nominal(spec, 1)
    state = _state(1)
    cmd = torch.tensor([[0.3, -0.5, 0.8, 0.2]])
    single, _ = model.step(state, cmd, params, 0.05)
    batch, _ = model.step(state.repeat(5), cmd.repeat(5, 1), params.repeat(5), 0.05)
    assert torch.allclose(batch.q, single.q.expand(5, -1))


def test_latency_delays_the_command_by_whole_steps():
    """With two steps of latency the valve sees each command two steps late."""
    spec = MachineSpec(max_latency_steps=3)
    model = NominalExcavator(spec, SiteGeometry())
    params = MachineParams.nominal(spec, 1)
    params.latency_steps[:] = 2
    state = _state(1, latency=3)
    pulse = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    zero = torch.zeros(1, 4)
    seen = []
    for cmd in (pulse, zero, zero, zero):
        applied, _ = model.delayed_command(state, cmd, params)
        state, _ = model.step(state, cmd, params, 0.05)
        seen.append(applied[0, 0].item())
    assert seen == [0.0, 0.0, 1.0, 0.0]


def test_zero_latency_applies_the_command_now():
    """The default delay line passes the command straight through."""
    spec = MachineSpec()
    model = NominalExcavator(spec, SiteGeometry())
    cmd = torch.tensor([[0.4, -0.2, 0.1, 0.9]])
    applied, _ = model.delayed_command(_state(1), cmd, MachineParams.nominal(spec, 1))
    assert torch.equal(applied, cmd)


def test_observation_layout_is_consistent():
    """The named layout covers every observation column exactly once."""
    assert sum(width for _, width in OBS_LAYOUT) == OBS_DIM
    assert obs_slice("q") == slice(0, 3)
    assert obs_slice("time_fraction").stop == OBS_DIM
