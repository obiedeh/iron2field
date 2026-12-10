"""Interface, determinism and solvability checks for the dig task."""

import torch

from iron2field.envs import ACT_DIM, OBS_DIM, ExcavatorDigEnv
from iron2field.scripted import ScriptedDigger


def test_shapes_and_finite_values():
    """Reset and step return the documented shapes with finite values."""
    env = ExcavatorDigEnv(4)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (4, OBS_DIM)
    act = torch.rand(4, ACT_DIM) * 2 - 1
    obs, rew, term, trunc, info = env.step(act)
    assert obs.shape == (4, OBS_DIM) and rew.shape == (4,)
    assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
    assert set(info["reward_terms"]) == {"productivity", "safety", "machine_health",
                                         "operator_quality"}


def test_same_seed_same_rollout():
    """Two environments seeded alike produce identical rollouts."""
    torch.manual_seed(0)
    actions = torch.rand(50, 3, ACT_DIM) * 2 - 1
    out = []
    for _ in range(2):
        env = ExcavatorDigEnv(3)
        env.reset(seed=7)
        for a in actions:
            obs, *_ = env.step(a)
        out.append(obs)
    assert torch.equal(out[0], out[1])


def test_truncates_and_resets_at_episode_end():
    """Every environment truncates at max_steps and reports its episode."""
    env = ExcavatorDigEnv(2)
    env.reset(seed=0)
    zero = torch.zeros(2, ACT_DIM)
    for _ in range(env.max_steps - 1):
        _, _, _, trunc, info = env.step(zero)
        assert not trunc.any()
    _, _, _, trunc, info = env.step(zero)
    assert trunc.all()
    assert info["final_episode"]["delivered"].shape == (2,)
    assert (env.step_count == 0).all()


def test_scripted_cycle_delivers_material():
    """The task is solvable under the physics as written."""
    env = ExcavatorDigEnv(8)
    env.reset(seed=0)
    ctl = ScriptedDigger(env)
    final = None
    for _ in range(env.max_steps):
        _, _, _, _, info = env.step(ctl.act())
        final = info.get("final_episode", final)
    assert final is not None
    assert (final["delivered"] > 1.0).all()
    assert (final["spilled"] < 0.1 * final["delivered"]).all()
