"""Analytic checks on the hydraulic, kinematic and soil models."""

import math

import torch

from iron2field.physics.hydraulics import (
    CylinderParams,
    apply_deadband,
    cylinder_velocity,
    spool_step,
)
from iron2field.physics.kinematics import ArmGeometry, gravity_torque, joint_points, tip_jacobian
from iron2field.physics.soil import SoilParams, cutting_force, fill_rate

CYL = CylinderParams(cap_area=0.02, rod_area=0.012, supply_pressure=30e6,
                     no_load_speed=0.3, max_flow=1.0)


def _velocity(spool, force, cyl=CYL):
    """Single-cylinder helper around the batched function."""
    def t(value):
        """One-element float64 tensor."""
        return torch.tensor([value], dtype=torch.float64)

    v, frac = cylinder_velocity(t(spool), t(force), t(cyl.cap_area), t(cyl.rod_area),
                                t(cyl.valve_gain), t(cyl.supply_pressure), t(cyl.max_flow))
    return v.item(), frac.item()


def test_no_load_speed_at_full_opening():
    """Full opening at zero load extends at the specified no-load speed."""
    v, _ = _velocity(1.0, 0.0)
    assert math.isclose(v, 0.3, rel_tol=1e-9)


def test_speed_follows_square_root_of_pressure_margin():
    """A load using three quarters of supply pressure halves the speed."""
    force = 0.75 * CYL.supply_pressure * CYL.cap_area
    v, frac = _velocity(1.0, force)
    assert math.isclose(v, 0.15, rel_tol=1e-9)
    assert math.isclose(frac, 0.75, rel_tol=1e-9)


def test_stall_at_relief():
    """An opposing load at or above relief pressure stops the cylinder."""
    force = 1.2 * CYL.supply_pressure * CYL.cap_area
    v, frac = _velocity(1.0, force)
    assert v == 0.0
    assert frac > 1.0


def test_retraction_uses_rod_area_and_is_aided_by_load():
    """A load that opposes extension speeds retraction, on the rod-side area."""
    free, _ = _velocity(-1.0, 0.0)
    expected = -CYL.valve_gain * math.sqrt(CYL.supply_pressure) / CYL.rod_area
    assert math.isclose(free, expected, rel_tol=1e-9)
    aided, frac = _velocity(-1.0, 0.5 * CYL.supply_pressure * CYL.rod_area)
    assert aided < free
    assert frac == 0.0


def test_pump_flow_caps_speed():
    """Flow above the pump limit is cut to the limit."""
    capped = CylinderParams(cap_area=0.02, rod_area=0.012, no_load_speed=0.3, max_flow=0.003)
    v, _ = _velocity(1.0, 0.0, capped)
    assert math.isclose(v, 0.003 / 0.02, rel_tol=1e-9)


def test_deadband_and_rescale():
    """Small commands do nothing; a full command still opens fully."""
    db = torch.tensor([0.1, 0.1, 0.1, 0.1])
    out = apply_deadband(torch.tensor([0.05, -0.1, 1.0, -0.55]), db)
    assert out[0] == 0 and out[1] == 0
    assert math.isclose(out[2].item(), 1.0, rel_tol=1e-6)
    assert math.isclose(out[3].item(), -0.5, rel_tol=1e-6)


def test_spool_lag_reaches_63_percent_at_tau():
    """The first-order lag covers 1 - 1/e of a step after one time constant."""
    tau = torch.tensor([0.1])
    x = torch.zeros(1)
    for _ in range(100):
        x = spool_step(x, torch.ones(1), tau, 0.001)
    assert math.isclose(x.item(), 1 - math.exp(-1), rel_tol=1e-6)


def test_tip_position_closed_form():
    """Straight-out arm: tip radius is pivot plus all link lengths."""
    g = ArmGeometry()
    pts = joint_points(torch.zeros(1, 3, dtype=torch.float64), g)
    tip = pts[0, 3]
    assert math.isclose(tip[0].item(), g.pivot_radius + g.boom_length + g.stick_length
                        + g.bucket_length, rel_tol=1e-12)
    assert math.isclose(tip[1].item(), g.pivot_height, rel_tol=1e-12)


def test_jacobian_matches_finite_difference():
    """The analytic tip Jacobian agrees with central differences."""
    g = ArmGeometry()
    q = torch.tensor([[0.4, -1.3, -0.7]], dtype=torch.float64)
    jac = tip_jacobian(q, g)[0]
    eps = 1e-6
    for j in range(3):
        dq = torch.zeros_like(q)
        dq[0, j] = eps
        num = (joint_points(q + dq, g)[0, 3] - joint_points(q - dq, g)[0, 3]) / (2 * eps)
        assert torch.allclose(jac[:, j], num, atol=1e-6)


def test_gravity_torque_horizontal_arm():
    """Arm straight out: boom torque is the sum of mass times midpoint lever."""
    g = ArmGeometry()
    q = torch.zeros(1, 3, dtype=torch.float64)
    tau = gravity_torque(q, g, torch.zeros(1, dtype=torch.float64))[0]
    b, s, k = g.boom_length, g.stick_length, g.bucket_length
    expected = 9.81 * (g.boom_mass * b / 2 + g.stick_mass * (b + s / 2)
                       + g.bucket_mass * (b + s + k / 2))
    assert math.isclose(tau[0].item(), expected, rel_tol=1e-12)
    assert tau[2].item() > 0


def test_gravity_torque_vanishes_when_link_hangs_vertical():
    """A bucket hanging straight down has no gravity lever about its pivot."""
    q = torch.tensor([[0.0, -math.pi / 2, 0.0]], dtype=torch.float64)
    tau = gravity_torque(q, ArmGeometry(), torch.zeros(1, dtype=torch.float64))[0]
    assert abs(tau[2].item()) < 1e-9


def test_cutting_force_formula_and_ground():
    """Zero above ground; the earthmoving equation below it."""
    soil = SoilParams(density=1800.0, cohesion=10e3, n_gamma=1.0, n_cohesion=2.0)
    depth = torch.tensor([-0.2, 0.5])
    f = cutting_force(depth, 1.0, torch.tensor(1800.0), torch.tensor(10e3), soil)
    assert f[0] == 0
    expected = 1800 * 9.81 * 0.25 * 1.0 + 10e3 * 0.5 * 2.0
    assert math.isclose(f[1].item(), expected, rel_tol=1e-6)


def test_fill_rate_is_swept_area():
    """Fill rate is width times depth times tip speed, zero above ground."""
    out = fill_rate(torch.tensor([0.4, -0.1]), torch.tensor([2.0, 2.0]), 1.0)
    assert math.isclose(out[0].item(), 0.8, rel_tol=1e-6)
    assert out[1] == 0


def test_scoop_speed_counts_only_motion_into_the_cavity():
    """Teeth pointing down: dragging toward the machine fills, plunging does not."""
    from iron2field.physics.soil import scoop_speed

    angle = torch.tensor([-math.pi / 2] * 3)
    velocity = torch.tensor([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
    out = scoop_speed(velocity, angle)
    assert math.isclose(out[0].item(), 1.0, abs_tol=1e-6)
    assert abs(out[1].item()) < 1e-6
    assert out[2].item() == 0.0
