"""Render one replayed episode in Isaac Sim (RTX) with a stand-in machine.

Runs inside Isaac Sim's Python, not the iron2field environment:

    ~/.venv/isaacsim5/bin/python tools/render/render_isaac.py \
        --scene scene.json --out frames/ --start 960 --steps 200

``scene.json`` comes from ``iron2field scene``: world-frame joint positions
for every control step, computed with the environment's own kinematics, so
the rendered arm is where the simulated arm was. The machine is built from
boxes at the simulator's link lengths (a stand-in until a licensed model is
rigged to the same joints); the person is a capsule; the exclusion zone is
drawn as a ring on the ground that turns amber when any part of the arm is
within ``--warn`` metres of it and red on steps where the guard braked.

Frames are written as PNG, one per control step; encode them with
``tools/render/encode.sh``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--scene", required=True, help="JSON from `iron2field scene`")
parser.add_argument("--out", required=True, help="directory for PNG frames")
parser.add_argument("--start", type=int, default=0, help="first control step")
parser.add_argument("--steps", type=int, default=200, help="control steps to render")
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--subframes", type=int, default=8, help="RTX subframes per frame")
parser.add_argument("--camera", default="three_quarter",
                    choices=("three_quarter", "operator", "top"))
parser.add_argument("--warn", type=float, default=0.5,
                    help="arm clearance (m) below which the zone ring turns amber")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting",
                     "width": args.width, "height": args.height})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

scene = json.loads(Path(args.scene).read_text())
joints = np.asarray(scene["joints"], dtype=float)          # (T, 4, 3)
swing = np.asarray(scene["swing"], dtype=float)
fill = np.asarray(scene["fill"], dtype=float)
clearance = scene["clearance"]
guard = scene["guard_braked"]
site, task = scene["site"], scene["task"]
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

COLORS = {
    "ground": (0.42, 0.36, 0.29), "pit": (0.25, 0.20, 0.16), "house": (0.18, 0.40, 0.60),
    "track": (0.12, 0.12, 0.13), "arm": (0.85, 0.86, 0.88), "bucket": (0.30, 0.31, 0.33),
    "soil": (0.36, 0.27, 0.18), "truck": (0.80, 0.80, 0.78), "tyre": (0.08, 0.08, 0.08),
    "person": (1.00, 0.45, 0.05), "glass": (0.15, 0.20, 0.25),
    "zone_ok": (0.10, 0.75, 0.35), "zone_warn": (0.95, 0.66, 0.0), "zone_brake": (0.75, 0.02, 0.02),
}
_materials: dict[str, UsdShade.Material] = {}


def material(name: str, emissive: bool = False) -> UsdShade.Material:
    """Return a UsdPreviewSurface material of one of ``COLORS``."""
    key = name + ("_e" if emissive else "")
    if key in _materials:
        return _materials[key]
    path = f"/World/Looks/{key}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    color = Gf.Vec3f(*COLORS[name])
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    if emissive:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * 1.2)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    _materials[key] = mat
    return mat


def bind(prim: UsdGeom.Gprim, name: str, emissive: bool = False) -> None:
    """Bind a colour material to a prim."""
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material(name, emissive))


def box(path: str, center: tuple[float, float, float], size: tuple[float, float, float],
        color: str) -> UsdGeom.Cube:
    """Define an axis-aligned box in the frame of ``path``'s parent."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(cube)
    api.SetTranslate(Gf.Vec3d(*center))
    api.SetScale(Gf.Vec3f(*size))
    bind(cube, color)
    return cube


def frame(path: str) -> UsdGeom.Xform:
    """Define a transform that is set as a full matrix each frame."""
    xf = UsdGeom.Xform.Define(stage, path)
    xf.MakeMatrixXform()
    return xf


def set_matrix(xf: UsdGeom.Xform, x_axis: np.ndarray, y_axis: np.ndarray,
               origin: np.ndarray) -> None:
    """Place a frame: local x along ``x_axis``, local y along ``y_axis``."""
    z_axis = np.cross(x_axis, y_axis)
    m = Gf.Matrix4d(*x_axis, 0.0, *y_axis, 0.0, *z_axis, 0.0, *origin, 1.0)
    xf.GetOrderedXformOps()[0].Set(m)


# --- site ------------------------------------------------------------------
dig = joints[:, 3][joints[:, 3, 2] < 0.0]
r = np.hypot(dig[:, 0], dig[:, 1]) if len(dig) else np.array([6.0, 9.0])
pit_r0, pit_r1 = float(r.min()) - 0.6, float(r.max()) + 0.6
pit_half = pit_r1 * math.sin(site["dig_half_angle"]) + 0.6
depth = max(1.5, -float(joints[:, 3, 2].min()) + 0.3)
SPAN = 40.0
# Ground as four slabs around an open pit, so the bucket really goes down.
slab = 0.5
box("/World/Ground/back", ((pit_r0 - SPAN) / 2, 0, -slab / 2), (SPAN + pit_r0, 2 * SPAN, slab),
    "ground")
box("/World/Ground/front", ((pit_r1 + SPAN) / 2, 0, -slab / 2), (SPAN - pit_r1, 2 * SPAN, slab),
    "ground")
for side, sign in (("left", 1), ("right", -1)):
    box(f"/World/Ground/{side}", ((pit_r0 + pit_r1) / 2, sign * (pit_half + SPAN) / 2, -slab / 2),
        (pit_r1 - pit_r0, SPAN - pit_half, slab), "ground")
box("/World/Ground/pit_floor", ((pit_r0 + pit_r1) / 2, 0, -depth - 0.05),
    (pit_r1 - pit_r0, 2 * pit_half, 0.1), "pit")
for side, sign in (("pit_left", 1), ("pit_right", -1)):
    box(f"/World/Ground/{side}", ((pit_r0 + pit_r1) / 2, sign * pit_half, -depth / 2),
        (pit_r1 - pit_r0, 0.1, depth), "pit")
box("/World/Ground/pit_back", (pit_r0, 0, -depth / 2), (0.1, 2 * pit_half, depth), "pit")
box("/World/Ground/pit_front", (pit_r1, 0, -depth / 2), (0.1, 2 * pit_half, depth), "pit")

# Truck at its angle and radius: bed walls, cab, wheels.
ta = site["truck_angle"]
t_r0, t_r1 = site["truck_radius"]
t_h = site["truck_height"]
bed_w = 2 * (0.5 * (t_r0 + t_r1)) * math.sin(site["truck_half_angle"])
truck = frame("/World/Truck")
along = np.array([math.cos(ta), math.sin(ta), 0.0])
across = np.array([-math.sin(ta), math.cos(ta), 0.0])
set_matrix(truck, along, across, np.zeros(3))
L = t_r1 - t_r0
box("/World/Truck/bed_floor", ((t_r0 + t_r1) / 2, 0, t_h - 1.0), (L, bed_w, 0.15), "truck")
for name, y in (("bed_l", bed_w / 2), ("bed_r", -bed_w / 2)):
    box(f"/World/Truck/{name}", ((t_r0 + t_r1) / 2, y, t_h - 0.5), (L, 0.1, 1.0), "truck")
box("/World/Truck/bed_head", (t_r1, 0, t_h - 0.4), (0.12, bed_w, 1.2), "truck")
box("/World/Truck/bed_tail", (t_r0, 0, t_h - 0.6), (0.1, bed_w, 0.8), "truck")
box("/World/Truck/chassis", ((t_r0 + t_r1 + 2.6) / 2, 0, 1.0), (L + 2.6, bed_w * 0.9, 0.5), "track")
box("/World/Truck/cab", (t_r1 + 1.3, 0, 2.2), (2.0, bed_w, 1.9), "truck")
box("/World/Truck/cab_glass", (t_r1 + 2.31, 0, 2.6), (0.02, bed_w * 0.85, 0.8), "glass")
for i, x in enumerate((t_r0 + 0.6, t_r0 + 1.9, t_r1 + 1.6)):
    for side, y in (("l", bed_w / 2), ("r", -bed_w / 2)):
        tyre = UsdGeom.Cylinder.Define(stage, f"/World/Truck/tyre_{i}{side}")
        tyre.CreateRadiusAttr(0.55)
        tyre.CreateHeightAttr(0.45)
        tyre.CreateAxisAttr("Y")
        UsdGeom.XformCommonAPI(tyre).SetTranslate(Gf.Vec3d(x, y, 0.55))
        bind(tyre, "tyre")

# Person and exclusion zone (radius around a standing person).
person = scene["person"]
zone_rings: dict[str, UsdGeom.Imageable] = {}
if person["present"]:
    px, py = person["xy"]
    body = UsdGeom.Capsule.Define(stage, "/World/Person/body")
    body.CreateRadiusAttr(0.25)
    body.CreateHeightAttr(task["person_height"] - 0.5)
    body.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(px, py, task["person_height"] / 2))
    bind(body, "person")
    for state in ("zone_ok", "zone_warn", "zone_brake"):
        ring = UsdGeom.Cylinder.Define(stage, f"/World/Zone/{state}")
        ring.CreateRadiusAttr(task["exclusion_radius"])
        ring.CreateHeightAttr(0.03)
        ring.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(ring).SetTranslate(Gf.Vec3d(px, py, 0.02))
        bind(ring, state, emissive=True)
        zone_rings[state] = ring

# --- machine (stand-in) ------------------------------------------------------
geo = scene["geometry"]
house = frame("/World/Machine/house")
for name, y in (("track_l", 1.2), ("track_r", -1.2)):
    box(f"/World/Machine/{name}", (0, y, 0.45), (4.6, 0.75, 0.9), "track")
box("/World/Machine/house/body", (-0.6, 0, 1.55), (3.4, 2.6, 1.1), "house")
box("/World/Machine/house/counterweight", (-2.2, 0, 1.45), (0.6, 2.6, 1.0), "track")
box("/World/Machine/house/cab", (0.5, 0.75, 2.55), (1.4, 1.0, 1.4), "house")
box("/World/Machine/house/cab_glass", (1.21, 0.75, 2.65), (0.02, 0.85, 1.0), "glass")
LINK_SHAPES = (("boom", 0.55, 0.7, "arm", geo["boom_length"]),
               ("stick", 0.45, 0.5, "arm", geo["stick_length"]),
               ("bucket", 1.0, 0.35, "bucket", geo["bucket_length"]))
links = {name: frame(f"/World/Machine/{name}") for name, *_ in LINK_SHAPES}
for name, w, h, color, length in LINK_SHAPES:
    box(f"/World/Machine/{name}/geom", (length / 2, 0, 0), (length, w, h), color)
soil = box("/World/Machine/bucket/soil", (0.5, 0, 0), (0.6, 0.85, 0.01), "soil")

# --- light and camera ----------------------------------------------------------
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1200.0)
sun.CreateAngleAttr(0.6)
UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-50.0, 20.0, 30.0))
sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
sky.CreateIntensityAttr(250.0)
sky.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 1.0))

CAMERAS = {
    "three_quarter": ((17.0, -7.0, 8.5), (3.5, 3.0, 1.2), 24.0),
    "operator": ((-1.0, -8.5, 3.2), (5.0, 3.0, 1.5), 18.0),
    "top": ((4.0, 2.5, 30.0), (4.0, 2.6, 0.0), 30.0),
}
eye, target, focal = CAMERAS[args.camera]
cam = UsdGeom.Camera.Define(stage, "/World/Camera")
cam.CreateFocalLengthAttr(focal)
cam.CreateHorizontalApertureAttr(36.0)
cam.CreateVerticalApertureAttr(36.0 * args.height / args.width)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 500.0))
look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
cam_xf = UsdGeom.Xformable(cam)
cam_xf.MakeMatrixXform().Set(look)


def pose(t: int) -> None:
    """Move the machine and the zone ring to control step ``t``."""
    s = swing[t]
    radial = np.array([math.cos(s), math.sin(s), 0.0])
    lateral = np.array([-math.sin(s), math.cos(s), 0.0])
    set_matrix(house, radial, lateral, np.zeros(3))
    pts = joints[t]
    for i, name in enumerate(("boom", "stick", "bucket")):
        d = pts[i + 1] - pts[i]
        set_matrix(links[name], d / np.linalg.norm(d), lateral, pts[i])
    level = max(float(fill[t]), 0.0)
    api = UsdGeom.XformCommonAPI(soil)
    api.SetScale(Gf.Vec3f(0.9, 0.85, max(0.01, 0.45 * min(level / 1.0, 1.0))))
    if zone_rings:
        c = clearance[t]
        state = ("zone_brake" if guard[t] else
                 "zone_warn" if c is not None and c < args.warn else "zone_ok")
        for name, ring in zone_rings.items():
            vis = UsdGeom.Imageable(ring)
            (vis.MakeVisible if name == state else vis.MakeInvisible)()


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
product = rep.create.render_product("/World/Camera", (args.width, args.height))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach([product])
pose(args.start)
for _ in range(20):                       # let RTX settle before the first frame
    rep.orchestrator.step(rt_subframes=args.subframes)
end = min(args.start + args.steps, len(swing))
for t in range(args.start, end):
    pose(t)
    rep.orchestrator.step(rt_subframes=args.subframes)
    image = np.asarray(rgb.get_data())[..., :3]
    Image.fromarray(image).save(out / f"frame_{t:05d}.png")
    if (t - args.start) % 20 == 0:
        print(f"rendered step {t}", flush=True)
(out / "render.json").write_text(json.dumps({
    "scene": str(Path(args.scene).name), "policy": scene["policy"], "seed": scene["seed"],
    "env_index": scene["env_index"], "start": args.start, "end": end, "dt": scene["dt"],
    "camera": args.camera, "width": args.width, "height": args.height}, indent=1))
print(f"done: {end - args.start} frames in {out}", flush=True)
app.close()
