"""Render one replayed episode in Isaac Sim (RTX).

Runs inside Isaac Sim's Python, not the iron2field environment:

    ~/.venv/isaacsim5/bin/python tools/render/render_isaac.py \
        --scene scene.json --out frames/ --start 960 --steps 200

``scene.json`` comes from ``iron2field scene``: world-frame joint positions
for every control step, computed with the environment's own kinematics, so
the rendered arm is where the simulated arm was. The machine is either a
stand-in built from boxes at the simulator's link lengths or, with
``--machine rig.json``, a licensed model split by ``rig_asset.py`` and
driven from the same joint positions. Soil (dirt ground, the heap in the
bucket, grains falling on delivery and spill steps, the pile in the truck)
is drawn from the recorded fill, delivery and spill values; grains are not
physically simulated. The person is a capsule; the exclusion zone is
drawn as a ring on the ground that turns amber when any part of the arm is
within ``--warn`` metres of it and red on steps where the guard braked.

Frames are written as PNG, one per control step; encode them with
``tools/render/encode.sh``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
                    choices=("three_quarter", "ground", "operator", "top"))
parser.add_argument("--warn", type=float, default=0.5,
                    help="arm clearance (m) below which the zone ring turns amber")
parser.add_argument("--at", default=None,
                    help="comma-separated control steps to render as stills "
                         "(overrides --start/--steps)")
parser.add_argument("--person-asset", default=None,
                    help="skinned character USD for the person; omit for the capsule")
parser.add_argument("--person-anim", default=None,
                    help="SkelAnimation USD (idle) to bind to --person-asset")
parser.add_argument("--person-forward", type=float, default=90.0,
                    help="yaw (deg) of the character's own forward axis from +x")
parser.add_argument("--truck-asset", default=None,
                    help="truck USD (Y up, cab towards +Z) from prep_truck.py; omit for boxes")
parser.add_argument("--truck-bed", default="Body",
                    help="mesh name of the tipper body, used to scale the bed rim to the task")
parser.add_argument("--warmup", type=int, default=20,
                    help="render steps before the first frame (raise for heavy scenes)")
parser.add_argument("--sky", default=None, help="HDR sky image for the dome light")
parser.add_argument("--nature", default=None,
                    help="folder with Trees/ and Shrub/ USDs scattered around the site")
parser.add_argument("--path-trace", action="store_true",
                    help="path-traced rendering (slower, more realistic light)")
parser.add_argument("--spp", type=int, default=64, help="samples per pixel when path tracing")
parser.add_argument("--machine", default=None,
                    help="rig.json from tools/render/rig_asset.py; omit for the stand-in")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True,
                     "renderer": "PathTracing" if args.path_trace else "RaytracedLighting",
                     "width": args.width, "height": args.height})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
import omni.timeline  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel, Vt  # noqa: E402

if args.path_trace:
    import carb.settings  # noqa: E402

    settings = carb.settings.get_settings()
    settings.set("/rtx/pathtracing/spp", args.spp)
    settings.set("/rtx/pathtracing/totalSpp", args.spp)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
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
    "soil": (0.36, 0.27, 0.18), "soil_dark": (0.22, 0.16, 0.11), "soil_light": (0.48, 0.38, 0.27),
    "clod": (0.30, 0.22, 0.15), "stone": (0.42, 0.40, 0.37),
    "truck": (0.80, 0.80, 0.78), "tyre": (0.08, 0.08, 0.08),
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
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * 0.6)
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


TEX_DIR = Path(args.out).parent / "_textures"
SOILS = {  # sRGB: two tones blended by noise, plus stones
    "ground": ((0.44, 0.35, 0.25), (0.21, 0.16, 0.11)),
    "field": ((0.47, 0.44, 0.26), (0.24, 0.26, 0.13)),
    "pit": ((0.36, 0.27, 0.18), (0.22, 0.16, 0.10)),
    "pit_floor": ((0.24, 0.18, 0.12), (0.15, 0.11, 0.08)),
    "soil": ((0.42, 0.32, 0.22), (0.30, 0.22, 0.15)),
}


def periodic_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Tileable noise in [0, 1] with a 1/f**beta spectrum."""
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    k[0, 0] = 1.0
    spec = np.fft.fft2(rng.standard_normal((n, n))) / k ** beta
    img = np.real(np.fft.ifft2(spec))
    return (img - img.min()) / (img.max() - img.min())


def soil_textures(name: str, n: int = 1024) -> tuple[Path, Path]:
    """Write (and cache) a tileable dirt albedo and normal map."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    albedo, normal = TEX_DIR / f"{name}_albedo.png", TEX_DIR / f"{name}_normal.png"
    if albedo.exists() and normal.exists():
        return albedo, normal
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    broad, fine = periodic_noise(n, 1.4, rng), periodic_noise(n, 0.6, rng)
    grit = periodic_noise(n, 0.1, rng)
    stones = periodic_noise(n, 0.9, rng) > 0.86
    a, b = (np.asarray(c, dtype=np.float32) for c in SOILS[name])
    mix = np.clip((0.65 * broad + 0.35 * fine - 0.5) * 1.7 + 0.5, 0, 1)[..., None]
    rgb = a * (1 - mix) + b * mix
    rgb = np.where(stones[..., None], rgb * 1.25, rgb) * (0.8 + 0.4 * grit[..., None])
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(albedo)
    height = 0.6 * broad + 0.3 * fine + 0.25 * stones
    gy, gx = np.gradient(height)
    nrm = np.dstack((-gx * 40, -gy * 40, np.ones_like(height)))
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8)).save(normal)
    return albedo, normal


def soil_material(name: str) -> UsdShade.Material:
    """Textured dirt material (UV-mapped) for ground, pit and loose soil."""
    key = f"tex_{name}"
    if key in _materials:
        return _materials[key]
    albedo, normal = soil_textures(name)
    path = f"/World/Looks/{key}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    reader = UsdShade.Shader.Define(stage, path + "/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    for slot, file, space in (("diffuseColor", albedo, "sRGB"), ("normal", normal, "raw")):
        tex = UsdShade.Shader.Define(stage, f"{path}/{slot}_tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(file))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result")
        if slot == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
            out = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(out)
        else:
            out = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    _materials[key] = mat
    return mat


def dirt_box(path: str, center: tuple[float, float, float], size: tuple[float, float, float],
             soil: str, tile: float = 3.0) -> UsdGeom.Mesh:
    """Axis-aligned box mesh with world-scaled UVs, so dirt tiles at ``tile`` m."""
    c, h = np.asarray(center, dtype=float), np.asarray(size, dtype=float) / 2
    pts, uvs, counts = [], [], []
    for axis in range(3):
        u_ax, v_ax = [a for a in range(3) if a != axis]
        for sign in (-1.0, 1.0):
            quad = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u_ax], p[v_ax] = sign, du, dv
                quad.append(c + p * h)
            if sign < 0:
                quad.reverse()
            if axis == 1:
                quad.reverse()
            for q in quad:
                pts.append(q)
                uvs.append((q[u_ax] / tile, q[v_ax] / tile))
            counts.append(4)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(list(range(len(pts))))
    mesh.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
    st.Set([Gf.Vec2f(*uv) for uv in uvs])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(soil_material(soil))
    return mesh


def mound(path: str, radii: tuple[float, float, float], soil: str, seed: int) -> UsdGeom.Mesh:
    """A lumpy half-ellipsoid of loose soil, base at local z = 0."""
    rng = np.random.default_rng(seed)
    n_u, n_v = 32, 10
    bumps = rng.normal(0.0, 0.07, (n_v + 1, n_u))
    pts, uvs = [], []
    for j in range(n_v + 1):
        phi = (math.pi / 2) * j / n_v
        for i in range(n_u):
            th = 2 * math.pi * i / n_u
            k = 1.0 + (bumps[j, i] if 0 < j < n_v else 0.0)
            pts.append(Gf.Vec3f(radii[0] * math.cos(th) * math.cos(phi) * k,
                                radii[1] * math.sin(th) * math.cos(phi) * k,
                                radii[2] * math.sin(phi) * k))
    counts, index = [], []
    for j in range(n_v):
        for i in range(n_u):
            a, b = j * n_u + i, j * n_u + (i + 1) % n_u
            quad = [a, b, b + n_u, a + n_u]
            counts.append(4)
            index.extend(quad)
            for q in quad:
                p = pts[q]
                uvs.append(Gf.Vec2f(p[0] / 1.5, p[1] / 1.5 + p[2] / 1.5))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(index)
    mesh.CreateSubdivisionSchemeAttr("catmullClark")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying).Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(soil_material(soil))
    return mesh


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
SPAN = 30.0 if args.nature else 40.0
if args.nature:
    # Dry grassland around the worked site (four slabs, leaving the site open).
    x0, x1, far = pit_r0 - SPAN, pit_r1 + SPAN, 150.0
    for name, c, sz in (("field_back", ((x0 - far) / 2, 0), (far + x0, 2 * far)),
                        ("field_front", ((x1 + far) / 2, 0), (far - x1, 2 * far)),
                        ("field_left", ((x0 + x1) / 2, (SPAN + far) / 2), (x1 - x0, far - SPAN)),
                        ("field_right", ((x0 + x1) / 2, -(SPAN + far) / 2), (x1 - x0, far - SPAN))):
        dirt_box(f"/World/Ground/{name}", (c[0], c[1], -0.27), (sz[0], sz[1], 0.5), "field",
                 tile=6.0)
# Ground as four slabs around an open pit, so the bucket really goes down.
slab = 0.5
dirt_box("/World/Ground/back", ((pit_r0 - SPAN) / 2, 0, -slab / 2),
         (SPAN + pit_r0, 2 * SPAN, slab),
    "ground")
dirt_box("/World/Ground/front", ((pit_r1 + SPAN) / 2, 0, -slab / 2),
         (SPAN - pit_r1, 2 * SPAN, slab),
    "ground")
for side, sign in (("left", 1), ("right", -1)):
    dirt_box(f"/World/Ground/{side}",
             ((pit_r0 + pit_r1) / 2, sign * (pit_half + SPAN) / 2, -slab / 2),
        (pit_r1 - pit_r0, SPAN - pit_half, slab), "ground")
# Pit: battered (sloped) walls like a real excavation, so the sun and sky
# light them and the edges read in 3D; floor inset from the opening.
inset = 0.35 * depth
top = [(pit_r0, -pit_half), (pit_r1, -pit_half), (pit_r1, pit_half), (pit_r0, pit_half)]
bot = [(pit_r0 + inset, -pit_half + inset), (pit_r1 - inset, -pit_half + inset),
       (pit_r1 - inset, pit_half - inset), (pit_r0 + inset, pit_half - inset)]
pit = UsdGeom.Mesh.Define(stage, "/World/Ground/pit")
pts, uvs, counts, index = [], [], [], []
for i in range(4):
    j = (i + 1) % 4
    quad = [(*top[i], 0.0), (*bot[i], -depth), (*bot[j], -depth), (*top[j], 0.0)]
    base = len(pts)
    along_w = np.subtract(top[j], top[i]) / np.linalg.norm(np.subtract(top[j], top[i]))
    for q in quad:
        pts.append(Gf.Vec3f(*q))
        uvs.append(Gf.Vec2f(float(np.dot(q[:2], along_w)) / 3.0, q[2] / 3.0))
    counts.append(4)
    index += [base, base + 1, base + 2, base + 3]
floor_mesh = UsdGeom.Mesh.Define(stage, "/World/Ground/pit_floor")
floor_mesh.CreatePointsAttr([Gf.Vec3f(q[0], q[1], -depth) for q in bot])
floor_mesh.CreateFaceVertexCountsAttr([4])
floor_mesh.CreateFaceVertexIndicesAttr([3, 2, 1, 0])
floor_mesh.CreateSubdivisionSchemeAttr("none")
UsdGeom.PrimvarsAPI(floor_mesh).CreatePrimvar(
    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
    [Gf.Vec2f(q[0] / 3.0, q[1] / 3.0) for q in reversed(bot)])
UsdShade.MaterialBindingAPI.Apply(floor_mesh.GetPrim()).Bind(soil_material("pit_floor"))
pit.CreatePointsAttr(pts)
pit.CreateFaceVertexCountsAttr(counts)
pit.CreateFaceVertexIndicesAttr(index)
pit.CreateSubdivisionSchemeAttr("none")
pit.CreateDoubleSidedAttr(True)
UsdGeom.PrimvarsAPI(pit).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                       UsdGeom.Tokens.faceVarying).Set(uvs)
UsdShade.MaterialBindingAPI.Apply(pit.GetPrim()).Bind(soil_material("pit"))
# Spoil heap from earlier digging, behind the machine.
spoil = UsdGeom.Xform.Define(stage, "/World/Ground/spoil")
UsdGeom.XformCommonAPI(spoil).SetTranslate(Gf.Vec3d(-6.5, -4.5, 0.0))
mound("/World/Ground/spoil/heap", (3.2, 2.4, 1.5), "soil", seed=9)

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
bed_floor = t_h - 1.0 + 0.075
pile_radii = (0.45 * L, 0.42 * bed_w)
bed_half = bed_w / 2           # half width of the bed grains can land in
if args.truck_asset:
    # Licensed truck: bed centred on the task's truck radius, cab outward
    # like the boxes.
    model = Usd.Stage.Open(str(Path(args.truck_asset).resolve()))
    bed_prim = next(p for p in model.Traverse() if p.GetName() == args.truck_bed)
    rng_bed = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]) \
        .ComputeWorldBound(bed_prim).ComputeAlignedRange()
    lo, hi = rng_bed.GetMin(), rng_bed.GetMax()
    # Scale so the bed is as wide as the task's bed: soil the simulator
    # counts as delivered then lands inside the drawn bed. The rim ends up
    # somewhat above the task's truck height (the bucket clears both).
    k_truck = bed_w / (hi[0] - lo[0])
    zc = 0.5 * (lo[2] + hi[2])
    up_w = np.array([0.0, 0.0, 1.0])
    lin_t = k_truck * np.column_stack((across, up_w, along))   # model X, Y, Z -> world
    off_t = along * ((t_r0 + t_r1) / 2 - k_truck * zc)
    truck_model = UsdGeom.Xform.Define(stage, "/World/TruckModel")
    m4 = np.eye(4)
    m4[:3, :3] = lin_t.T
    m4[3, :3] = off_t
    truck_model.MakeMatrixXform().Set(Gf.Matrix4d(*m4.ravel().tolist()))
    stage.DefinePrim("/World/TruckModel/asset", "Xform").GetReferences().AddReference(
        str(Path(args.truck_asset).resolve()))
    bed_floor = k_truck * (lo[1] + 0.3 * (hi[1] - lo[1]))
    pile_radii = (0.40 * k_truck * (hi[2] - lo[2]), 0.38 * k_truck * (hi[0] - lo[0]))
    bed_half = 0.47 * bed_w
else:
    L = t_r1 - t_r0
    box("/World/Truck/bed_floor", ((t_r0 + t_r1) / 2, 0, t_h - 1.0), (L, bed_w, 0.15), "truck")
    for name, y in (("bed_l", bed_w / 2), ("bed_r", -bed_w / 2)):
        box(f"/World/Truck/{name}", ((t_r0 + t_r1) / 2, y, t_h - 0.5), (L, 0.1, 1.0), "truck")
    box("/World/Truck/bed_head", (t_r1, 0, t_h - 0.4), (0.12, bed_w, 1.2), "truck")
    box("/World/Truck/bed_tail", (t_r0, 0, t_h - 0.6), (0.1, bed_w, 0.8), "truck")
    box("/World/Truck/chassis", ((t_r0 + t_r1 + 2.6) / 2, 0, 1.0), (L + 2.6, bed_w * 0.9, 0.5),
        "track")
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
    if args.person_asset:
        # Skinned character facing the machine, in an idle pose.
        place = UsdGeom.Xform.Define(stage, "/World/Person/place")
        char = stage.DefinePrim("/World/Person/place/char", "Xform")
        char.GetReferences().AddReference(str(Path(args.person_asset).resolve()))
        yaw = math.degrees(math.atan2(-py, -px)) - args.person_forward
        api = UsdGeom.XformCommonAPI(place)
        api.SetTranslate(Gf.Vec3d(px, py, 0.0))
        api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw))
        if args.person_anim:
            anim = stage.DefinePrim("/World/Person/anim", "SkelAnimation")
            anim.GetReferences().AddReference(str(Path(args.person_anim).resolve()))
            for prim in Usd.PrimRange(char):
                if prim.GetTypeName() == "Skeleton":
                    UsdSkel.BindingAPI.Apply(prim).CreateAnimationSourceRel().SetTargets(
                        [anim.GetPath()])
    else:
        body = UsdGeom.Capsule.Define(stage, "/World/Person/body")
        body.CreateRadiusAttr(0.25)
        body.CreateHeightAttr(task["person_height"] - 0.5)
        body.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(px, py, task["person_height"] / 2))
        bind(body, "person")
    for state in ("zone_ok", "zone_warn", "zone_brake"):
        # A painted band on the ground at the zone edge, like site marking.
        ring = UsdGeom.Mesh.Define(stage, f"/World/Zone/{state}")
        r_out, r_in, n_seg = task["exclusion_radius"], task["exclusion_radius"] - 0.18, 96
        pts, counts, index = [], [], []
        for i in range(n_seg):
            a = 2 * math.pi * i / n_seg
            pts += [Gf.Vec3f(r_out * math.cos(a), r_out * math.sin(a), 0.0),
                    Gf.Vec3f(r_in * math.cos(a), r_in * math.sin(a), 0.0)]
            j = (i + 1) % n_seg
            counts.append(4)
            index += [2 * i, 2 * j, 2 * j + 1, 2 * i + 1]
        ring.CreatePointsAttr(pts)
        ring.CreateFaceVertexCountsAttr(counts)
        ring.CreateFaceVertexIndicesAttr(index)
        ring.CreateSubdivisionSchemeAttr("none")
        ring.CreateDoubleSidedAttr(True)
        UsdGeom.XformCommonAPI(ring).SetTranslate(Gf.Vec3d(px, py, 0.015))
        bind(ring, state, emissive=True)
        zone_rings[state] = ring

# --- machine ------------------------------------------------------------------
geo = scene["geometry"]
house = frame("/World/Machine/house")
LINK_SHAPES = (("boom", 0.55, 0.7, "arm", geo["boom_length"]),
               ("stick", 0.45, 0.5, "arm", geo["stick_length"]),
               ("bucket", 1.0, 0.35, "bucket", geo["bucket_length"]))
links = {name: frame(f"/World/Machine/{name}") for name, *_ in LINK_SHAPES}
rig = json.loads(Path(args.machine).read_text()) if args.machine else None
if rig is None:
    # Stand-in: boxes at the simulator's link lengths.
    for name, y in (("track_l", 1.2), ("track_r", -1.2)):
        box(f"/World/Machine/{name}", (0, y, 0.45), (4.6, 0.75, 0.9), "track")
    box("/World/Machine/house/body", (-0.6, 0, 1.55), (3.4, 2.6, 1.1), "house")
    box("/World/Machine/house/counterweight", (-2.2, 0, 1.45), (0.6, 2.6, 1.0), "track")
    box("/World/Machine/house/cab", (0.5, 0.75, 2.55), (1.4, 1.0, 1.4), "house")
    box("/World/Machine/house/cab_glass", (1.21, 0.75, 2.65), (0.02, 0.85, 1.0), "glass")
    for name, w, h, color, length in LINK_SHAPES:
        box(f"/World/Machine/{name}/geom", (length / 2, 0, 0), (length, w, h), color)
    rig_parts: dict[str, UsdGeom.Xform] = {}
else:
    # Licensed model: each group is driven from the same joint positions.
    # Every link is scaled along its own axis so its pins land on the
    # simulator's pins; the simulator's geometry wins over the model's.
    asset = stage.DefinePrim("/World/Machine/asset", "Xform")
    asset.GetReferences().AddReference(str(Path(args.machine).parent / rig["usd"]))
    rig_parts = {g: UsdGeom.Xform(stage.GetPrimAtPath(f"/World/Machine/asset/{g}"))
                 for g in rig["groups"] if not g.startswith("_")}
    FWD = np.asarray(rig["forward"], dtype=float)
    LEFT = np.asarray(rig["left"], dtype=float)
    UP = np.cross(FWD, LEFT)
    PIN = {k: np.array([0.0, v[0], v[1]]) for k, v in rig["pins"].items()}
    G = float(joints[0, 0, 2]) / float(PIN["foot"][2])
# Soil is drawn from the recorded fill, delivery and spill values; grains are
# not physically simulated. Bucket heap: the shell is on +z of the link
# frame (wrist to tip chord), so the heap bulges out through the opening
# towards -z and grows with fill.
soil_xf = UsdGeom.Xform.Define(stage, "/World/Machine/bucket/soil")
mound("/World/Machine/bucket/soil/heap", (0.62, 0.62, 0.42), "soil", seed=3)
SOIL_AT = Gf.Vec3d(0.5 * geo["bucket_length"], 0.0, 0.15)
pile_xf = UsdGeom.Xform.Define(stage, "/World/Truck/pile")
mound("/World/Truck/pile/heap", (pile_radii[0], pile_radii[1], 1.0), "soil", seed=5)
UsdGeom.XformCommonAPI(pile_xf).SetTranslate(Gf.Vec3d(sum(site["truck_radius"]) / 2, 0.0,
                                                      bed_floor))
delivered = np.asarray(scene["delivered"], dtype=float)
spilled = np.asarray(scene["spilled"], dtype=float)
delivered_total = np.cumsum(delivered)
grains_inst = UsdGeom.PointInstancer.Define(stage, "/World/Soil/grains")
# Mixed material: fine dark and light grains, clods and a few stones.
GRAIN_KINDS = (("fine_dark", "soil_dark", 0.020, 0.42), ("fine_light", "soil_light", 0.020, 0.30),
               ("fine", "soil", 0.028, 0.16), ("clod", "clod", 0.060, 0.08),
               ("stone", "stone", 0.040, 0.04))
protos = []
for name, color, radius, _ in GRAIN_KINDS:
    g = UsdGeom.Sphere.Define(stage, f"/World/Soil/grains/{name}")
    g.CreateRadiusAttr(radius)
    bind(g, color)
    protos.append(g.GetPath())
grains_inst.CreatePrototypesRel().SetTargets(protos)
# Dust: many tiny motes kicked up where grains land, drifting out and up.
COLORS["dust"] = (0.66, 0.58, 0.47)
dust_inst = UsdGeom.PointInstancer.Define(stage, "/World/Soil/dust")
mote = UsdGeom.Sphere.Define(stage, "/World/Soil/dust/mote")
mote.CreateRadiusAttr(0.012)
bind(mote, "dust")
dust_inst.CreatePrototypesRel().SetTargets([mote.GetPath()])
dust_pos = np.zeros((0, 3))
dust_vel = np.zeros((0, 3))
dust_age = np.zeros(0)
DUST_LIFE = 1.2
GRAIN_P = np.array([k[3] for k in GRAIN_KINDS])
GRAINS_PER_M3 = 7000.0
grains_rng = np.random.default_rng(7)
grains_pos = np.zeros((0, 3))
grains_vel = np.zeros((0, 3))
grains_kind = np.zeros(0, dtype=int)
grains_scale = np.zeros((0, 3))


def step_grains(t: int) -> None:
    """Spawn grains for step ``t``'s delivery and spill, then let them fall."""
    global grains_pos, grains_vel, grains_kind, grains_scale, dust_pos, dust_vel, dust_age
    tip, wrist = joints[t, 3], joints[t, 2]
    mouth = 0.6 * tip + 0.4 * wrist
    for amount in (delivered[t], spilled[t]):
        n = int(grains_rng.poisson(amount * GRAINS_PER_M3))
        if n:
            lateral = np.array([-math.sin(swing[t]), math.cos(swing[t]), 0.0])
            jitter = grains_rng.uniform(-0.45, 0.45, (n, 1)) * lateral
            p = mouth + jitter + grains_rng.normal(0, 0.10, (n, 3))
            # Spawn spread over the step so the stream is continuous.
            v = grains_rng.normal(0, 0.35, (n, 3)) + np.array([0, 0, -0.3])
            p += v * grains_rng.uniform(0, scene["dt"], (n, 1))
            kind = grains_rng.choice(len(GRAIN_KINDS), n, p=GRAIN_P)
            scale = grains_rng.uniform(0.6, 1.4, (n, 1)) * grains_rng.uniform(0.75, 1.25, (n, 3))
            grains_pos = np.vstack((grains_pos, p))
            grains_vel = np.vstack((grains_vel, v))
            grains_kind = np.concatenate((grains_kind, kind))
            grains_scale = np.vstack((grains_scale, scale))
    dt = scene["dt"]
    for _ in range(2):
        grains_vel[:, 2] -= 9.81 * dt / 2
        grains_pos += grains_vel * dt / 2
    if len(grains_pos):
        along_d = grains_pos @ along
        across_d = grains_pos @ across
        in_bed = ((along_d > t_r0) & (along_d < t_r1) & (np.abs(across_d) < bed_half))
        pile_top = bed_floor + 0.4 * min(1.0, delivered_total[t] / max(delivered_total[-1], 1e-6))
        r = np.hypot(grains_pos[:, 0], grains_pos[:, 1])
        in_pit = (r > pit_r0) & (r < pit_r1) & (np.abs(grains_pos[:, 1]) < pit_half)
        floor = np.where(in_bed, pile_top, np.where(in_pit, -depth, 0.0))
        keep = grains_pos[:, 2] > floor
        landed = grains_pos[~keep]
        if len(landed):
            pick = np.repeat(landed, 3, axis=0)
            vel = grains_rng.normal(0, 0.5, (len(pick), 3))
            vel[:, 2] = np.abs(vel[:, 2]) * 0.6 + 0.2
            dust_pos = np.vstack((dust_pos, pick + grains_rng.normal(0, 0.05, (len(pick), 3))))
            dust_vel = np.vstack((dust_vel, vel))
            dust_age = np.concatenate((dust_age, grains_rng.uniform(0, 0.3, len(pick))))
        grains_pos, grains_vel = grains_pos[keep], grains_vel[keep]
        grains_kind, grains_scale = grains_kind[keep], grains_scale[keep]
    grains_inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(grains_pos.astype(np.float32)))
    grains_inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(grains_scale.astype(np.float32)))
    grains_inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(grains_kind.astype(np.int32)))
    dust_age += scene["dt"]
    alive = dust_age < DUST_LIFE
    dust_pos, dust_vel, dust_age = dust_pos[alive], dust_vel[alive], dust_age[alive]
    dust_vel *= 0.92                       # air drag
    dust_pos += dust_vel * scene["dt"]
    life = dust_age / DUST_LIFE
    size = 1.0 - life
    dust_inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(dust_pos.astype(np.float32)))
    dust_inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(
        np.repeat(size[:, None], 3, axis=1).astype(np.float32)))
    dust_inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(len(dust_pos), np.int32)))

# --- light and camera ----------------------------------------------------------
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateAngleAttr(0.53)                  # the sun's real angular size: crisp shadows
UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-50.0, 20.0, 30.0))
sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
if args.sky:
    # High midday sun for short shadows, strong sky light to fill them, and a
    # soft shadowless fill from the camera side so dark undersides keep detail.
    sun.CreateIntensityAttr(1800.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
    sky.CreateTextureFileAttr(str(Path(args.sky).resolve()))
    sky.CreateTextureFormatAttr("latlong")
    sky.CreateIntensityAttr(1500.0)
    fill_light = UsdLux.DistantLight.Define(stage, "/World/Fill")
    fill_light.CreateIntensityAttr(450.0)
    fill_light.CreateAngleAttr(10.0)
    fill_light.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))
    UsdLux.ShadowAPI.Apply(fill_light.GetPrim()).CreateShadowEnableAttr(False)
    fill_light.GetIntensityAttr().Set(300.0)
else:
    sun.CreateIntensityAttr(1200.0)
    sky.CreateIntensityAttr(250.0)
    sky.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 1.0))

if args.nature:
    # Trees in a loose ring well outside the site, grass tufts between.
    nat = Path(args.nature).resolve()
    trees = sorted((nat / "Trees").glob("*.usd"))
    grass = sorted((nat / "Shrub").glob("Grass*.usd"))
    nrng = np.random.default_rng(11)
    _mpu: dict[Path, float] = {}

    def place_scaled(path: str, usd: Path) -> None:
        """Reference ``usd`` under ``path``, converted to metres."""
        if usd not in _mpu:
            _mpu[usd] = UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(usd)))
        units = UsdGeom.Xform.Define(stage, path)
        k = _mpu[usd]
        units.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(k, k, k))
        stage.DefinePrim(path + "/asset", "Xform").GetReferences().AddReference(str(usd))

    for i in range(36):
        a = nrng.uniform(0, 2 * math.pi)
        r = nrng.uniform(45.0, 95.0)
        x, y = 4.0 + r * math.cos(a), 3.0 + r * math.sin(a)
        prim = UsdGeom.Xform.Define(stage, f"/World/Nature/tree_{i}").GetPrim()
        place_scaled(f"/World/Nature/tree_{i}/units", trees[i % len(trees)])
        api = UsdGeom.XformCommonAPI(prim)
        api.SetTranslate(Gf.Vec3d(x, y, 0.0))
        api.SetRotate(Gf.Vec3f(0.0, 0.0, float(nrng.uniform(0, 360))))
        k = float(nrng.uniform(0.8, 1.3))
        api.SetScale(Gf.Vec3f(k, k, k))
    for i in range(0):  # grass tufts read as dots at this distance; field texture instead
        a = nrng.uniform(0, 2 * math.pi)
        r = nrng.uniform(16.0, 45.0)
        x, y = 4.0 + r * math.cos(a), 3.0 + r * math.sin(a)
        prim = UsdGeom.Xform.Define(stage, f"/World/Nature/grass_{i}").GetPrim()
        place_scaled(f"/World/Nature/grass_{i}/units", grass[i % len(grass)])
        api = UsdGeom.XformCommonAPI(prim)
        api.SetTranslate(Gf.Vec3d(x, y, 0.0))
        api.SetRotate(Gf.Vec3f(0.0, 0.0, float(nrng.uniform(0, 360))))
        k = float(nrng.uniform(0.7, 1.4))
        api.SetScale(Gf.Vec3f(k, k, k))

CAMERAS = {
    "three_quarter": ((17.0, -7.0, 8.5), (3.5, 3.0, 1.2), 24.0),
    "ground": ((15.0, -9.5, 3.2), (2.5, 3.5, 3.0), 26.0),
    "operator": ((-1.0, -8.5, 3.2), (5.0, 3.0, 1.5), 18.0),
    "top": ((4.0, 2.5, 30.0), (4.0, 2.6, 0.0), 30.0),
}
eye, target, focal = CAMERAS[args.camera]


def aim_light(light: UsdLux.DistantLight, azimuth_offset: float, elevation: float) -> None:
    """Point a distant light so it shines from behind the camera.

    ``azimuth_offset`` turns the light sideways (degrees) from the camera's
    viewing direction, so faces towards the camera are lit with some relief.
    """
    view = np.subtract(target, eye)[:2]
    az = math.atan2(view[1], view[0]) + math.radians(azimuth_offset)
    el = math.radians(elevation)
    d = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), -math.sin(el))
    rot = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, -1), d))
    xf = UsdGeom.Xformable(light)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(rot)


if args.sky:
    aim_light(sun, 65.0, 50.0)          # sun behind and well to one side of the camera
    aim_light(fill_light, -10.0, 25.0)  # soft fill almost along the view
cam = UsdGeom.Camera.Define(stage, "/World/Camera")
cam.CreateFocalLengthAttr(focal)
cam.CreateHorizontalApertureAttr(36.0)
cam.CreateVerticalApertureAttr(36.0 * args.height / args.width)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 500.0))
look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
cam_xf = UsdGeom.Xformable(cam)
cam_xf.MakeMatrixXform().Set(look)


def set_affine(xf: UsdGeom.Xform, lin: np.ndarray, off: np.ndarray) -> None:
    """Set ``p -> lin @ p + off`` on a matrix transform (USD is row-vector)."""
    m = np.eye(4)
    m[:3, :3] = lin.T
    m[3, :3] = off
    xf.GetOrderedXformOps()[0].Set(Gf.Matrix4d(*m.ravel().tolist()))


def link_affine(a_m: np.ndarray, b_m: np.ndarray, a_w: np.ndarray, b_w: np.ndarray,
                lateral: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map model segment ``a_m b_m`` onto world segment ``a_w b_w``.

    Along the segment the model is stretched to the world length; across it
    (in the arm plane and sideways) it keeps the uniform model scale ``G``.
    """
    u_m = (b_m - a_m) - np.dot(b_m - a_m, LEFT) * LEFT
    k = np.linalg.norm(b_w - a_w) / np.linalg.norm(u_m)
    u_m = u_m / np.linalg.norm(u_m)
    u_w = (b_w - a_w) / np.linalg.norm(b_w - a_w)
    n_m, n_w = np.cross(u_m, LEFT), np.cross(u_w, lateral)
    lin = k * np.outer(u_w, u_m) + G * np.outer(n_w, n_m) + G * np.outer(lateral, LEFT)
    return lin, a_w - lin @ a_m


def pose_rig(t: int, radial: np.ndarray, lateral: np.ndarray) -> None:
    """Drive the licensed model's groups for control step ``t``."""
    pts = joints[t]
    up = np.array([0.0, 0.0, 1.0])
    lin = G * (np.outer(radial, FWD) + np.outer(lateral, LEFT) + np.outer(up, UP))
    maps = {"house": (lin, pts[0] - lin @ PIN["foot"])}
    track_lin = G * (np.outer([1.0, 0, 0], FWD) + np.outer([0, 1.0, 0], LEFT) + np.outer(up, UP))
    maps["tracks"] = (track_lin, np.array([0.0, 0.0, pts[0][2] - G * PIN["foot"][2]]))
    for i, (name, a, b) in enumerate((("boom", "foot", "elbow"), ("stick", "elbow", "wrist"),
                                      ("bucket", "wrist", "tip"))):
        maps[name] = link_affine(PIN[a], PIN[b], pts[i], pts[i + 1], lateral)
    for cyl in rig["cylinders"]:
        a_m, b_m = np.asarray(cyl["a"]), np.asarray(cyl["b"])
        la, oa = maps[cyl["a_link"]]
        lb, ob = maps[cyl["b_link"]]
        maps[cyl["group"]] = link_affine(a_m, b_m, la @ a_m + oa, lb @ b_m + ob, lateral)
    for name, part in rig_parts.items():
        set_affine(part, *maps[name])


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
    if rig is not None:
        pose_rig(t, radial, lateral)
    level = min(max(float(fill[t]), 0.0), 1.0)
    api = UsdGeom.XformCommonAPI(soil_xf)
    api.SetTranslate(SOIL_AT)
    api.SetRotate(Gf.Vec3f(180.0, 0.0, 0.0))
    k = max(level, 1e-3) ** (1 / 3)
    api.SetScale(Gf.Vec3f(k, k, k))
    (UsdGeom.Imageable(soil_xf).MakeVisible if level > 0.03
     else UsdGeom.Imageable(soil_xf).MakeInvisible)()
    frac = min(1.0, float(delivered_total[t]) / max(float(delivered_total[-1]), 1e-6))
    UsdGeom.XformCommonAPI(pile_xf).SetScale(Gf.Vec3f(0.6 + 0.4 * frac, 0.6 + 0.4 * frac,
                                                      max(1e-3, 0.4 * frac)))
    step_grains(t)
    if args.person_anim:
        omni.timeline.get_timeline_interface().set_current_time((t * scene["dt"]) % 4.3)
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
first = int(args.at.split(",")[0]) if args.at else args.start
for t0 in range(max(0, first - 40), first):
    step_grains(t0)
pose(first)
for _ in range(args.warmup):              # let RTX load materials and settle
    rep.orchestrator.step(rt_subframes=args.subframes)
end = min(args.start + args.steps, len(swing))
steps = [int(x) for x in args.at.split(",")] if args.at else list(range(args.start, end))
for t in steps:
    pose(t)
    rep.orchestrator.step(rt_subframes=args.subframes)
    image = np.asarray(rgb.get_data())[..., :3]
    Image.fromarray(image).save(out / f"frame_{t:05d}.png")
    if args.at or (t - args.start) % 20 == 0:
        print(f"rendered step {t}", flush=True)
if os.environ.get("IRON2FIELD_DUMP_STAGE"):
    stage.GetRootLayer().Export(str(out / "stage.usda"))
(out / "render.json").write_text(json.dumps({
    "scene": str(Path(args.scene).name), "policy": scene["policy"], "seed": scene["seed"],
    "env_index": scene["env_index"], "start": args.start, "end": end, "dt": scene["dt"],
    "camera": args.camera, "width": args.width, "height": args.height}, indent=1))
print(f"done: {len(steps)} frames in {out}", flush=True)
app.close()
