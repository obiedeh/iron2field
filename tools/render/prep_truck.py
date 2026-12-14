"""Prepare a converted truck model for the renderer.

Runs inside Isaac Sim's Python:

    ~/.venv/isaacsim5/bin/python tools/render/prep_truck.py truck.usd \
        --paint DT84_Paint_Red --tone 0.46 0.43 0.38

Asset converters often leave every material without its textures, some
parts with no material, instanced wheels bound to untextured copies, and
prop references with a broken relative path. This writes
``<name>_prepped.usd`` beside the input with the textures linked, the glass
transparent, the wheels rebound, the references repaired, and the paint
given a weathered copy of its base-colour texture (muted, dusty instead of
factory red); meshes with no material get the paint. The licensed model stays under
``/mnt/backup``; nothing here enters the repository.
"""

from __future__ import annotations

import argparse
import sys
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig_asset import grime  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("usd")
parser.add_argument("--paint", required=True, help="name of the paint material")
parser.add_argument("--tone", type=float, nargs=3, default=(0.46, 0.43, 0.38))
parser.add_argument("--keep", type=float, default=0.12, help="share of original colour kept")
args = parser.parse_args()

src = Path(args.usd).resolve()
out = src.with_name(src.stem + "_prepped.usd")
shutil.copyfile(src, out)
stage = Usd.Stage.Open(str(out))
mat_prim = next(p for p in stage.Traverse()
                if p.IsA(UsdShade.Material) and p.GetName() == args.paint)
tex_src = src.parent / "textures" / f"{args.paint}_BaseColor.png"
tex_dst = src.parent / "textures" / f"{args.paint}_BaseColor_weathered.png"
rgb = np.asarray(Image.open(tex_src).convert("RGB"), dtype=np.float32) / 255.0
lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
ref = float(np.median(lum))
shade = np.clip(lum / max(ref, 1e-3), 0.0, 1.6)[..., None]
mixed = args.keep * rgb + (1 - args.keep) * shade * np.asarray(args.tone, dtype=np.float32)
Image.fromarray((np.clip(grime(mixed), 0, 1) * 255 + 0.5).astype(np.uint8)).save(tex_dst)

# Dust and mud on the dark parts (chassis, tyres, trim) and the metal too.
dusted: dict[str, Path] = {}
for t in sorted((src.parent / "textures").glob("*_BaseColor.png")):
    if "Paint" in t.name or "Glass" in t.name or "weathered" in t.name:
        continue
    img = np.asarray(Image.open(t).convert("RGB"), dtype=np.float32) / 255.0
    dst_t = t.with_name(t.stem + "_weathered.png")
    Image.fromarray((np.clip(grime(img), 0, 1) * 255 + 0.5).astype(np.uint8)).save(dst_t)
    dusted[t.name[: -len("_BaseColor.png")]] = dst_t

def link_textures(mat_prim: Usd.Prim, prefix: str, base_color: Path | None = None) -> int:
    """Connect ``<prefix>_BaseColor/Roughness/Metallic/Normal/AO`` textures."""
    shader = next(UsdShade.Shader(p) for p in Usd.PrimRange(mat_prim)
                  if p.GetTypeName() == "Shader"
                  and UsdShade.Shader(p).GetIdAttr().Get() == "UsdPreviewSurface")
    base = mat_prim.GetPath()
    reader = UsdShade.Shader.Define(stage, base.AppendChild("st_reader"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    slots = (("BaseColor", "diffuseColor", "rgb", "sRGB", Sdf.ValueTypeNames.Color3f),
             ("Roughness", "roughness", "r", "raw", Sdf.ValueTypeNames.Float),
             ("Metallic", "metallic", "r", "raw", Sdf.ValueTypeNames.Float),
             ("Normal", "normal", "rgb", "raw", Sdf.ValueTypeNames.Normal3f),
             ("AO", "occlusion", "r", "raw", Sdf.ValueTypeNames.Float))
    linked = 0
    for kind, slot, channel, space, vtype in slots:
        file = base_color if (kind == "BaseColor" and base_color) else \
            src.parent / "textures" / f"{prefix}_{kind}.png"
        if not file.exists():
            continue
        tex = UsdShade.Shader.Define(stage, base.AppendChild(f"{kind.lower()}_tex"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{file.name}")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result")
        if kind == "Normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
        out_type = Sdf.ValueTypeNames.Float3 if channel == "rgb" else Sdf.ValueTypeNames.Float
        shader.CreateInput(slot, vtype).ConnectToSource(tex.CreateOutput(channel, out_type))
        linked += 1
    return linked


textures = sorted((src.parent / "textures").glob("*_BaseColor.png"))
materials = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdShade.Material)}
linked_total = 0
for name, prim in materials.items():
    match = [t.name[: -len("_BaseColor.png")] for t in textures
             if t.name.startswith(name) and "weathered" not in t.name]
    if not match:
        continue
    if "Glass" in name:
        glass = next(UsdShade.Shader(p) for p in Usd.PrimRange(prim)
                     if p.GetTypeName() == "Shader")
        glass.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.04, 0.05, 0.06))
        glass.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
        glass.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.45)
        continue
    linked_total += link_textures(prim, match[0],
                                  tex_dst if name == args.paint else dusted.get(match[0]))

# Some converters write prop references with a broken run of "../"; point
# them back at the props folder beside the file.
fixed = 0
for prim in stage.Traverse():
    for spec in prim.GetPrimStack():
        refs = spec.referenceList.prependedItems
        new = []
        for ref in refs:
            path = ref.assetPath
            if "/props/" in path and not (src.parent / path).resolve().exists():
                path = "./props/" + path.rsplit("/props/", 1)[1]
                fixed += 1
            new.append(Sdf.Reference(path, ref.primPath, ref.layerOffset))
        if fixed and new:
            spec.referenceList.prependedItems = new

# Props (wheels) carry their own untextured copies of the materials; bind
# their meshes to the textured materials of the main file instead.
for prim in list(stage.Traverse()):
    if prim.IsInstance():
        prim.SetInstanceable(False)     # instanced props cannot be rebound
rebound = 0
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if mat and mat.GetPrim().GetName() in materials \
            and mat.GetPath() != materials[mat.GetPrim().GetName()].GetPath():
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(materials[mat.GetPrim().GetName()]))
        rebound += 1

paint = UsdShade.Material(mat_prim)
bound = 0
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh) and not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(paint)
        bound += 1
stage.GetRootLayer().Save()
print(f"wrote {out} (paint weathered, {linked_total} textures linked, {rebound} prop meshes "
      f"rebound, {bound} unbound meshes given the paint, {fixed} prop references repaired)")
