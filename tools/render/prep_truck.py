"""Prepare a converted truck model for the renderer.

Runs inside Isaac Sim's Python:

    ~/.venv/isaacsim5/bin/python tools/render/prep_truck.py truck.usd \
        --paint DT84_Paint_Red --tone 0.46 0.43 0.38

Asset converters often leave the painted body without its base-colour
texture, some parts with no material, and prop references with a broken
relative path. This writes ``<name>_prepped.usd``
beside the input: the paint material gets a weathered copy of its
base-colour texture (muted, dusty instead of factory red), and meshes with
no material are bound to the paint. The licensed model stays under
``/mnt/backup``; nothing here enters the repository.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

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
shader = next(UsdShade.Shader(p) for p in Usd.PrimRange(mat_prim)
              if p.GetTypeName() == "Shader"
              and UsdShade.Shader(p).GetIdAttr().Get() == "UsdPreviewSurface")

tex_src = src.parent / "textures" / f"{args.paint}_BaseColor.png"
tex_dst = src.parent / "textures" / f"{args.paint}_BaseColor_weathered.png"
rgb = np.asarray(Image.open(tex_src).convert("RGB"), dtype=np.float32) / 255.0
lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
ref = float(np.median(lum))
shade = np.clip(lum / max(ref, 1e-3), 0.0, 1.6)[..., None]
mixed = args.keep * rgb + (1 - args.keep) * shade * np.asarray(args.tone, dtype=np.float32)
Image.fromarray((np.clip(mixed, 0, 1) * 255 + 0.5).astype(np.uint8)).save(tex_dst)

base = mat_prim.GetPath()
reader = UsdShade.Shader.Define(stage, base.AppendChild("st_reader"))
reader.CreateIdAttr("UsdPrimvarReader_float2")
reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
tex = UsdShade.Shader.Define(stage, base.AppendChild("base_color_tex"))
tex.CreateIdAttr("UsdUVTexture")
tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{tex_dst.name}")
tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
rgb_out = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)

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

paint = UsdShade.Material(mat_prim)
bound = 0
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh) and not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(paint)
        bound += 1
stage.GetRootLayer().Save()
print(f"wrote {out} (paint weathered, {bound} unbound meshes given the paint, "
      f"{fixed} prop references repaired)")
