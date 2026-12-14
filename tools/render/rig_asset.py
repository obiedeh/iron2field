"""Split a licensed excavator model into links the renderer can drive.

Runs inside Isaac Sim's Python (it needs ``pxr``, ``numpy`` and ``PIL``):

    ~/.venv/isaacsim5/bin/python tools/render/rig_asset.py \
        /mnt/backup/iron2field/assets/excavator/rig_map.json

The rig map lives beside the asset, outside the repository, because the
model is licensed and the pin positions belong to that model. It names the
model's forward and left axes, the four pins (boom foot, boom to stick,
stick to bucket, bucket tip) and which meshes belong to which link. Meshes
that span several links (the arm, the hoses, the cylinders) are split into
their connected pieces: arm and hose pieces go to the nearest link, each
hydraulic cylinder records its two mount points so the renderer can aim and
stretch it between them.

Writes, next to the source file:

* a USD with one Xform per group (``tracks``, ``house``, ``boom``,
  ``stick``, ``bucket``, ``cyl_0`` ...), points in the model frame;
* ``rig.json`` with the pins, groups and cylinder mounts for
  ``render_isaac.py --machine``;
* weathered copies of the painted textures, if the map asks for them
  (muted, dusty earth tones instead of factory paint).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade


def components(mesh: UsdGeom.Mesh) -> np.ndarray:
    """Return a component label per face (faces sharing a vertex connect)."""
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    n = len(mesh.GetPointsAttr().Get())
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    start = 0
    for c in counts:
        face = index[start:start + c]
        start += c
        r0 = find(int(face[0]))
        for v in face[1:]:
            r = find(int(v))
            if r != r0:
                parent[r] = r0
    roots = np.array([find(i) for i in range(n)])
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    _, labels = np.unique(roots[index[starts]], return_inverse=True)
    return labels


def face_points(mesh: UsdGeom.Mesh, faces: np.ndarray) -> np.ndarray:
    """Return the points used by the selected faces."""
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    pts = np.asarray(mesh.GetPointsAttr().Get())
    used = np.concatenate([index[s:s + c] for s, c in zip(starts[faces], counts[faces])])
    return pts[np.unique(used)]


def copy_faces(src: UsdGeom.Mesh, dst_path: str, faces: np.ndarray, stage: Usd.Stage) -> None:
    """Copy a subset of faces of ``src`` into a new mesh at ``dst_path``."""
    counts = np.asarray(src.GetFaceVertexCountsAttr().Get())
    index = np.asarray(src.GetFaceVertexIndicesAttr().Get())
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    fv = np.concatenate([np.arange(s, s + c) for s, c in zip(starts[faces], counts[faces])])
    used, remap = np.unique(index[fv], return_inverse=True)
    dst = UsdGeom.Mesh.Define(stage, dst_path)
    dst.CreatePointsAttr(np.asarray(src.GetPointsAttr().Get())[used])
    dst.CreateFaceVertexCountsAttr(counts[faces])
    dst.CreateFaceVertexIndicesAttr(remap.astype(np.int32))
    dst.CreateSubdivisionSchemeAttr(src.GetSubdivisionSchemeAttr().Get())
    dst.CreateDoubleSidedAttr(src.GetDoubleSidedAttr().Get() or False)
    normals = src.GetNormalsAttr().Get()
    if normals is not None:
        normals = np.asarray(normals)
        interp = src.GetNormalsInterpolation()
        pick = {"faceVarying": fv, "vertex": used, "uniform": faces}.get(interp)
        dst.CreateNormalsAttr(normals[pick] if pick is not None else normals)
        dst.SetNormalsInterpolation(interp)
    src_api, dst_api = UsdGeom.PrimvarsAPI(src), UsdGeom.PrimvarsAPI(dst)
    for pv in src_api.GetPrimvars():
        if pv.IsIndexed() or pv.GetPrimvarName() in ("displayColor", "displayOpacity"):
            continue
        value = pv.Get()
        if value is None:
            continue
        interp = pv.GetInterpolation()
        arr = np.asarray(value)
        pick = {"faceVarying": fv, "vertex": used, "varying": used, "uniform": faces}.get(interp)
        new = dst_api.CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName(), interp)
        new.Set(arr[pick] if pick is not None else value)
    mat = UsdShade.MaterialBindingAPI(src.GetPrim()).ComputeBoundMaterial()[0]
    if mat:
        UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from point ``p`` to segment ``ab`` (2-D)."""
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def blotches(shape: tuple[int, int], beta: float, seed: int) -> np.ndarray:
    """Smooth random field in [0, 1] (1/f**beta spectrum)."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1])
    k = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    k[0, 0] = 1.0
    img = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) / k ** beta))
    return ((img - img.min()) / (img.max() - img.min())).astype(np.float32)


def grime(rgb: np.ndarray) -> np.ndarray:
    """Overlay dried mud and dust: light dust patches and darker grime."""
    h, w = rgb.shape[:2]
    small = (max(64, h // 4), max(64, w // 4))
    dust = np.asarray(Image.fromarray(blotches(small, 1.6, 1)).resize((w, h)), np.float32)
    dirt = np.asarray(Image.fromarray(blotches(small, 1.2, 2)).resize((w, h)), np.float32)
    dust_a = np.clip((dust - 0.55) * 3.0, 0.0, 0.55)[..., None]
    dirt_a = np.clip((dirt - 0.6) * 2.5, 0.0, 0.45)[..., None]
    rgb = rgb * (1 - dust_a) + np.array([0.56, 0.48, 0.37], np.float32) * dust_a
    return rgb * (1 - dirt_a) + rgb * np.array([0.45, 0.38, 0.30], np.float32) * dirt_a


def weather(src: Path, dst: Path, tone: list[float], keep: float) -> None:
    """Write a muted, dusty copy of a base-colour texture."""
    img = Image.open(src)
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ref = float(np.median(lum[lum > 0.02])) if np.any(lum > 0.02) else 0.5
    shade = np.clip(lum / max(ref, 1e-3), 0.0, 1.6)[..., None]
    out = keep * rgb + (1.0 - keep) * shade * np.asarray(tone, dtype=np.float32)
    out = grime(out)
    rgba[..., :3] = np.clip(out, 0.0, 1.0)
    Image.fromarray((rgba * 255.0 + 0.5).astype(np.uint8)).save(dst)


def main(map_path: Path) -> None:
    """Build the rigged USD and ``rig.json`` described by a rig map."""
    spec = json.loads(map_path.read_text())
    root = map_path.parent
    src_path = root / spec["source"]
    out_path = root / spec["output"]
    src = Usd.Stage.Open(str(src_path))
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Copy materials as they are; meshes are rebuilt per group below.
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Rig").GetPrim())
    Sdf.CopySpec(src.Flatten(), "/root/_materials", stage.GetRootLayer(), "/Rig/_materials")
    material_paths = {p.GetName(): p.GetPath() for p in stage.Traverse()
                      if p.IsA(UsdShade.Material)}

    pins = {k: np.asarray(v, dtype=float) for k, v in spec["pins"].items()}
    segments = {
        "house": (pins["foot"], pins["foot"] + np.array([3.0, 0.0])),
        "boom": (pins["foot"], pins["elbow"]),
        "stick": (pins["elbow"], pins["wrist"]),
        "bucket": (pins["wrist"], pins["tip"]),
    }
    owner = {mesh: group for group, meshes in spec["groups"].items() for mesh in meshes}
    cyl_spec = spec["cylinders"]
    groups: dict[str, list[tuple[UsdGeom.Mesh, np.ndarray]]] = {}
    cylinders: list[dict[str, object]] = []

    for prim in src.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        xform_name = prim.GetParent().GetName()
        mesh = UsdGeom.Mesh(prim)
        if not np.allclose(np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)),
                           np.eye(4)):
            raise SystemExit(f"{prim.GetPath()} has a transform; bake it first")
        n_faces = len(mesh.GetFaceVertexCountsAttr().Get())
        if xform_name in owner:
            groups.setdefault(owner[xform_name], []).append((mesh, np.arange(n_faces)))
            continue
        labels = components(mesh)
        if xform_name in spec["split_nearest"]:
            for k in range(labels.max() + 1):
                faces = np.flatnonzero(labels == k)
                c = face_points(mesh, faces).mean(axis=0)[1:]
                best = min(segments, key=lambda g: seg_dist(c, *segments[g]))
                groups.setdefault(best, []).append((mesh, faces))
        elif xform_name == cyl_spec["mesh"]:
            for k in range(labels.max() + 1):
                faces = np.flatnonzero(labels == k)
                pts = face_points(mesh, faces)
                c = pts.mean(axis=0)
                entry = min(cyl_spec["ends"],
                            key=lambda e: float(np.linalg.norm(c[1:] - np.asarray(e["near"]))))
                # End points along the cylinder's own axis, at its centre line.
                _, _, vt = np.linalg.svd(pts - c)
                axis = vt[0]
                s = (pts - c) @ axis
                ends = [c + axis * s.min(), c + axis * s.max()]
                a_yz = np.asarray(entry["a"][1])
                if np.linalg.norm(ends[0][1:] - a_yz) > np.linalg.norm(ends[1][1:] - a_yz):
                    ends.reverse()
                name = f"cyl_{len(cylinders)}"
                cylinders.append({"group": name, "a_link": entry["a"][0], "a": ends[0].tolist(),
                                  "b_link": entry["b"][0], "b": ends[1].tolist()})
                groups[name] = [(mesh, faces)]
        else:
            raise SystemExit(f"mesh under {xform_name} is not assigned in the rig map")

    for group, parts in groups.items():
        UsdGeom.Xform.Define(stage, f"/Rig/{group}").MakeMatrixXform()
        for i, (mesh, faces) in enumerate(parts):
            dst = f"/Rig/{group}/{mesh.GetPrim().GetParent().GetName()}_{i}"
            copy_faces(mesh, dst, faces, stage)
            mat = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
            if mat and mat.GetPrim().GetName() in material_paths:
                UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(dst)).Bind(
                    UsdShade.Material(stage.GetPrimAtPath(material_paths[mat.GetPrim().GetName()])))

    w = spec.get("weather")
    if w:
        tex_dir = src_path.parent / "textures_weathered"
        tex_dir.mkdir(exist_ok=True)
        for prim in stage.Traverse():
            if prim.GetTypeName() != "Shader":
                continue
            shader = UsdShade.Shader(prim)
            file_in = shader.GetInput("file")
            mat_name = prim.GetParent().GetName()
            if not file_in or not file_in.Get():
                continue
            rel = Path(file_in.Get().path)
            kind = ("paint" if mat_name in w["paint"]
                    else "steel" if mat_name in w["steel"] else None)
            if kind is None:
                continue
            if "BaseColor" in rel.name:
                dst = tex_dir / rel.name
                weather(src_path.parent / rel, dst, w[f"{kind}_tone"], w["keep_saturation"])
                file_in.Set(Sdf.AssetPath(str(Path("textures_weathered") / rel.name)))
            elif "Roughness" in rel.name:
                floor = float(w["roughness_floor"])
                scale = (1 - floor,) * 3 + (1.0,)
                shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(scale)
                shader.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((floor,) * 3 + (0.0,))

    stage.GetRootLayer().Save()
    rig = {"usd": out_path.name, "forward": spec["forward"], "left": spec["left"],
           "pins": spec["pins"], "groups": sorted(groups), "cylinders": cylinders}
    (out_path.parent / "rig.json").write_text(json.dumps(rig, indent=1))
    for group in sorted(groups):
        print(group, len(groups[group]), "parts")
    print("wrote", out_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
