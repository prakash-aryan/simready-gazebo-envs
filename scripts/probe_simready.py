#!/usr/bin/env python3
"""Probe all downloaded NVIDIA SimReady OpenUSD packages for bounds, units, variants, and mesh stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets_simready"
OUT_JSON = BASE_DIR / "assets_meta.json"


def probe_package(pkg_dir: Path) -> dict:
    root_meta = pkg_dir / ".metadata" / "com.nvidia.simready.root_usds.json"
    if not root_meta.exists():
        raise FileNotFoundError(f"Missing {root_meta}")

    entries = json.loads(root_meta.read_text(encoding="utf-8")).get("entries", [])
    if not entries:
        raise ValueError(f"No root USD entries in {root_meta}")

    rel_usd = entries[0]
    usd_path = pkg_dir / rel_usd
    if not usd_path.exists():
        raise FileNotFoundError(f"Missing root USD {usd_path}")

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage {usd_path}")

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))

    default_prim = stage.GetDefaultPrim()
    if not default_prim or not default_prim.IsValid():
        children = [p for p in stage.GetPseudoRoot().GetChildren() if p.IsValid()]
        if not children:
            raise RuntimeError(f"No root prims in {usd_path}")
        default_prim = children[0]

    variants = list(default_prim.GetVariantSets().GetNames())

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
    aligned = bbox_cache.ComputeWorldBound(default_prim).ComputeAlignedRange()

    if aligned.IsEmpty():
        raise RuntimeError(f"Empty world bounding box for {usd_path}")

    bmin = aligned.GetMin() * meters_per_unit
    bmax = aligned.GetMax() * meters_per_unit

    if up_axis.upper() == "Y":
        # Convert Y-up (x, y, z) to Z-up (x, -z, y)
        bmin_z = Gf.Vec3d(bmin[0], -bmax[2], bmin[1])
        bmax_z = Gf.Vec3d(bmax[0], -bmin[2], bmax[1])
        bmin, bmax = bmin_z, bmax_z

    size = bmax - bmin

    visual_meshes = 0
    visual_tris = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        purpose = img.ComputePurpose()
        if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        visual_meshes += 1
        counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
        if counts:
            visual_tris += sum(max(0, int(c) - 2) for c in counts)

    if visual_meshes == 0 or size[0] <= 0 or size[1] <= 0 or size[2] <= 0:
        raise RuntimeError(f"Invalid geometry in {pkg_dir.name}: meshes={visual_meshes}, size={list(size)}")

    return {
        "package": pkg_dir.name,
        "usd": f"{pkg_dir.name}/{rel_usd}",
        "default_prim": str(default_prim.GetPath()),
        "up_axis": up_axis,
        "meters_per_unit": meters_per_unit,
        "variants": variants,
        "min": [round(float(bmin[i]), 5) for i in range(3)],
        "max": [round(float(bmax[i]), 5) for i in range(3)],
        "size": [round(float(size[i]), 5) for i in range(3)],
        "visual_meshes": visual_meshes,
        "visual_triangles": visual_tris,
    }


def main() -> int:
    if not ASSETS_DIR.exists():
        print(f"Missing {ASSETS_DIR}", file=sys.stderr)
        return 1

    pkg_dirs = sorted([p for p in ASSETS_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")])
    results: dict[str, dict] = {}
    errors: list[str] = []

    for pkg_dir in pkg_dirs:
        try:
            meta = probe_package(pkg_dir)
            results[pkg_dir.name] = meta
            s = meta["size"]
            print(
                f"OK  {pkg_dir.name:40s} size=({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f})m "
                f"meshes={meta['visual_meshes']:3d} tris={meta['visual_triangles']:7d} "
                f"variants={meta['variants']}"
            )
        except Exception as exc:
            errors.append(f"{pkg_dir.name}: {exc}")
            print(f"ERR {pkg_dir.name:40s} {exc}", file=sys.stderr)

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nProbed {len(results)}/{len(pkg_dirs)} packages -> {OUT_JSON}")
    if errors:
        print(f"Errors ({len(errors)}):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
