#!/usr/bin/env python3
"""General OpenUSD (.usd/.usda/.usdc) to Gazebo Harmonic SDFormat (.sdf + .glb) converter."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation

Image.MAX_IMAGE_PIXELS = None

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets_simready"
ASSETS_META = BASE_DIR / "assets_meta.json"
MODELS_DIR = BASE_DIR / "models"
USD_DIR = BASE_DIR / "usd"
WORLDS_DIR = BASE_DIR / "worlds"

MAX_EMBED_TEX_DIM = 512


def _as_np_mat(gf_mat: Gf.Matrix4d) -> np.ndarray:
    return np.array(gf_mat, dtype=np.float64)


def _y_up_to_z_up_points(pts: np.ndarray) -> np.ndarray:
    return np.column_stack([pts[:, 0], -pts[:, 2], pts[:, 1]])


def _resolve_asset_path(asset_val: Sdf.AssetPath | str | None, prim: Usd.Prim) -> Path | None:
    if asset_val is None:
        return None
    if isinstance(asset_val, Sdf.AssetPath):
        resolved = asset_val.resolvedPath
        raw = asset_val.path
    else:
        resolved = ""
        raw = str(asset_val)

    if resolved:
        p = Path(resolved)
        if p.exists():
            return p

    if not raw:
        return None

    clean = raw.replace("\\", "/")
    p_direct = Path(clean)
    if p_direct.is_absolute() and p_direct.exists():
        return p_direct

    # Resolve relative to any layer in prim stack
    for spec in prim.GetPrimStack():
        layer = spec.layer
        real = layer.realPath
        if not real:
            continue
        base = Path(real).parent
        cand = (base / clean).resolve()
        if cand.exists():
            return cand
        # Handle relative ../Textures/... or Textures/... inside simready_usd
        idx = clean.lower().find("textures/")
        if idx != -1:
            sub = clean[idx:]
            for parent in [base, base.parent, base.parent.parent]:
                cand2 = (parent / "Textures" / Path(sub).name)
                if cand2.exists():
                    return cand2
                cand3 = (parent / sub)
                if cand3.exists():
                    return cand3
    return None


def _load_pil_image(path: Path, keep_alpha_if_masked: bool = True) -> tuple[Image.Image | None, bool]:
    """Load texture, downscale to <= 512 px, and strip redundant opaque alpha channels."""
    try:
        with Image.open(path) as im:
            has_mask = False
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                alpha_min, _ = rgba.getchannel("A").getextrema()
                if keep_alpha_if_masked and alpha_min < 245:
                    out = rgba
                    has_mask = True
                else:
                    out = rgba.convert("RGB")
            else:
                out = im.convert("RGB")
            w, h = out.size
            if max(w, h) > MAX_EMBED_TEX_DIM:
                scale = MAX_EMBED_TEX_DIM / float(max(w, h))
                out = out.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            return out, has_mask
    except Exception:
        return None, False


def _extract_uv_transform(tex_shader: UsdShade.Shader) -> tuple[tuple[float, float], float, tuple[float, float], str | None]:
    """Follow inputs:st on UsdUVTexture through optional UsdTransform2d and UsdPrimvarReader_float2."""
    scale = (1.0, 1.0)
    rotation = 0.0
    translation = (0.0, 0.0)
    varname: str | None = None

    st_in = tex_shader.GetInput("st")
    if not st_in or not st_in.HasConnectedSource():
        return scale, rotation, translation, varname

    src_api, _, _ = st_in.GetConnectedSource()
    src_prim = src_api.GetPrim()
    src_shader = UsdShade.Shader(src_prim)
    sid = str(src_shader.GetIdAttr().Get() or "")

    if "Transform2d" in sid:
        s_in = src_shader.GetInput("scale")
        r_in = src_shader.GetInput("rotation")
        t_in = src_shader.GetInput("translation")
        if s_in and s_in.Get() is not None:
            sv = s_in.Get()
            scale = (float(sv[0]), float(sv[1]))
        if r_in and r_in.Get() is not None:
            rotation = float(r_in.Get())
        if t_in and t_in.Get() is not None:
            tv = t_in.Get()
            translation = (float(tv[0]), float(tv[1]))

        in_conn = src_shader.GetInput("in")
        if in_conn and in_conn.HasConnectedSource():
            reader_api, _, _ = in_conn.GetConnectedSource()
            reader_shader = UsdShade.Shader(reader_api.GetPrim())
            v_in = reader_shader.GetInput("varname")
            if v_in and v_in.Get() is not None:
                varname = str(v_in.Get())
    elif "PrimvarReader" in sid:
        v_in = src_shader.GetInput("varname")
        if v_in and v_in.Get() is not None:
            varname = str(v_in.Get())

    return scale, rotation, translation, varname


def _extract_material(mat: UsdShade.Material | None) -> tuple[trimesh.visual.material.PBRMaterial, dict]:
    """Convert a UsdShade.Material (UsdPreviewSurface or OmniPBR fallback) into trimesh PBRMaterial."""
    info = {
        "uv_scale": (1.0, 1.0),
        "uv_rotation": 0.0,
        "uv_translation": (0.0, 0.0),
        "uv_varname": None,
    }
    if mat is None or not mat.GetPrim().IsValid():
        pbr = trimesh.visual.material.PBRMaterial(
            name="default_neutral",
            baseColorFactor=[0.75, 0.75, 0.75, 1.0],
            metallicFactor=0.05,
            roughnessFactor=0.65,
            doubleSided=True,
        )
        return pbr, info

    mat_name = mat.GetPrim().GetName()
    base_tex: Image.Image | None = None
    has_alpha_mask = False
    orm_tex: Image.Image | None = None
    base_color = [0.75, 0.75, 0.75, 1.0]
    color_authored = False
    roughness = 0.65
    metallic = 0.05
    opacity = 1.0

    # 1. Inspect UsdPreviewSurface
    surf_out = mat.GetSurfaceOutput()
    if surf_out and surf_out.HasConnectedSource():
        src_api, _, _ = surf_out.GetConnectedSource()
        shader = UsdShade.Shader(src_api.GetPrim())

        # diffuseColor
        dc_in = shader.GetInput("diffuseColor")
        if dc_in:
            if dc_in.HasConnectedSource():
                tex_api, _, _ = dc_in.GetConnectedSource()
                tex_shader = UsdShade.Shader(tex_api.GetPrim())
                f_in = tex_shader.GetInput("file")
                if f_in:
                    tex_path = _resolve_asset_path(f_in.Get(), tex_shader.GetPrim())
                    if tex_path is not None:
                        base_tex, has_alpha_mask = _load_pil_image(tex_path)
                        s, r, t, vname = _extract_uv_transform(tex_shader)
                        info["uv_scale"] = s
                        info["uv_rotation"] = r
                        info["uv_translation"] = t
                        info["uv_varname"] = vname
            elif dc_in.Get() is not None:
                c = dc_in.Get()
                base_color = [float(c[0]), float(c[1]), float(c[2]), 1.0]
                color_authored = True

        # opacity
        op_in = shader.GetInput("opacity")
        if op_in and not op_in.HasConnectedSource() and op_in.Get() is not None:
            opacity = float(op_in.Get())

        # roughness
        r_in = shader.GetInput("roughness")
        if r_in:
            if r_in.HasConnectedSource():
                tex_api, _, _ = r_in.GetConnectedSource()
                tex_shader = UsdShade.Shader(tex_api.GetPrim())
                f_in = tex_shader.GetInput("file")
                if f_in:
                    orm_path = _resolve_asset_path(f_in.Get(), tex_shader.GetPrim())
                    if orm_path is not None and orm_tex is None:
                        orm_tex, _ = _load_pil_image(orm_path, keep_alpha_if_masked=False)
                        if info["uv_varname"] is None and base_tex is None:
                            s, rot, tr, vname = _extract_uv_transform(tex_shader)
                            info["uv_scale"] = s
                            info["uv_rotation"] = rot
                            info["uv_translation"] = tr
                            info["uv_varname"] = vname
            elif r_in.Get() is not None:
                roughness = float(r_in.Get())

        # metallic
        m_in = shader.GetInput("metallic")
        if m_in:
            if m_in.HasConnectedSource():
                tex_api, _, _ = m_in.GetConnectedSource()
                tex_shader = UsdShade.Shader(tex_api.GetPrim())
                f_in = tex_shader.GetInput("file")
                if f_in:
                    orm_path = _resolve_asset_path(f_in.Get(), tex_shader.GetPrim())
                    if orm_path is not None and orm_tex is None:
                        orm_tex, _ = _load_pil_image(orm_path, keep_alpha_if_masked=False)
            elif m_in.Get() is not None:
                metallic = float(m_in.Get())

    # 2. Fallback / supplement from OmniPBR MDL shader if texture or scalar missing
    mdl_out = mat.GetSurfaceOutput("mdl")
    if mdl_out and mdl_out.HasConnectedSource():
        mdl_api, _, _ = mdl_out.GetConnectedSource()
        mdl_shader = UsdShade.Shader(mdl_api.GetPrim())
        if base_tex is None:
            dt_in = mdl_shader.GetInput("diffuse_texture")
            if dt_in and dt_in.Get() is not None:
                tex_path = _resolve_asset_path(dt_in.Get(), mdl_shader.GetPrim())
                if tex_path is not None:
                    base_tex, has_alpha_mask = _load_pil_image(tex_path)
            if base_tex is None and not color_authored:
                dc_const = mdl_shader.GetInput("diffuse_color_constant")
                if dc_const and dc_const.Get() is not None:
                    c = dc_const.Get()
                    base_color = [float(c[0]), float(c[1]), float(c[2]), 1.0]
                    color_authored = True
        rr_in = mdl_shader.GetInput("reflection_roughness_constant")
        if rr_in and rr_in.Get() is not None and orm_tex is None:
            roughness = float(rr_in.Get())
        mc_in = mdl_shader.GetInput("metallic_constant")
        if mc_in and mc_in.Get() is not None and orm_tex is None:
            metallic = float(mc_in.Get())

    # Prevent solid-black unmapped materials; lift near-black painted metal slightly so Ogre2 shows shading
    if base_tex is not None:
        base_color = [1.0, 1.0, 1.0, opacity]
    else:
        if (not color_authored) or (
            max(base_color[:3]) < 0.01
            and not any(k in mat_name.lower() for k in ("black", "dark", "rubber", "tire", "charcoal", "obsidian"))
        ):
            base_color = [0.75, 0.75, 0.75, opacity]
        else:
            if max(base_color[:3]) < 0.08 and "rubber" not in mat_name.lower():
                base_color = [max(0.08, base_color[0]), max(0.08, base_color[1]), max(0.09, base_color[2]), opacity]
            else:
                base_color[3] = opacity

    if orm_tex is not None:
        roughness_factor = 1.0
        metallic_factor = 1.0
    else:
        roughness_factor = float(np.clip(roughness, 0.08, 1.0))
        metallic_factor = float(np.clip(metallic, 0.0, 1.0))

    alpha_mode = None
    alpha_cutoff = None
    if opacity < 0.98:
        alpha_mode = "BLEND"
    elif has_alpha_mask:
        alpha_mode = "MASK"
        alpha_cutoff = 0.5

    pbr = trimesh.visual.material.PBRMaterial(
        name=mat_name,
        baseColorTexture=base_tex,
        baseColorFactor=base_color,
        metallicFactor=metallic_factor,
        roughnessFactor=roughness_factor,
        metallicRoughnessTexture=orm_tex,
        doubleSided=True,
        alphaMode=alpha_mode,
        alphaCutoff=alpha_cutoff,
    )
    return pbr, info


def _resolve_bound_material(prim: Usd.Prim) -> UsdShade.Material | None:
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat and mat.GetPrim().IsValid():
        return mat
    cur = prim.GetParent()
    while cur and cur.IsValid():
        mat, _ = UsdShade.MaterialBindingAPI(cur).ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            return mat
        cur = cur.GetParent()
    return None


def _read_uv_corners(
    mesh_prim: Usd.Prim,
    preferred_name: str | None,
    face_counts: np.ndarray,
    face_indices: np.ndarray,
    num_pts: int,
) -> np.ndarray | None:
    pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
    candidates = []
    if preferred_name:
        candidates.append(preferred_name)
    for fallback in ("st", "st0", "UVMap", "uv", "map1"):
        if fallback not in candidates:
            candidates.append(fallback)

    pv = None
    for cname in candidates:
        cand = pv_api.GetPrimvar(cname)
        if cand and cand.HasValue():
            pv = cand
            break
    if pv is None:
        return None

    raw_vals = pv.Get()
    if raw_vals is None or len(raw_vals) == 0:
        return None
    vals = np.array(raw_vals, dtype=np.float32)
    if vals.ndim == 1:
        return None
    vals = vals[:, :2]

    indices = None
    if pv.IsIndexed():
        idx_arr = pv.GetIndices()
        if idx_arr is not None and len(idx_arr) > 0:
            indices = np.array(idx_arr, dtype=np.int64)

    interp = pv.GetInterpolation()
    n_corners = len(face_indices)
    n_faces = len(face_counts)

    if interp == UsdGeom.Tokens.faceVarying or (
        (indices is not None and len(indices) == n_corners) or (indices is None and len(vals) == n_corners)
    ):
        if indices is not None and len(indices) == n_corners:
            safe = np.clip(indices, 0, len(vals) - 1)
            return vals[safe]
        if len(vals) == n_corners:
            return vals
    if interp == UsdGeom.Tokens.vertex or (
        (indices is not None and len(indices) == num_pts) or (indices is None and len(vals) == num_pts)
    ):
        if indices is not None and len(indices) == num_pts:
            safe_v = np.clip(face_indices, 0, len(indices) - 1)
            return vals[np.clip(indices[safe_v], 0, len(vals) - 1)]
        if len(vals) == num_pts:
            return vals[np.clip(face_indices, 0, len(vals) - 1)]
    if interp == UsdGeom.Tokens.uniform or (
        (indices is not None and len(indices) == n_faces) or (indices is None and len(vals) == n_faces)
    ):
        face_ids = np.repeat(np.arange(n_faces, dtype=np.int64), face_counts)
        if indices is not None and len(indices) == n_faces:
            return vals[np.clip(indices[face_ids], 0, len(vals) - 1)]
        if len(vals) == n_faces:
            return vals[face_ids]
    if interp == UsdGeom.Tokens.constant or len(vals) == 1:
        return np.repeat(vals[:1], n_corners, axis=0)
    return None


def _apply_uv_transform(uv: np.ndarray, info: dict) -> np.ndarray:
    sx, sy = info["uv_scale"]
    rot = info["uv_rotation"]
    tx, ty = info["uv_translation"]
    out = uv.astype(np.float32, copy=True)
    out[:, 0] *= sx
    out[:, 1] *= sy
    if abs(rot) > 1e-6:
        rad = math.radians(rot)
        c, s = math.cos(rad), math.sin(rad)
        x = out[:, 0] * c - out[:, 1] * s
        y = out[:, 0] * s + out[:, 1] * c
        out[:, 0] = x
        out[:, 1] = y
    out[:, 0] += tx
    out[:, 1] += ty
    return out


def _extract_mesh_groups(
    mesh_prim: Usd.Prim,
    xf_cache: UsdGeom.XformCache,
    meters_per_unit: float,
    up_axis: str,
    mat_cache: dict[str, tuple[trimesh.visual.material.PBRMaterial, dict]],
) -> list[trimesh.Trimesh]:
    mesh = UsdGeom.Mesh(mesh_prim)
    pts_attr = mesh.GetPointsAttr().Get()
    counts_attr = mesh.GetFaceVertexCountsAttr().Get()
    indices_attr = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts_attr or not counts_attr or not indices_attr:
        return []

    pts_local = np.array(pts_attr, dtype=np.float64)
    face_counts = np.array(counts_attr, dtype=np.int64)
    face_indices = np.array(indices_attr, dtype=np.int64)
    if len(pts_local) == 0 or len(face_counts) == 0:
        return []

    M = _as_np_mat(xf_cache.GetLocalToWorldTransform(mesh_prim))
    pts_world = (pts_local @ M[:3, :3] + M[3, :3]) * meters_per_unit
    if up_axis.upper() == "Y":
        pts_world = _y_up_to_z_up_points(pts_world)

    orient = mesh.GetOrientationAttr().Get()
    flip_winding = (orient == UsdGeom.Tokens.leftHanded) ^ (np.linalg.det(M[:3, :3]) < 0.0)

    n_faces = len(face_counts)
    default_mat = _resolve_bound_material(mesh_prim)
    face_mat_paths: list[str] = [str(default_mat.GetPath()) if default_mat else "" for _ in range(n_faces)]
    mat_by_path: dict[str, UsdShade.Material | None] = {
        (str(default_mat.GetPath()) if default_mat else ""): default_mat
    }

    for child in mesh_prim.GetChildren():
        if not child.IsA(UsdGeom.Subset):
            continue
        subset = UsdGeom.Subset(child)
        fam = subset.GetFamilyNameAttr().Get()
        if fam and str(fam) != "materialBind":
            continue
        sub_idx = subset.GetIndicesAttr().Get()
        if not sub_idx:
            continue
        sub_mat = _resolve_bound_material(child)
        if sub_mat is None:
            continue
        mpath = str(sub_mat.GetPath())
        mat_by_path[mpath] = sub_mat
        for f_id in sub_idx:
            if 0 <= int(f_id) < n_faces:
                face_mat_paths[int(f_id)] = mpath

    # Precompute corner offset per face and fan-triangulate per material group
    offsets = np.zeros(n_faces, dtype=np.int64)
    if n_faces > 1:
        offsets[1:] = np.cumsum(face_counts[:-1])

    grouped_faces: dict[str, list[int]] = {}
    for fi, mpath in enumerate(face_mat_paths):
        grouped_faces.setdefault(mpath, []).append(fi)

    uv_cache: dict[str | None, np.ndarray | None] = {}
    results: list[trimesh.Trimesh] = []

    for mpath, f_list in grouped_faces.items():
        if mpath not in mat_cache:
            mat_cache[mpath] = _extract_material(mat_by_path.get(mpath))
        pbr_mat, mat_info = mat_cache[mpath]

        tri_vids = []
        tri_cids = []
        for fi in f_list:
            k = int(face_counts[fi])
            if k < 3:
                continue
            c0 = int(offsets[fi])
            for i in range(1, k - 1):
                c1 = c0 + i
                c2 = c0 + i + 1
                if flip_winding:
                    tri_vids.append((face_indices[c0], face_indices[c2], face_indices[c1]))
                    tri_cids.append((c0, c2, c1))
                else:
                    tri_vids.append((face_indices[c0], face_indices[c1], face_indices[c2]))
                    tri_cids.append((c0, c1, c2))

        if not tri_vids:
            continue

        tri_vids_arr = np.asarray(tri_vids, dtype=np.int64).reshape(-1)
        tri_cids_arr = np.asarray(tri_cids, dtype=np.int64).reshape(-1)
        verts_flat = pts_world[tri_vids_arr].astype(np.float32)

        vname = mat_info["uv_varname"]
        if vname not in uv_cache:
            uv_cache[vname] = _read_uv_corners(mesh_prim, vname, face_counts, face_indices, len(pts_local))
        corner_uvs = uv_cache[vname]

        if corner_uvs is not None:
            uvs_flat = _apply_uv_transform(corner_uvs[tri_cids_arr], mat_info)
        elif pbr_mat.baseColorTexture is not None or pbr_mat.metallicRoughnessTexture is not None:
            uvs_flat = verts_flat[:, :2].astype(np.float32)
        else:
            uvs_flat = None

        # Weld identical (vertex_id, quantized_uv) corners to keep GLB files compact
        if uvs_flat is not None:
            uv_q = np.round(uvs_flat.astype(np.float64) * 100000.0).astype(np.int64)
            keys = np.column_stack([tri_vids_arr, uv_q[:, 0], uv_q[:, 1]])
            keys_c = np.ascontiguousarray(keys)
            _, uniq_idx, inv_idx = np.unique(
                keys_c.view(np.dtype((np.void, keys_c.strides[0]))).ravel(),
                return_index=True,
                return_inverse=True,
            )
            verts_out = verts_flat[uniq_idx]
            uvs_out = uvs_flat[uniq_idx]
            faces_out = inv_idx.reshape(-1, 3)
        else:
            _, uniq_idx, inv_idx = np.unique(tri_vids_arr, return_index=True, return_inverse=True)
            verts_out = verts_flat[uniq_idx]
            uvs_out = None
            faces_out = inv_idx.reshape(-1, 3)

        tm = trimesh.Trimesh(
            vertices=verts_out,
            faces=faces_out,
            visual=trimesh.visual.TextureVisuals(uv=uvs_out, material=pbr_mat),
            process=False,
        )
        results.append(tm)

    return results


def _extract_cube_mesh(
    cube_prim: Usd.Prim,
    xf_cache: UsdGeom.XformCache,
    meters_per_unit: float,
    up_axis: str,
    mat_cache: dict[str, tuple[trimesh.visual.material.PBRMaterial, dict]],
) -> trimesh.Trimesh:
    cube = UsdGeom.Cube(cube_prim)
    size = float(cube.GetSizeAttr().Get() or 2.0)
    box = trimesh.creation.box(extents=[size, size, size])
    M = _as_np_mat(xf_cache.GetLocalToWorldTransform(cube_prim))
    pts = (box.vertices @ M[:3, :3] + M[3, :3]) * meters_per_unit
    if up_axis.upper() == "Y":
        pts = _y_up_to_z_up_points(pts)
    faces = box.faces.copy()
    if np.linalg.det(M[:3, :3]) < 0.0:
        faces = faces[:, [0, 2, 1]]

    mat = _resolve_bound_material(cube_prim)
    mpath = str(mat.GetPath()) if mat else ""
    if mpath not in mat_cache:
        mat_cache[mpath] = _extract_material(mat)
    pbr_mat, _ = mat_cache[mpath]

    # Simple world-scaled box UVs
    uv = pts[:, :2].astype(np.float32)
    return trimesh.Trimesh(
        vertices=pts.astype(np.float32),
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=pbr_mat),
        process=False,
    )


def extract_stage_meshes(
    stage: Usd.Stage,
    root_prim: Usd.Prim | None = None,
    skip_subtrees: set[str] | None = None,
) -> list[trimesh.Trimesh]:
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat_cache: dict[str, tuple[trimesh.visual.material.PBRMaterial, dict]] = {}
    meshes: list[trimesh.Trimesh] = []

    start_prim = root_prim if root_prim is not None else stage.GetPseudoRoot()
    it = iter(Usd.PrimRange(start_prim, Usd.TraverseInstanceProxies()))
    for prim in it:
        p_str = str(prim.GetPath())
        if skip_subtrees and any(p_str == s or p_str.startswith(s + "/") for s in skip_subtrees):
            it.PruneChildren()
            continue
        if prim.IsA(UsdGeom.Imageable):
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                it.PruneChildren()
                continue
            if img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                it.PruneChildren()
                continue
        if prim.IsA(UsdGeom.Mesh):
            meshes.extend(_extract_mesh_groups(prim, xf_cache, meters_per_unit, up_axis, mat_cache))
        elif prim.IsA(UsdGeom.Cube):
            meshes.append(_extract_cube_mesh(prim, xf_cache, meters_per_unit, up_axis, mat_cache))
    return meshes


def _decompose_hollow_or_box(
    sub_pts: np.ndarray,
    z_lo: float,
    z_hi: float,
    cell_m: float = 0.25,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """If a connected component is large and hollow (like a U-curtain or rack), split into strip boxes."""
    lo = np.array([sub_pts[:, 0].min(), sub_pts[:, 1].min(), z_lo], dtype=np.float64)
    hi = np.array([sub_pts[:, 0].max(), sub_pts[:, 1].max(), z_hi], dtype=np.float64)
    dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if max(dx, dy) > 1.5 and min(dx, dy) > 1.2:
        nx = max(1, int(math.ceil(dx / cell_m)))
        ny = max(1, int(math.ceil(dy / cell_m)))
        grid = np.zeros((nx, ny), dtype=bool)
        gx = np.clip(((sub_pts[:, 0] - lo[0]) / max(dx, 1e-6) * nx).astype(int), 0, nx - 1)
        gy = np.clip(((sub_pts[:, 1] - lo[1]) / max(dy, 1e-6) * ny).astype(int), 0, ny - 1)
        grid[gx, gy] = True
        fill_ratio = float(grid.mean())
        if fill_ratio < 0.55:
            # Merge occupied runs along X per row, then merge identical X-spans across Y
            strips: list[tuple[int, int, int, int]] = []
            for iy in range(ny):
                ix = 0
                while ix < nx:
                    if not grid[ix, iy]:
                        ix += 1
                        continue
                    x0 = ix
                    while ix < nx and grid[ix, iy]:
                        ix += 1
                    strips.append((x0, ix, iy, iy + 1))
            merged: list[list[int]] = []
            for x0, x1, y0, y1 in sorted(strips, key=lambda s: (s[0], s[1], s[2])):
                if merged and merged[-1][0] == x0 and merged[-1][1] == x1 and merged[-1][3] == y0:
                    merged[-1][3] = y1
                else:
                    merged.append([x0, x1, y0, y1])
            if 1 <= len(merged) <= 6:
                boxes = []
                for x0, x1, y0, y1 in merged:
                    blo = np.array([lo[0] + x0 * (dx / nx), lo[1] + y0 * (dy / ny), z_lo], dtype=np.float64)
                    bhi = np.array([lo[0] + x1 * (dx / nx), lo[1] + y1 * (dy / ny), z_hi], dtype=np.float64)
                    boxes.append((blo, bhi))
                return boxes
    for k in range(3):
        if hi[k] - lo[k] < 0.03:
            mid = 0.5 * (lo[k] + hi[k])
            lo[k] = mid - 0.015
            hi[k] = mid + 0.015
    return [(lo, hi)]


def _connected_xy_boxes(pts: np.ndarray, z_lo: float, z_hi: float, cell_m: float = 0.14) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cluster points inside [z_lo, z_hi] into XY connected components and return tight 3D boxes."""
    if len(pts) < 6:
        return []
    bmin_xy = pts[:, :2].min(axis=0)
    gx = np.floor((pts[:, 0] - bmin_xy[0]) / cell_m).astype(np.int32)
    gy = np.floor((pts[:, 1] - bmin_xy[1]) / cell_m).astype(np.int32)
    occupied: dict[tuple[int, int], list[int]] = {}
    for idx, (cx, cy) in enumerate(zip(gx, gy)):
        occupied.setdefault((int(cx), int(cy)), []).append(idx)

    visited: set[tuple[int, int]] = set()
    boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for cell in occupied:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        comp_indices = []
        while stack:
            cx, cy = stack.pop()
            comp_indices.extend(occupied[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in occupied and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        sub = pts[comp_indices]
        boxes.extend(_decompose_hollow_or_box(sub, z_lo, z_hi))
    return boxes


def compute_collision_boxes(meshes: list[trimesh.Trimesh], max_boxes: int = 8) -> list[tuple[list[float], list[float]]]:
    """Generate tight collision primitive boxes ([center], [size]) from extracted visual geometry."""
    verts = np.vstack([m.vertices for m in meshes if len(m.vertices) > 0])
    bmin = verts.min(axis=0).astype(np.float64)
    bmax = verts.max(axis=0).astype(np.float64)
    dims = np.maximum(bmax - bmin, 0.04)

    # For tall assets (racks, tables, desks, beds, carts), split lower LiDAR band (<=0.50m) from upper structure
    h = float(dims[2])
    if h >= 0.65:
        split_z = min(bmin[2] + 0.50, bmin[2] + 0.55 * h)
        low_pts = verts[(verts[:, 2] >= bmin[2] + 0.02) & (verts[:, 2] <= split_z)]
        hi_pts = verts[verts[:, 2] > split_z]
        low_boxes = _connected_xy_boxes(low_pts, float(bmin[2]), float(split_z), cell_m=0.14) if len(low_pts) >= 8 else []
        hi_boxes = _connected_xy_boxes(hi_pts, float(split_z), float(bmax[2]), cell_m=0.28) if len(hi_pts) >= 8 else []
        combined = low_boxes + hi_boxes
        if 1 <= len(combined) <= max_boxes:
            out = []
            for lo, hi in combined:
                c = 0.5 * (lo + hi)
                s = np.maximum(hi - lo, 0.03)
                out.append(([round(float(x), 4) for x in c], [round(float(x), 4) for x in s]))
            return out

    center = 0.5 * (bmin + bmax)
    return [([round(float(x), 4) for x in center], [round(float(x), 4) for x in dims])]


def write_static_model(
    model_dir: Path,
    model_name: str,
    glb_rel: str,
    collisions: list[tuple[list[float], list[float]]],
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    config_xml = (
        '<?xml version="1.0"?>\n'
        "<model>\n"
        f"  <name>{model_name}</name>\n"
        "  <version>1.0</version>\n"
        '  <sdf version="1.9">model.sdf</sdf>\n'
        "  <description>Converted from OpenUSD via usd2gz.py</description>\n"
        "</model>\n"
    )
    (model_dir / "model.config").write_text(config_xml, encoding="utf-8")

    col_blocks = []
    for idx, (c, s) in enumerate(collisions):
        col_blocks.append(
            f'      <collision name="col_{idx}">\n'
            f"        <pose>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 0 0 0</pose>\n"
            "        <geometry>\n"
            "          <box>\n"
            f"            <size>{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}</size>\n"
            "          </box>\n"
            "        </geometry>\n"
            "      </collision>"
        )

    sdf_xml = (
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        f'  <model name="{model_name}">\n'
        "    <static>true</static>\n"
        '    <link name="link">\n'
        + "\n".join(col_blocks)
        + "\n"
        '      <visual name="visual">\n'
        "        <geometry>\n"
        "          <mesh>\n"
        f"            <uri>model://{model_name}/{glb_rel}</uri>\n"
        "          </mesh>\n"
        "        </geometry>\n"
        "      </visual>\n"
        "    </link>\n"
        "  </model>\n"
        "</sdf>\n"
    )
    (model_dir / "model.sdf").write_text(sdf_xml, encoding="utf-8")


def convert_single_asset(pkg: str, usd_rel: str, models_dir: Path) -> dict:
    usd_path = ASSETS_DIR / usd_rel
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Cannot open {usd_path}")

    meshes = extract_stage_meshes(stage)
    if not meshes:
        raise RuntimeError(f"No visual meshes extracted from {usd_path}")

    model_dir = models_dir / pkg
    meshes_dir = model_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    glb_path = meshes_dir / f"{pkg}.glb"

    scene = trimesh.Scene(meshes)
    scene.export(str(glb_path))
    if not glb_path.exists() or glb_path.stat().st_size < 500:
        raise RuntimeError(f"GLB export failed or empty for {pkg}")

    collisions = compute_collision_boxes(meshes)
    write_static_model(model_dir, pkg, f"meshes/{pkg}.glb", collisions)

    return {
        "pkg": pkg,
        "submeshes": len(meshes),
        "glb_kb": glb_path.stat().st_size / 1024.0,
        "col_boxes": len(collisions),
    }


def convert_all_assets(models_dir: Path, force: bool = False) -> int:
    if not ASSETS_META.exists():
        print(f"Missing {ASSETS_META}. Run probe_simready.py first.", file=sys.stderr)
        return 1
    meta = json.loads(ASSETS_META.read_text(encoding="utf-8"))
    failures = []
    for idx, (pkg, info) in enumerate(sorted(meta.items()), 1):
        if not force and (models_dir / pkg / "model.sdf").exists():
            continue
        try:
            res = convert_single_asset(pkg, info["usd"], models_dir)
            print(
                f"[{idx:02d}/{len(meta)}] {pkg:40s} submeshes={res['submeshes']:3d} "
                f"cols={res['col_boxes']} glb={res['glb_kb']:7.1f}KB"
            )
        except Exception as exc:
            failures.append(f"{pkg}: {exc}")
            print(f"[ERR] {pkg}: {exc}", file=sys.stderr)
    if failures:
        print(f"\nFailed assets ({len(failures)}):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    return 0


def _detect_simready_pkg(prim: Usd.Prim, known_pkgs: set[str]) -> str | None:
    refs = prim.GetMetadata("references")
    if refs:
        for item in refs.GetAddedOrExplicitItems():
            ap = item.assetPath.replace("\\", "/")
            for pkg in known_pkgs:
                if f"/{pkg}/" in ap or ap.startswith(f"{pkg}/") or f"/{pkg}/simready_usd/" in ap:
                    return pkg
    # Also check prim stack layers
    for spec in prim.GetPrimStack():
        real = (spec.layer.realPath or "").replace("\\", "/")
        for pkg in known_pkgs:
            if f"/{pkg}/simready_usd/" in real:
                return pkg
    return None


def _matrix_to_pose(M_np: np.ndarray, meters_per_unit: float, up_axis: str) -> tuple[list[float], list[float]]:
    """Extract (xyz_m, scale, rpy_rad) from row-vector matrix M_np."""
    t = M_np[3, :3] * meters_per_unit
    R_raw = M_np[:3, :3].T  # column-vector rotation * scale
    sx = float(np.linalg.norm(R_raw[:, 0]))
    sy = float(np.linalg.norm(R_raw[:, 1]))
    sz = float(np.linalg.norm(R_raw[:, 2]))
    R = np.column_stack([
        R_raw[:, 0] / max(sx, 1e-12),
        R_raw[:, 1] / max(sy, 1e-12),
        R_raw[:, 2] / max(sz, 1e-12),
    ])
    if up_axis.upper() == "Y":
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        t = Rx @ t
        R = Rx @ R @ Rx.T
        sx, sy, sz = sx, sz, sy

    if np.linalg.det(R) < 0:
        R[:, 0] *= -1.0
    rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=False)
    pose = [float(t[0]), float(t[1]), float(t[2]), float(rpy[0]), float(rpy[1]), float(rpy[2])]
    return pose, [sx, sy, sz]


def _extract_lights_xml(stage: Usd.Stage, meters_per_unit: float, up_axis: str) -> list[str]:
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lights_xml = []
    idx = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DistantLight):
            dl = UsdLux.DistantLight(prim)
            M = _as_np_mat(xf_cache.GetLocalToWorldTransform(prim))
            # Local light direction in USD is -Z (0, 0, -1)
            local_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            d = local_dir @ M[:3, :3]
            if up_axis.upper() == "Y":
                d = np.array([d[0], -d[2], d[1]])
            norm = float(np.linalg.norm(d))
            if norm > 1e-6:
                d = d / norm
            col = dl.GetColorAttr().Get() or Gf.Vec3f(1.0, 0.98, 0.95)
            intensity = float(dl.GetIntensityAttr().Get() or 1.0)
            scale = min(0.58, max(0.35, intensity * 0.55))
            r, g, b = [min(1.0, float(col[k]) * scale) for k in range(3)]
            name = prim.GetName() or f"sun_{idx}"
            idx += 1
            lights_xml.append(
                f'    <light type="directional" name="{name}">\n'
                "      <cast_shadows>true</cast_shadows>\n"
                "      <pose>0 0 12 0 0 0</pose>\n"
                f"      <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>\n"
                "      <specular>0.15 0.15 0.15 1</specular>\n"
                "      <attenuation><range>1000</range><constant>0.9</constant><linear>0.01</linear><quadratic>0.001</quadratic></attenuation>\n"
                f"      <direction>{d[0]:.4f} {d[1]:.4f} {d[2]:.4f}</direction>\n"
                "    </light>"
            )
        elif prim.IsA(UsdLux.SphereLight) or prim.IsA(UsdLux.RectLight) or prim.IsA(UsdLux.DiskLight):
            M = _as_np_mat(xf_cache.GetLocalToWorldTransform(prim))
            pose, _ = _matrix_to_pose(M, meters_per_unit, up_axis)
            lb = UsdLux.BoundableLightBase(prim)
            col = lb.GetColorAttr().Get() or Gf.Vec3f(1.0, 0.97, 0.92)
            r, g, b = [min(1.0, float(col[k]) * 0.22) for k in range(3)]
            name = f"pt_{prim.GetName()}_{idx}"
            idx += 1
            lights_xml.append(
                f'    <light type="point" name="{name}">\n'
                "      <cast_shadows>false</cast_shadows>\n"
                f"      <pose>{pose[0]:.4f} {pose[1]:.4f} {pose[2]:.4f} 0 0 0</pose>\n"
                f"      <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>\n"
                "      <specular>0.08 0.08 0.08 1</specular>\n"
                "      <attenuation><range>14</range><constant>0.6</constant><linear>0.06</linear><quadratic>0.01</quadratic></attenuation>\n"
                "    </light>"
            )
    if not lights_xml:
        lights_xml.append(
            '    <light type="directional" name="default_sun">\n'
            "      <cast_shadows>true</cast_shadows>\n"
            "      <pose>0 0 12 0 0 0</pose>\n"
            "      <diffuse>0.95 0.95 0.92 1</diffuse>\n"
            "      <specular>0.25 0.25 0.25 1</specular>\n"
            "      <direction>-0.35 -0.25 -0.90</direction>\n"
            "    </light>"
        )
    return lights_xml


def _arch_box_collisions(
    stage: Usd.Stage,
    meters_per_unit: float,
    up_axis: str,
    skip_subtrees: set[str],
) -> list[tuple[list[float], list[float]]]:
    """Compute exact tight collision boxes for non-SimReady architectural meshes/cubes."""
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    boxes: list[tuple[list[float], list[float]]] = []

    it = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
    for prim in it:
        p_str = str(prim.GetPath())
        if any(p_str == s or p_str.startswith(s + "/") for s in skip_subtrees):
            it.PruneChildren()
            continue
        if prim.IsA(UsdGeom.Imageable):
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                it.PruneChildren()
                continue
            if img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                it.PruneChildren()
                continue

        if prim.GetName().startswith(("NoCol_", "Decor_")):
            continue
        pts_local = None
        if prim.IsA(UsdGeom.Mesh):
            raw = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if raw:
                pts_local = np.array(raw, dtype=np.float64)
        elif prim.IsA(UsdGeom.Cube):
            sz = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
            pts_local = trimesh.creation.box(extents=[sz, sz, sz]).vertices

        if pts_local is None or len(pts_local) == 0:
            continue

        M = _as_np_mat(xf_cache.GetLocalToWorldTransform(prim))
        pts_w = (pts_local @ M[:3, :3] + M[3, :3]) * meters_per_unit
        if up_axis.upper() == "Y":
            pts_w = _y_up_to_z_up_points(pts_w)
        lo = pts_w.min(axis=0)
        hi = pts_w.max(axis=0)
        c = 0.5 * (lo + hi)
        s = np.maximum(hi - lo, 0.02)
        boxes.append(([round(float(x), 4) for x in c], [round(float(x), 4) for x in s]))
    return boxes


def convert_world(usd_path: Path, sdf_out: Path, models_dir: Path) -> None:
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD world {usd_path}")

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    world_name = sdf_out.stem

    known_pkgs: set[str] = set()
    if ASSETS_META.exists():
        known_pkgs = set(json.loads(ASSETS_META.read_text(encoding="utf-8")).keys())

    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    simready_refs: list[tuple[str, str, list[float], list[float]]] = []
    skip_subtrees: set[str] = set()

    it = iter(Usd.PrimRange(stage.GetPseudoRoot()))
    for prim in it:
        pkg = _detect_simready_pkg(prim, known_pkgs)
        if pkg is not None:
            p_str = str(prim.GetPath())
            M = _as_np_mat(xf_cache.GetLocalToWorldTransform(prim))
            pose, scale = _matrix_to_pose(M, meters_per_unit, up_axis)
            simready_refs.append((prim.GetName(), pkg, pose, scale))
            skip_subtrees.add(p_str)
            it.PruneChildren()

    includes_xml: list[str] = []

    # Export non-SimReady geometry (walls, floor, partitions, rafters, or arbitrary USD geometry)
    struct_meshes = extract_stage_meshes(stage, skip_subtrees=skip_subtrees)
    if struct_meshes:
        struct_name = f"{world_name}_structure"
        struct_dir = models_dir / struct_name
        (struct_dir / "meshes").mkdir(parents=True, exist_ok=True)
        struct_glb = struct_dir / "meshes" / f"{struct_name}.glb"
        trimesh.Scene(struct_meshes).export(str(struct_glb))
        arch_cols = _arch_box_collisions(stage, meters_per_unit, up_axis, skip_subtrees)
        if not arch_cols:
            arch_cols = compute_collision_boxes(struct_meshes, max_boxes=16)
        write_static_model(struct_dir, struct_name, f"meshes/{struct_name}.glb", arch_cols)
        includes_xml.append(
            "    <include>\n"
            f"      <uri>model://{struct_name}</uri>\n"
            f"      <name>{struct_name}</name>\n"
            "      <pose>0 0 0 0 0 0</pose>\n"
            "    </include>"
        )

    used_names: dict[str, int] = {}
    for inst_name, pkg, pose, scale in simready_refs:
        if not (models_dir / pkg / "model.sdf").exists():
            meta = json.loads(ASSETS_META.read_text(encoding="utf-8"))
            convert_single_asset(pkg, meta[pkg]["usd"], models_dir)

        cnt = used_names.get(inst_name, 0)
        used_names[inst_name] = cnt + 1
        final_name = inst_name if cnt == 0 else f"{inst_name}_{cnt}"

        if np.allclose(scale, [1.0, 1.0, 1.0], atol=2e-3):
            uri = f"model://{pkg}"
        else:
            # Handle non-unit scale in general USD scenes by writing a scaled model variant
            s_tag = f"{scale[0]:.3f}_{scale[1]:.3f}_{scale[2]:.3f}".replace(".", "p")
            scaled_name = f"{pkg}_s_{s_tag}"
            scaled_dir = models_dir / scaled_name
            if not (scaled_dir / "model.sdf").exists():
                meta = json.loads(ASSETS_META.read_text(encoding="utf-8"))
                usd_src = ASSETS_DIR / meta[pkg]["usd"]
                sub_stage = Usd.Stage.Open(str(usd_src))
                sub_meshes = extract_stage_meshes(sub_stage)
                for sm in sub_meshes:
                    sm.apply_scale(scale)
                (scaled_dir / "meshes").mkdir(parents=True, exist_ok=True)
                trimesh.Scene(sub_meshes).export(str(scaled_dir / "meshes" / f"{scaled_name}.glb"))
                write_static_model(scaled_dir, scaled_name, f"meshes/{scaled_name}.glb", compute_collision_boxes(sub_meshes))
            uri = f"model://{scaled_name}"

        includes_xml.append(
            "    <include>\n"
            f"      <uri>{uri}</uri>\n"
            f"      <name>{final_name}</name>\n"
            f"      <pose>{pose[0]:.4f} {pose[1]:.4f} {pose[2]:.4f} {pose[3]:.4f} {pose[4]:.4f} {pose[5]:.4f}</pose>\n"
            "    </include>"
        )

    lights_xml = _extract_lights_xml(stage, meters_per_unit, up_axis)

    sdf_text = (
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        f'  <world name="{world_name}">\n'
        '    <physics name="1ms" type="ignored">\n'
        "      <max_step_size>0.002</max_step_size>\n"
        "      <real_time_factor>1.0</real_time_factor>\n"
        "    </physics>\n"
        '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>\n'
        '    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>\n'
        '    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>\n'
        '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">\n'
        "      <render_engine>ogre2</render_engine>\n"
        "    </plugin>\n"
        '    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "\n"
        "    <scene>\n"
        "      <ambient>0.28 0.28 0.28 1.0</ambient>\n"
        "      <background>0.74 0.81 0.88 1.0</background>\n"
        "      <shadows>true</shadows>\n"
        "      <grid>false</grid>\n"
        "    </scene>\n\n"
        + "\n".join(lights_xml)
        + "\n\n"
        + "\n".join(includes_xml)
        + "\n  </world>\n"
        "</sdf>\n"
    )

    sdf_out.parent.mkdir(parents=True, exist_ok=True)
    sdf_out.write_text(sdf_text, encoding="utf-8")
    # Sanity-parse generated XML
    ET.fromstring(sdf_text)
    print(f"Converted {usd_path.name} -> {sdf_out} (props={len(simready_refs)}, lights={len(lights_xml)})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert OpenUSD worlds/assets to Gazebo Harmonic SDF + GLB")
    parser.add_argument("input_usd", nargs="?", help="Input .usd/.usda/.usdc file")
    parser.add_argument("output_sdf", nargs="?", help="Output .sdf file")
    parser.add_argument("--convert-assets", action="store_true", help="Convert all probed SimReady assets to models/")
    parser.add_argument("--force", action="store_true", help="Force re-converting existing asset models")
    parser.add_argument("--all", action="store_true", help="Convert all usd/*.usda worlds into worlds/*.sdf")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Target Gazebo models directory")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if args.convert_assets:
        rc = convert_all_assets(models_dir, force=args.force)
        if rc != 0:
            return rc
    if args.all:
        usd_files = sorted(USD_DIR.glob("*.usd*"))
        if not usd_files:
            print(f"No USD files in {USD_DIR}", file=sys.stderr)
            return 1
        for u in usd_files:
            convert_world(u, WORLDS_DIR / f"{u.stem}.sdf", models_dir)
    elif args.input_usd and args.output_sdf:
        convert_world(Path(args.input_usd), Path(args.output_sdf), models_dir)
    elif not args.convert_assets:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
