#!/usr/bin/env python3
"""Build 5 architecturally rich, multi-zone OpenUSD worlds from SimReady assets and custom millwork."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_META = BASE_DIR / "assets_meta.json"
ASSETS_DIR = BASE_DIR / "assets_simready"
USD_DIR = BASE_DIR / "usd"
TEX_DIR = USD_DIR / "textures"
WORLDS_DIR = BASE_DIR / "worlds"

SPAWN_CLEAR_RADIUS = 0.55
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _noise(shape: tuple[int, int], seed: int, amp: float) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, amp, size=shape)


def _save_png(name: str, img: Image.Image) -> Path:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    out = TEX_DIR / f"{name}.png"
    img.save(out, optimize=True)
    return out


def _w2p(wx: float, wy: float, W: float, D: float, S: int) -> tuple[int, int]:
    """Convert world XY (centered at 0,0) to top-left PIL pixel coords matching fit UVs."""
    px = int(round((wx + W * 0.5) / W * S))
    py = int(round((D * 0.5 - wy) / D * S))
    return px, py


def _rect_w(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, W: float, D: float, S: int, **kw) -> None:
    px0, py1 = _w2p(min(x0, x1), min(y0, y1), W, D, S)
    px1, py0 = _w2p(max(x0, x1), max(y0, y1), W, D, S)
    draw.rectangle([px0, py0, px1, py1], **kw)


def _line_w(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, W: float, D: float, S: int, fill, width_m: float = 0.08) -> None:
    p0 = _w2p(x0, y0, W, D, S)
    p1 = _w2p(x1, y1, W, D, S)
    w_px = max(2, int(round(width_m / W * S)))
    draw.line([p0, p1], fill=fill, width=w_px)


def generate_textures() -> dict[str, Path]:
    """Generate architectural wall textures, painted floorplan maps, and wall boards."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Shared 512x512 wall textures
    S = 512
    xs = np.arange(S)[None, :, None]
    w_wall = np.full((S, S, 3), [194.0, 200.0, 206.0]) + 9.0 * np.sin(2.0 * math.pi * xs / 32.0) + _noise((S, S, 1), 1, 2.5)
    w_wall[::256, :, :] -= 16.0
    paths["warehouse_wall"] = _save_png("warehouse_wall", Image.fromarray(np.clip(w_wall, 0, 255).astype(np.uint8)))

    h_wall = np.full((S, S, 3), [202.0, 208.0, 212.0]) + _noise((S, S, 1), 2, 2.0)
    h_wall[170:212, :, :] = [78.0, 146.0, 156.0]
    h_wall[212:220, :, :] = [56.0, 114.0, 124.0]
    paths["hospital_wall"] = _save_png("hospital_wall", Image.fromarray(np.clip(h_wall, 0, 255).astype(np.uint8)))

    o_wall = np.full((S, S, 3), [224.0, 220.0, 212.0]) + _noise((S, S, 1), 3, 2.2)
    o_wall[:22, :, :] = [74.0, 82.0, 92.0]
    paths["office_wall"] = _save_png("office_wall", Image.fromarray(np.clip(o_wall, 0, 255).astype(np.uint8)))

    s_wall = np.full((S, S, 3), [182.0, 186.0, 190.0]) + _noise((S, S, 1), 4, 3.5)
    for row in range(0, S, 64):
        s_wall[row : row + 3, :, :] -= 22.0
        off = 64 if (row // 64) % 2 else 0
        for col in range(off, S, 128):
            s_wall[row : min(S, row + 64), col : col + 3, :] -= 22.0
    paths["workshop_wall"] = _save_png("workshop_wall", Image.fromarray(np.clip(s_wall, 0, 255).astype(np.uint8)))

    c_wall = np.full((S, S, 3), [226.0, 214.0, 194.0]) + _noise((S, S, 1), 5, 2.5)
    c_wall[:140, :, :] = [142.0, 108.0, 78.0]
    c_wall[140:148, :, :] = [108.0, 80.0, 54.0]
    paths["cafe_wall"] = _save_png("cafe_wall", Image.fromarray(np.clip(c_wall, 0, 255).astype(np.uint8)))

    # 2. Room-specific 1024x1024 floorplan maps
    F = 1024

    # 01 Warehouse Floor (10.2 x 8.0m)
    W, D = 10.2, 8.0
    arr = np.full((F, F, 3), [140.0, 145.0, 150.0]) + _noise((F, F, 1), 11, 5.0)
    for g in range(0, F, 128):
        arr[g : g + 2, :, :] -= 18.0
        arr[:, g : g + 2, :] -= 18.0
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Subtle darker dock apron on East
    _rect_w(dr, 2.2, -3.9, 5.0, 3.9, W, D, F, fill=(124, 130, 136))
    # Yellow safety aisle loop boundaries
    yellow = (224, 182, 34)
    # Outer robot/forklift loop border
    _line_w(dr, -4.6, -2.55, 2.0, -2.55, W, D, F, yellow, 0.08)
    _line_w(dr, -4.6, 2.45, 2.0, 2.45, W, D, F, yellow, 0.08)
    _line_w(dr, -3.45, -2.55, -3.45, 2.45, W, D, F, yellow, 0.08)
    _line_w(dr, 1.95, -3.4, 1.95, 3.4, W, D, F, yellow, 0.09)
    # Central island pad
    _rect_w(dr, -2.85, -0.75, 0.85, 0.65, W, D, F, outline=yellow, width=5)
    # Crosswalk stripes in East receiving bay
    for sy in np.linspace(-1.6, 1.6, 7):
        _rect_w(dr, 2.35, sy - 0.10, 3.05, sy + 0.10, W, D, F, fill=(220, 184, 48))
    paths["warehouse_floor_map"] = _save_png("warehouse_floor_map", im)

    # 02 Hospital Floor (10.0 x 7.8m)
    W, D = 10.0, 7.8
    arr = np.full((F, F, 3), [194.0, 202.0, 204.0]) + _noise((F, F, 1), 12, 2.5)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Pale clinical blue zones in North Patient Bays
    _rect_w(dr, -4.9, 0.85, -0.25, 3.85, W, D, F, fill=(172, 198, 208))
    _rect_w(dr, 0.25, 0.85, 4.9, 3.85, W, D, F, fill=(172, 198, 208))
    # Warm waiting nook floor in South-West
    _rect_w(dr, -4.9, -3.85, -1.75, -1.95, W, D, F, fill=(196, 188, 174))
    # Tile grid overlay
    for g in range(0, F, 64):
        dr.line([(0, g), (F, g)], fill=(166, 176, 180), width=2)
        dr.line([(g, 0), (g, F)], fill=(166, 176, 180), width=2)
    # Teal wayfinding loop around central nurse hub
    teal = (66, 146, 156)
    _rect_w(dr, -1.70, -1.75, 1.55, 0.15, W, D, F, outline=teal, width=6)
    paths["hospital_floor_map"] = _save_png("hospital_floor_map", im)

    # 03 Office Floor (9.6 x 7.6m) - warm oak + slate carpet island + lounge area rug
    W, D = 9.6, 7.6
    arr = np.full((F, F, 3), [176.0, 140.0, 102.0]) + _noise((F, F, 1), 13, 3.5)
    ys = np.arange(F)[:, None, None]
    arr += 7.0 * np.sin(ys * 0.40)
    for row in range(0, F, 48):
        arr[row : row + 2, :, :] = [126.0, 96.0, 68.0]
        arr[row + 2 : row + 48, :, :] += ((row // 48) % 3 - 1) * 6.0
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Charcoal carpet tile pad under central desk island
    _rect_w(dr, -3.05, -1.45, 0.35, 1.45, W, D, F, fill=(76, 86, 98), outline=(56, 64, 74), width=4)
    # Warm woven area rug under SE lounge
    _rect_w(dr, 1.35, -3.55, 4.65, -0.55, W, D, F, fill=(208, 196, 178), outline=(168, 108, 76), width=8)
    _rect_w(dr, 1.65, -3.25, 4.35, -0.85, W, D, F, outline=(146, 134, 118), width=3)
    # Subtle glass meeting room slate rug
    _rect_w(dr, 1.55, 1.05, 4.35, 3.35, W, D, F, fill=(104, 112, 122), outline=(82, 88, 96), width=4)
    paths["office_floor_map"] = _save_png("office_floor_map", im)

    # 04 Workshop Lab Floor (9.8 x 7.8m) - shop concrete + MoCap arena + hazard tape
    W, D = 9.8, 7.8
    arr = np.full((F, F, 3), [130.0, 136.0, 142.0]) + _noise((F, F, 1), 14, 6.0)
    for g in range(0, F, 96):
        arr[g : g + 2, :, :] -= 16.0
        arr[:, g : g + 2, :] -= 16.0
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # East assembly zone green industrial floor coating
    _rect_w(dr, 1.55, -2.55, 4.75, 2.15, W, D, F, fill=(108, 130, 118), outline=(218, 178, 36), width=5)
    # Central dark matte anti-glare MoCap pad
    _rect_w(dr, -2.85, -1.75, 0.95, 1.45, W, D, F, fill=(68, 74, 82))
    # Yellow-black hazard border around MoCap pad
    _rect_w(dr, -2.85, -1.75, 0.95, 1.45, W, D, F, outline=(228, 184, 34), width=8)
    for hx in np.linspace(-2.80, 0.80, 16):
        _rect_w(dr, hx, -1.78, hx + 0.11, -1.70, W, D, F, fill=(32, 34, 38))
        _rect_w(dr, hx, 1.40, hx + 0.11, 1.48, W, D, F, fill=(32, 34, 38))
    paths["workshop_floor_map"] = _save_png("workshop_floor_map", im)

    # 05 Cafe Lounge Floor (9.2 x 7.4m) - warm oak + barista ceramic tiles + lounge rug
    W, D = 9.2, 7.4
    arr = np.full((F, F, 3), [172.0, 134.0, 96.0]) + _noise((F, F, 1), 15, 3.8)
    ys = np.arange(F)[:, None, None]
    arr += 8.0 * np.sin(ys * 0.42)
    for row in range(0, F, 48):
        arr[row : row + 2, :, :] = [116.0, 86.0, 58.0]
        arr[row + 2 : row + 48, :, :] += ((row // 48) % 3 - 1) * 6.0
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Ceramic checkerboard tile behind & around NW barista bar
    px0, py1 = _w2p(-4.55, 0.55, W, D, F)
    px1, py0 = _w2p(0.65, 3.65, W, D, F)
    tile = 32
    for ry in range(py0, py1, tile):
        for rx in range(px0, px1, tile):
            col = (212, 206, 196) if ((rx // tile + ry // tile) % 2 == 0) else (164, 158, 150)
            dr.rectangle([rx, ry, min(px1, rx + tile), min(py1, ry + tile)], fill=col)
    # Warm area rug under SW lounge sofa
    _rect_w(dr, -4.35, -3.45, -1.55, -0.55, W, D, F, fill=(198, 174, 150), outline=(146, 74, 58), width=8)
    _rect_w(dr, -4.05, -3.15, -1.85, -0.85, W, D, F, outline=(120, 96, 78), width=3)
    paths["cafe_floor_map"] = _save_png("cafe_floor_map", im)

    # 3. Wall Boards, Signage, and Dock Shutter Textures (512x256)
    BW, BH = 512, 256
    font_b = ImageFont.truetype(FONT_BOLD, 24) if Path(FONT_BOLD).exists() else ImageFont.load_default()
    font_s = ImageFont.truetype(FONT_REG, 16) if Path(FONT_REG).exists() else ImageFont.load_default()

    # Roll-up Loading Dock Shutter
    dock = Image.new("RGB", (BW, BH), (168, 174, 180))
    dd = ImageDraw.Draw(dock)
    for y in range(0, BH, 18):
        dd.rectangle([16, y, BW - 16, y + 14], fill=(182, 188, 194), outline=(118, 124, 132), width=2)
    dd.rectangle([0, 0, BW, 26], fill=(224, 178, 28))
    for x in range(0, BW, 36):
        dd.polygon([(x, 0), (x + 18, 0), (x + 6, 26), (x - 12, 26)], fill=(36, 38, 42))
    dd.text((140, 110), "LOADING DOCK 01", fill=(54, 60, 68), font=font_b)
    paths["dock_door"] = _save_png("dock_door", dock)

    # Office Whiteboard
    wb = Image.new("RGB", (BW, BH), (236, 238, 240))
    wd = ImageDraw.Draw(wb)
    wd.rectangle([4, 4, BW - 5, BH - 5], outline=(62, 68, 76), width=8)
    wd.text((28, 20), "AUTONOMY SPRINT ARCHITECTURE", fill=(36, 56, 92), font=font_b)
    wd.rectangle([30, 64, 160, 124], outline=(48, 118, 180), fill=(214, 232, 246), width=3)
    wd.rectangle([190, 64, 320, 124], outline=(48, 150, 96), fill=(212, 240, 222), width=3)
    wd.rectangle([350, 64, 476, 124], outline=(196, 118, 42), fill=(248, 232, 208), width=3)
    wd.line([(160, 94), (190, 94)], fill=(50, 50, 50), width=4)
    wd.line([(320, 94), (350, 94)], fill=(50, 50, 50), width=4)
    wd.text((44, 84), "OpenUSD", fill=(28, 60, 98), font=font_s)
    wd.text((206, 84), "Gazebo SDF", fill=(24, 88, 52), font=font_s)
    wd.text((366, 84), "TB3 + CF2", fill=(128, 68, 18), font=font_s)
    # Sticky notes
    wd.rectangle([40, 152, 110, 212], fill=(248, 226, 96))
    wd.rectangle([126, 152, 196, 212], fill=(166, 228, 186))
    wd.rectangle([212, 152, 282, 212], fill=(246, 182, 186))
    paths["office_whiteboard"] = _save_png("office_whiteboard", wb)

    # Workshop Engineering Board
    sb = Image.new("RGB", (BW, BH), (34, 48, 64))
    sd = ImageDraw.Draw(sb)
    sd.rectangle([4, 4, BW - 5, BH - 5], outline=(180, 188, 196), width=6)
    for gx in range(20, BW - 20, 32):
        sd.line([(gx, 20), (gx, BH - 20)], fill=(46, 66, 88), width=1)
    for gy in range(20, BH - 20, 32):
        sd.line([(20, gy), (BW - 20, gy)], fill=(46, 66, 88), width=1)
    sd.text((26, 20), "MOCAP & CELL SAFETY ZONE", fill=(234, 196, 54), font=font_b)
    sd.ellipse([48, 72, 188, 212], outline=(108, 198, 238), width=3)
    sd.rectangle([226, 78, 470, 208], outline=(108, 198, 238), width=3)
    sd.text((244, 96), "TB3 Burger : 2D LiDAR Nav", fill=(214, 232, 244), font=font_s)
    sd.text((244, 130), "CF2.1BL    : Indoor Flight", fill=(214, 232, 244), font=font_s)
    sd.text((244, 164), "MoCap Vol  : 3.6 x 3.0 m", fill=(214, 232, 244), font=font_s)
    paths["workshop_board"] = _save_png("workshop_board", sb)

    # Cafe Chalkboard Menu
    cm = Image.new("RGB", (BW, BH), (36, 40, 42))
    cd = ImageDraw.Draw(cm)
    cd.rectangle([4, 4, BW - 5, BH - 5], outline=(136, 98, 64), width=10)
    cd.text((135, 22), "COFFEE & BISTRO MENU", fill=(238, 208, 138), font=font_b)
    cd.line([(36, 58), (BW - 36, 58)], fill=(180, 152, 108), width=2)
    items = [
        ("Espresso / Americano", "$3.50"),
        ("Flat White / Cappuccino", "$4.50"),
        ("Single Origin Pour Over", "$5.00"),
        ("Artisan Croissant & Bowl", "$6.00"),
    ]
    for i, (lbl, price) in enumerate(items):
        yy = 76 + i * 38
        cd.text((42, yy), lbl, fill=(230, 226, 216), font=font_s)
        cd.text((405, yy), price, fill=(238, 196, 118), font=font_s)
    paths["cafe_menu"] = _save_png("cafe_menu", cm)

    return paths


def create_material(
    stage: Usd.Stage,
    mat_path: str,
    tex_path: Path | None = None,
    color_rgb: tuple[float, float, float] = (0.75, 0.75, 0.75),
    roughness: float = 0.72,
    metallic: float = 0.05,
    opacity: float = 1.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity < 0.99:
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))

    if tex_path is not None:
        rel_tex = os.path.relpath(tex_path, USD_DIR).replace("\\", "/")
        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, f"{mat_path}/AlbedoTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{rel_tex}"))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        rgb_out = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)
    else:
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))

    surf_out = pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surf_out)
    return mat


def add_box_mesh(
    stage: Usd.Stage,
    prim_path: str,
    cx: float,
    cy: float,
    z_min: float,
    sx: float,
    sy: float,
    sz: float,
    mat: UsdShade.Material,
    uv_mode: str = "tile",
    uv_tile_m: float = 1.8,
    yaw_deg: float = 0.0,
) -> None:
    """Create a 6-face outward-CCW UsdGeom.Mesh box rotated around (cx, cy)."""
    hx, hy = sx * 0.5, sy * 0.5
    z0, z1 = z_min, z_min + sz

    local_pts = [
        # Bottom (-Z)
        (-hx, -hy, z0), (-hx, hy, z0), (hx, hy, z0), (hx, -hy, z0),
        # Top (+Z)
        (-hx, -hy, z1), (hx, -hy, z1), (hx, hy, z1), (-hx, hy, z1),
        # South (-Y)
        (-hx, -hy, z0), (hx, -hy, z0), (hx, -hy, z1), (-hx, -hy, z1),
        # North (+Y)
        (hx, hy, z0), (-hx, hy, z0), (-hx, hy, z1), (hx, hy, z1),
        # West (-X)
        (-hx, hy, z0), (-hx, -hy, z0), (-hx, -hy, z1), (-hx, hy, z1),
        # East (+X)
        (hx, -hy, z0), (hx, hy, z0), (hx, hy, z1), (hx, -hy, z1),
    ]
    r = math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    pts = [(cx + px * cr - py * sr, cy + px * sr + py * cr, pz) for px, py, pz in local_pts]

    if uv_mode == "fit":
        ux, uy, uz = 1.0, 1.0, 1.0
    else:
        ux, uy, uz = sx / uv_tile_m, sy / uv_tile_m, sz / uv_tile_m

    uvs = [
        (0.0, 0.0), (0.0, uy), (ux, uy), (ux, 0.0),
        (0.0, 0.0), (ux, 0.0), (ux, uy), (0.0, uy),
        (0.0, 0.0), (ux, 0.0), (ux, uz), (0.0, uz),
        (0.0, 0.0), (ux, 0.0), (ux, uz), (0.0, uz),
        (0.0, 0.0), (uy, 0.0), (uy, uz), (0.0, uz),
        (0.0, 0.0), (uy, 0.0), (uy, uz), (0.0, uz),
    ]

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(list(range(24)))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mesh.CreateExtentAttr([Gf.Vec3f(min(xs), min(ys), z0), Gf.Vec3f(max(xs), max(ys), z1)])

    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(*uv) for uv in uvs])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


class SceneBuilder:
    def __init__(self, name: str, width: float, depth: float, wall_h: float, meta: dict, in_memory: bool = False):
        self.name = name
        self.W = width
        self.D = depth
        self.H = wall_h
        self.meta = meta
        self.in_memory = in_memory

        self.usd_path = USD_DIR / f"{name}.usda"
        self.stage = Usd.Stage.CreateInMemory() if in_memory else Usd.Stage.CreateNew(str(self.usd_path))
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        world = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(world.GetPrim())

        for grp in ("Architecture", "Props", "Lights"):
            UsdGeom.Xform.Define(self.stage, f"/World/{grp}")

        self.prop_counts: dict[str, int] = {}
        self.arch_seq = 0
        self.wall_boxes: list[tuple[float, float, float, float]] = []
        self.floor_obbs: list[tuple[str, float, float, float, float, float]] = []
        self.obbs_3d: list[dict] = []

        # Common architectural materials
        self.mat_alum_dark = create_material(self.stage, "/World/Looks/AlumDark", color_rgb=(0.18, 0.20, 0.23), roughness=0.40, metallic=0.65)
        self.mat_steel = create_material(self.stage, "/World/Looks/Steel", color_rgb=(0.55, 0.58, 0.62), roughness=0.38, metallic=0.75)
        self.mat_glass = create_material(self.stage, "/World/Looks/Glass", color_rgb=(0.65, 0.85, 0.94), roughness=0.08, metallic=0.05, opacity=0.26)
        self.mat_oak = create_material(self.stage, "/World/Looks/OakWood", color_rgb=(0.56, 0.40, 0.25), roughness=0.58, metallic=0.02)
        self.mat_terrazzo = create_material(self.stage, "/World/Looks/Terrazzo", color_rgb=(0.86, 0.85, 0.82), roughness=0.42, metallic=0.02)
        self.mat_trim = create_material(self.stage, "/World/Looks/Baseboard", color_rgb=(0.24, 0.26, 0.29), roughness=0.55, metallic=0.08)
        self.mat_leaf_a = create_material(self.stage, "/World/Looks/LeafA", color_rgb=(0.18, 0.42, 0.20), roughness=0.75, metallic=0.0)
        self.mat_leaf_b = create_material(self.stage, "/World/Looks/LeafB", color_rgb=(0.25, 0.50, 0.24), roughness=0.72, metallic=0.0)
        self.mat_pot = create_material(self.stage, "/World/Looks/Pot", color_rgb=(0.30, 0.30, 0.32), roughness=0.70, metallic=0.05)

    def _next_arch(self, prefix: str) -> str:
        self.arch_seq += 1
        return f"/World/Architecture/{prefix}_{self.arch_seq:03d}"

    def add_room_shell(self, floor_mat: UsdShade.Material, wall_mat: UsdShade.Material, uv_wall: float = 2.4) -> None:
        t = 0.18
        # Fit room floor map exactly across interior [-W/2, W/2] x [-D/2, D/2]
        add_box_mesh(
            self.stage, "/World/Architecture/Floor",
            0.0, 0.0, -0.10, self.W, self.D, 0.10,
            floor_mat, uv_mode="fit",
        )
        # Outer walls + baseboards
        self.add_wall("WallNorth", 0.0, self.D * 0.5 + t * 0.5, self.W + 2 * t, t, 0.0, self.H, wall_mat, uv_wall)
        self.add_wall("WallSouth", 0.0, -self.D * 0.5 - t * 0.5, self.W + 2 * t, t, 0.0, self.H, wall_mat, uv_wall)
        self.add_wall("WallWest", -self.W * 0.5 - t * 0.5, 0.0, t, self.D, 0.0, self.H, wall_mat, uv_wall)
        self.add_wall("WallEast", self.W * 0.5 + t * 0.5, 0.0, t, self.D, 0.0, self.H, wall_mat, uv_wall)

        # Crisp dark baseboard trim along perimeter walls (visual only)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrimN"), 0.0, self.D * 0.5 - 0.008, 0.0, self.W, 0.016, 0.08, self.mat_trim)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrimS"), 0.0, -self.D * 0.5 + 0.008, 0.0, self.W, 0.016, 0.08, self.mat_trim)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrimW"), -self.W * 0.5 + 0.008, 0.0, 0.0, 0.016, self.D, 0.08, self.mat_trim)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrimE"), self.W * 0.5 - 0.008, 0.0, 0.0, 0.016, self.D, 0.08, self.mat_trim)

    def add_wall(
        self,
        name: str,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        z_min: float,
        sz: float,
        mat: UsdShade.Material,
        uv_tile: float = 2.2,
    ) -> None:
        add_box_mesh(self.stage, f"/World/Architecture/{name}", cx, cy, z_min, sx, sy, sz, mat, uv_mode="tile", uv_tile_m=uv_tile)
        if z_min < 1.2:
            self.wall_boxes.append((cx, cy, sx * 0.5, sy * 0.5))
        self.obbs_3d.append({"label": name, "cx": cx, "cy": cy, "hx": sx * 0.5, "hy": sy * 0.5, "yaw": 0.0, "z_min": z_min, "z_max": z_min + sz})

    def add_glass_wall(self, name: str, cx: float, cy: float, length: float, along: str = "x", height: float = 2.45, mullion_step: float = 1.0) -> None:
        """Framed aluminum and translucent glass partition wall."""
        t = 0.08
        if along == "x":
            sx, sy = length, t
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Base", cx, cy, 0.0, sx, sy, 0.12, self.mat_alum_dark)
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Top", cx, cy, height - 0.08, sx, sy, 0.08, self.mat_alum_dark)
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Glass", cx, cy, 0.12, sx - 0.06, 0.025, height - 0.20, self.mat_glass)
            n_mul = max(2, int(round(length / mullion_step)) + 1)
            for i in range(n_mul):
                mx = (cx - length * 0.5 + 0.03) + i * ((length - 0.06) / max(1, n_mul - 1))
                add_box_mesh(self.stage, self._next_arch(f"NoCol_{name}_Mul"), mx, cy, 0.12, 0.05, sy, height - 0.20, self.mat_alum_dark)
            self.wall_boxes.append((cx, cy, sx * 0.5, sy * 0.5))
            self.obbs_3d.append({"label": name, "cx": cx, "cy": cy, "hx": sx * 0.5, "hy": sy * 0.5, "yaw": 0.0, "z_min": 0.0, "z_max": height})
        else:
            sx, sy = t, length
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Base", cx, cy, 0.0, sx, sy, 0.12, self.mat_alum_dark)
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Top", cx, cy, height - 0.08, sx, sy, 0.08, self.mat_alum_dark)
            add_box_mesh(self.stage, f"/World/Architecture/{name}_Glass", cx, cy, 0.12, 0.025, sy - 0.06, height - 0.20, self.mat_glass)
            n_mul = max(2, int(round(length / mullion_step)) + 1)
            for i in range(n_mul):
                my = (cy - length * 0.5 + 0.03) + i * ((length - 0.06) / max(1, n_mul - 1))
                add_box_mesh(self.stage, self._next_arch(f"NoCol_{name}_Mul"), cx, my, 0.12, sx, 0.05, height - 0.20, self.mat_alum_dark)
            self.wall_boxes.append((cx, cy, sx * 0.5, sy * 0.5))
            self.obbs_3d.append({"label": name, "cx": cx, "cy": cy, "hx": sx * 0.5, "hy": sy * 0.5, "yaw": 0.0, "z_min": 0.0, "z_max": height})

    def add_wood_slats(self, cx: float, cy: float, length: float, along: str = "x", height: float = 2.40) -> None:
        n = max(4, int(length / 0.12))
        for i in range(n):
            off = -length * 0.5 + 0.06 + i * ((length - 0.12) / max(1, n - 1))
            if along == "x":
                add_box_mesh(self.stage, self._next_arch("NoCol_Slat"), cx + off, cy, 0.08, 0.05, 0.04, height, self.mat_oak)
            else:
                add_box_mesh(self.stage, self._next_arch("NoCol_Slat"), cx, cy + off, 0.08, 0.04, 0.05, height, self.mat_oak)

    def add_planter(self, label: str, cx: float, cy: float) -> None:
        add_box_mesh(self.stage, self._next_arch("PlanterPot"), cx, cy, 0.0, 0.42, 0.42, 0.42, self.mat_pot)
        add_box_mesh(self.stage, self._next_arch("NoCol_LeafA"), cx, cy, 0.40, 0.46, 0.46, 0.26, self.mat_leaf_a, yaw_deg=15.0)
        add_box_mesh(self.stage, self._next_arch("NoCol_LeafB"), cx, cy, 0.52, 0.36, 0.36, 0.28, self.mat_leaf_b, yaw_deg=52.0)
        add_box_mesh(self.stage, self._next_arch("NoCol_LeafC"), cx, cy, 0.68, 0.22, 0.22, 0.22, self.mat_leaf_a, yaw_deg=30.0)
        self.floor_obbs.append((label, cx, cy, 0.23, 0.23, 0.0))
        self.obbs_3d.append({"label": label, "cx": cx, "cy": cy, "hx": 0.24, "hy": 0.24, "yaw": 0.0, "z_min": 0.0, "z_max": 0.90})

    def add_custom_table(self, label: str, cx: float, cy: float, sx: float, sy: float, top_z: float, top_mat: UsdShade.Material, yaw_deg: float = 0.0, pedestal: bool = True) -> None:
        add_box_mesh(self.stage, self._next_arch(f"{label}_Top"), cx, cy, top_z - 0.04, sx, sy, 0.04, top_mat, yaw_deg=yaw_deg)
        if pedestal:
            add_box_mesh(self.stage, self._next_arch(f"NoCol_{label}_Stem"), cx, cy, 0.04, 0.12, 0.12, top_z - 0.08, self.mat_alum_dark, yaw_deg=yaw_deg)
            add_box_mesh(self.stage, self._next_arch(f"{label}_Base"), cx, cy, 0.0, min(sx * 0.65, 0.50), min(sy * 0.65, 0.50), 0.04, self.mat_alum_dark, yaw_deg=yaw_deg)
        else:
            # Four corner legs
            r = math.radians(yaw_deg)
            cr, sr = math.cos(r), math.sin(r)
            for lx in (-sx * 0.42, sx * 0.42):
                for ly in (-sy * 0.42, sy * 0.42):
                    wx = cx + lx * cr - ly * sr
                    wy = cy + lx * sr + ly * cr
                    add_box_mesh(self.stage, self._next_arch(f"{label}_Leg"), wx, wy, 0.0, 0.06, 0.06, top_z - 0.04, self.mat_alum_dark, yaw_deg=yaw_deg)
        self.floor_obbs.append((label, cx, cy, sx * 0.5, sy * 0.5, yaw_deg))
        self.obbs_3d.append({"label": label, "cx": cx, "cy": cy, "hx": sx * 0.5, "hy": sy * 0.5, "yaw": yaw_deg, "z_min": 0.0, "z_max": top_z})

    def add_custom_counter(self, label: str, cx: float, cy: float, sx: float, sy: float, height: float, body_mat: UsdShade.Material, top_mat: UsdShade.Material) -> None:
        add_box_mesh(self.stage, self._next_arch(f"{label}_Kick"), cx, cy, 0.0, sx - 0.04, sy - 0.04, 0.08, self.mat_alum_dark)
        add_box_mesh(self.stage, self._next_arch(f"{label}_Body"), cx, cy, 0.08, sx - 0.02, sy - 0.02, height - 0.12, body_mat)
        add_box_mesh(self.stage, self._next_arch(f"{label}_Top"), cx, cy, height - 0.04, sx, sy, 0.04, top_mat)
        self.floor_obbs.append((label, cx, cy, sx * 0.5, sy * 0.5, 0.0))
        self.obbs_3d.append({"label": label, "cx": cx, "cy": cy, "hx": sx * 0.5, "hy": sy * 0.5, "yaw": 0.0, "z_min": 0.0, "z_max": height})

    def add_wall_board(self, label: str, cx: float, cy: float, width: float, height: float, z_min: float, tex_path: Path, wall_side: str) -> None:
        """Mount a crisp textured board flush onto N, S, E, or W interior wall."""
        mat = create_material(self.stage, f"/World/Looks/{label}", tex_path=tex_path, roughness=0.45, metallic=0.05)
        if wall_side in ("N", "S"):
            add_box_mesh(self.stage, self._next_arch(f"NoCol_{label}"), cx, cy, z_min, width, 0.03, height, mat, uv_mode="fit")
        else:
            add_box_mesh(self.stage, self._next_arch(f"NoCol_{label}"), cx, cy, z_min, 0.03, width, height, mat, uv_mode="fit")

    def add_mocap_truss(self, cx: float, cy: float, sx: float, sy: float, top_z: float = 2.72) -> None:
        hx, hy = sx * 0.5, sy * 0.5
        for idx, (px, py) in enumerate([(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]):
            add_box_mesh(self.stage, self._next_arch(f"TrussPost_{idx}"), px, py, 0.0, 0.14, 0.14, top_z, self.mat_steel)
            self.floor_obbs.append((f"TrussPost_{idx}", px, py, 0.08, 0.08, 0.0))
            self.obbs_3d.append({"label": f"TrussPost_{idx}", "cx": px, "cy": py, "hx": 0.08, "hy": 0.08, "yaw": 0.0, "z_min": 0.0, "z_max": top_z})
            # Small black MoCap camera pod near top corner
            cam_x = px + (0.14 if px < cx else -0.14)
            cam_y = py + (0.14 if py < cy else -0.14)
            add_box_mesh(self.stage, self._next_arch(f"NoCol_MoCapCam_{idx}"), cam_x, cam_y, top_z - 0.16, 0.10, 0.10, 0.09, self.mat_alum_dark, yaw_deg=45.0)
        # Overhead truss beams
        add_box_mesh(self.stage, self._next_arch("NoCol_TrussN"), cx, cy + hy, top_z - 0.14, sx + 0.14, 0.14, 0.14, self.mat_steel)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrussS"), cx, cy - hy, top_z - 0.14, sx + 0.14, 0.14, 0.14, self.mat_steel)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrussW"), cx - hx, cy, top_z - 0.14, 0.14, sy + 0.14, 0.14, self.mat_steel)
        add_box_mesh(self.stage, self._next_arch("NoCol_TrussE"), cx + hx, cy, top_z - 0.14, 0.14, sy + 0.14, 0.14, self.mat_steel)
        self.obbs_3d.append({"label": "TrussN", "cx": cx, "cy": cy + hy, "hx": sx * 0.5 + 0.07, "hy": 0.07, "yaw": 0.0, "z_min": top_z - 0.14, "z_max": top_z})
        self.obbs_3d.append({"label": "TrussS", "cx": cx, "cy": cy - hy, "hx": sx * 0.5 + 0.07, "hy": 0.07, "yaw": 0.0, "z_min": top_z - 0.14, "z_max": top_z})
        self.obbs_3d.append({"label": "TrussW", "cx": cx - hx, "cy": cy, "hx": 0.07, "hy": sy * 0.5 + 0.07, "yaw": 0.0, "z_min": top_z - 0.14, "z_max": top_z})
        self.obbs_3d.append({"label": "TrussE", "cx": cx + hx, "cy": cy, "hx": 0.07, "hy": sy * 0.5 + 0.07, "yaw": 0.0, "z_min": top_z - 0.14, "z_max": top_z})

    def add_lighting(self) -> None:
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Lights/Sun")
        sun.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
        sun.CreateIntensityAttr(1.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(26.0, 18.0, 0.0))

        offs = [(-self.W * 0.25, -self.D * 0.22), (self.W * 0.25, -self.D * 0.22),
                (-self.W * 0.25, self.D * 0.22), (self.W * 0.25, self.D * 0.22)]
        for i, (lx, ly) in enumerate(offs):
            pt = UsdLux.SphereLight.Define(self.stage, f"/World/Lights/CeilingLight_{i}")
            pt.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
            pt.CreateIntensityAttr(1.0)
            pt.CreateRadiusAttr(0.25)
            UsdGeom.Xformable(pt).AddTranslateOp().Set(Gf.Vec3d(lx, ly, self.H + 0.5))

    def place_prop(
        self,
        pkg: str,
        cx: float,
        cy: float,
        yaw_deg: float = 0.0,
        z_bottom: float = 0.0,
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        track_floor: bool = True,
    ) -> None:
        info = self.meta[pkg]
        lo = [info["min"][k] * scale[k] for k in range(3)]
        hi = [info["max"][k] * scale[k] for k in range(3)]
        c_local = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
        rad = math.radians(yaw_deg)
        ox = math.cos(rad) * c_local[0] - math.sin(rad) * c_local[1]
        oy = math.sin(rad) * c_local[0] + math.cos(rad) * c_local[1]
        tx, ty, tz = cx - ox, cy - oy, z_bottom - lo[2]

        idx = self.prop_counts.get(pkg, 0)
        self.prop_counts[pkg] = idx + 1
        prim_path = f"/World/Props/{pkg}_{idx:02d}"
        xf = UsdGeom.Xform.Define(self.stage, prim_path)
        xf.AddTranslateOp().Set(Gf.Vec3d(tx, ty, tz))
        xf.AddRotateZOp().Set(float(yaw_deg))
        if scale != (1.0, 1.0, 1.0):
            xf.AddScaleOp().Set(Gf.Vec3f(*scale))

        prim = xf.GetPrim()
        rel_usd = os.path.relpath(ASSETS_DIR / info["usd"], USD_DIR).replace("\\", "/")
        prim.GetReferences().AddReference(f"./{rel_usd}")
        if "PhysX" in info["variants"]:
            prim.GetVariantSets().GetVariantSet("PhysX").SetVariantSelection("Disabled")

        hx = 0.5 * (hi[0] - lo[0])
        hy = 0.5 * (hi[1] - lo[1])
        hz = hi[2] - lo[2]
        self.obbs_3d.append({"label": f"{pkg}_{idx:02d}", "cx": cx, "cy": cy, "hx": hx, "hy": hy, "yaw": yaw_deg, "z_min": z_bottom, "z_max": z_bottom + hz})
        if track_floor and z_bottom < 0.35:
            self.floor_obbs.append((f"{pkg}_{idx:02d}", cx, cy, hx, hy, yaw_deg))

    @staticmethod
    def _obb_corners(cx: float, cy: float, hx: float, hy: float, yaw_deg: float) -> np.ndarray:
        r = math.radians(yaw_deg)
        c, s = math.cos(r), math.sin(r)
        local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
        rot = np.array([[c, s], [-s, c]])
        return local @ rot + np.array([cx, cy])

    @classmethod
    def _sat_overlap(cls, obb1: tuple, obb2: tuple, margin: float = 0.005) -> bool:
        _, cx1, cy1, hx1, hy1, y1 = obb1
        _, cx2, cy2, hx2, hy2, y2 = obb2
        c1 = cls._obb_corners(cx1, cy1, hx1 + margin, hy1 + margin, y1)
        c2 = cls._obb_corners(cx2, cy2, hx2 + margin, hy2 + margin, y2)
        for pts in (c1, c2):
            for i in range(2):
                edge = pts[(i + 1) % 4] - pts[i]
                axis = np.array([-edge[1], edge[0]])
                axis /= max(float(np.linalg.norm(axis)), 1e-9)
                p1 = c1 @ axis
                p2 = c2 @ axis
                if p1.max() <= p2.min() or p2.max() <= p1.min():
                    return False
        return True

    @classmethod
    def _obb_circle_overlap(cls, obb: tuple, px: float, py: float, radius: float) -> bool:
        _, cx, cy, hx, hy, yaw = obb
        r = math.radians(yaw)
        dx, dy = px - cx, py - cy
        lx = math.cos(r) * dx + math.sin(r) * dy
        ly = -math.sin(r) * dx + math.cos(r) * dy
        qx = max(-hx, min(hx, lx))
        qy = max(-hy, min(hy, ly))
        return math.hypot(lx - qx, ly - qy) < radius

    def validate(self, tb3_spawn: list[float], cf_spawn: list[float]) -> list[str]:
        errs: list[str] = []
        for obb in self.floor_obbs:
            label, cx, cy, hx, hy, yaw = obb
            corners = self._obb_corners(cx, cy, hx, hy, yaw)
            if (
                corners[:, 0].min() < -self.W * 0.5 - 0.02
                or corners[:, 0].max() > self.W * 0.5 + 0.02
                or corners[:, 1].min() < -self.D * 0.5 - 0.02
                or corners[:, 1].max() > self.D * 0.5 + 0.02
            ):
                errs.append(f"[{self.name}] {label} clips outer walls: {corners.min(0).round(2)}..{corners.max(0).round(2)}")
            for wi, (wx, wy, whx, why) in enumerate(self.wall_boxes):
                if self._sat_overlap(obb, (f"wall_{wi}", wx, wy, whx, why, 0.0), margin=-0.015):
                    errs.append(f"[{self.name}] {label} overlaps wall_{wi}!")

        for i in range(len(self.floor_obbs)):
            for j in range(i + 1, len(self.floor_obbs)):
                if self._sat_overlap(self.floor_obbs[i], self.floor_obbs[j], margin=0.0):
                    errs.append(
                        f"[{self.name}] Overlap between {self.floor_obbs[i][0]} and {self.floor_obbs[j][0]}"
                    )

        for rname, sp in (("tb3_burger", tb3_spawn), ("crazyflie", cf_spawn)):
            rx, ry = sp[0], sp[1]
            if abs(rx) > self.W * 0.5 - SPAWN_CLEAR_RADIUS or abs(ry) > self.D * 0.5 - SPAWN_CLEAR_RADIUS:
                errs.append(f"[{self.name}] {rname} too close to outer wall!")
            for wi, (wx, wy, whx, why) in enumerate(self.wall_boxes):
                if self._obb_circle_overlap((f"wall_{wi}", wx, wy, whx, why, 0.0), rx, ry, SPAWN_CLEAR_RADIUS):
                    errs.append(f"[{self.name}] {rname} spawn too close to wall_{wi}!")
            for obb in self.floor_obbs:
                if self._obb_circle_overlap(obb, rx, ry, SPAWN_CLEAR_RADIUS):
                    errs.append(f"[{self.name}] {rname} spawn overlaps {obb[0]}!")

        if math.hypot(tb3_spawn[0] - cf_spawn[0], tb3_spawn[1] - cf_spawn[1]) < 0.8:
            errs.append(f"[{self.name}] Robots spawn too close to each other!")
        return errs

    def export_geometry(self) -> dict:
        return {
            "size": [self.W, self.D, self.H],
            "wall_boxes": list(self.wall_boxes),
            "floor_obbs": list(self.floor_obbs),
            "obbs_3d": list(self.obbs_3d),
        }

    def save(self) -> None:
        if not self.in_memory:
            self.stage.GetRootLayer().Save()


def build_all(meta: dict, tex: dict[str, Path], in_memory: bool = False, collect_geo: dict | None = None) -> dict:
    spawns: dict[str, dict] = {}
    all_errs: list[str] = []

    # ------------------------------------------------------------------
    # 1. Multi-Aisle Distribution Warehouse (10.2 x 8.0 x 3.3 m)
    # ------------------------------------------------------------------
    wh = SceneBuilder("01_warehouse", 10.2, 8.0, 3.3, meta, in_memory=in_memory)
    f_mat = create_material(wh.stage, "/World/Looks/Floor", tex["warehouse_floor_map"], roughness=0.55)
    w_mat = create_material(wh.stage, "/World/Looks/Wall", tex["warehouse_wall"], roughness=0.65, metallic=0.25)
    wh.add_room_shell(f_mat, w_mat, uv_wall=2.5)
    wh.add_lighting()
    wh.add_wall_board("DockDoor", 5.08, 0.0, 2.8, 2.45, 0.0, tex["dock_door"], "E")
    # Overhead steel rafters + hanging warehouse tube lamps
    add_box_mesh(wh.stage, "/World/Architecture/NoCol_Rafter0", -1.2, 0.0, 3.12, 0.14, 8.0, 0.16, wh.mat_alum_dark)
    add_box_mesh(wh.stage, "/World/Architecture/NoCol_Rafter1", 2.1, 0.0, 3.12, 0.14, 8.0, 0.16, wh.mat_alum_dark)
    wh.place_prop("fixture_ceilingLamp_tube_a02", -1.2, -1.7, yaw_deg=0.0, z_bottom=2.82, track_floor=False)
    wh.place_prop("fixture_ceilingLamp_tube_a02", -1.2, 1.7, yaw_deg=0.0, z_bottom=2.82, track_floor=False)

    # Central Racking Island (splits floor into North aisle & South aisle loops!)
    wh.place_prop("rack_h3m_s01", -1.05, 0.05, yaw_deg=0.0)
    # Stock central rack beam level (z=1.20m)
    wh.place_prop("crate_blue_a01", -2.10, 0.05, yaw_deg=0.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("crate_yellow_a01", -1.35, 0.05, yaw_deg=4.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("crate_red_a01", -0.60, 0.05, yaw_deg=-3.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("box_cardboard_a01", 0.15, 0.05, yaw_deg=6.0, z_bottom=1.20, track_floor=False)

    # North wall racking row (stocked at z=1.20m)
    wh.place_prop("rack_h3m_s01", -1.05, 3.30, yaw_deg=0.0)
    wh.place_prop("crate_green_a01", -2.00, 3.30, yaw_deg=0.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("box_corrugated_brown_b07", -1.30, 3.30, yaw_deg=15.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("box_cardboard_b01", -0.65, 3.30, yaw_deg=-8.0, z_bottom=1.20, track_floor=False)
    wh.place_prop("crate_blue_a01", 0.15, 3.30, yaw_deg=0.0, z_bottom=1.20, track_floor=False)

    # South storage bays
    pz = meta["pallet_a01"]["size"][2]
    wh.place_prop("pallet_a01", -3.95, -3.35, yaw_deg=0.0)
    wh.place_prop("crate_red_a01", -4.15, -3.35, yaw_deg=0.0, z_bottom=pz, track_floor=False)
    wh.place_prop("box_corrugated_brown_b07", -3.65, -3.35, yaw_deg=10.0, z_bottom=pz, track_floor=False)
    wh.place_prop("pallet_composition_a13", -2.35, -3.25, yaw_deg=0.0)
    wh.place_prop("pallet_a01", -0.55, -3.35, yaw_deg=0.0)
    wh.place_prop("crate_yellow_a01", -0.80, -3.35, yaw_deg=0.0, z_bottom=pz, track_floor=False)
    wh.place_prop("box_cardboard_a01", -0.20, -3.35, yaw_deg=-5.0, z_bottom=pz, track_floor=False)
    wh.place_prop("palletJack_heavyDuty_a01", 1.25, -3.15, yaw_deg=90.0)

    # East Receiving & Packing Dock
    wh.place_prop("table_packing_heavyduty_c01", 3.95, 2.85, yaw_deg=0.0)
    wh.place_prop("box_cardboard_b01", 3.70, 2.85, yaw_deg=0.0, z_bottom=0.955, track_floor=False)
    wh.place_prop("box_corrugated_brown_b07", 4.35, 2.85, yaw_deg=12.0, z_bottom=0.955, track_floor=False)
    wh.place_prop("pallet_composition_a13", 4.15, -2.85, yaw_deg=90.0)
    wh.place_prop("handTruck_convertible_aluminum_a02", 2.50, 3.30, yaw_deg=180.0)
    wh.place_prop("drum_plastic_blue_a01", 4.55, -1.75, yaw_deg=0.0)
    wh.place_prop("drum_plastic_blue_a01", 4.55, -1.25, yaw_deg=0.0)
    wh.place_prop("barrier_fence_metal_a02", 2.25, 1.55, yaw_deg=90.0)
    wh.place_prop("barrier_fence_metal_a02", 2.25, -1.55, yaw_deg=90.0)
    wh.place_prop("construction_trafficCone_18inch_a01", -3.95, -1.55, yaw_deg=0.0)
    wh.place_prop("construction_trafficCone_18inch_a01", 1.85, -2.55, yaw_deg=0.0)

    wh_tb3 = [-3.65, -0.45, -1.57]
    wh_cf = [2.95, 0.0, 3.14]
    all_errs.extend(wh.validate(wh_tb3, wh_cf))
    wh.obbs_3d.append({"label": "Rafter0", "cx": -1.2, "cy": 0.0, "hx": 0.07, "hy": 4.0, "yaw": 0.0, "z_min": 3.12, "z_max": 3.28})
    wh.obbs_3d.append({"label": "Rafter1", "cx": 2.1, "cy": 0.0, "hx": 0.07, "hy": 4.0, "yaw": 0.0, "z_min": 3.12, "z_max": 3.28})
    if collect_geo is not None:
        collect_geo["01_warehouse"] = wh.export_geometry()
    wh.save()
    spawns["01_warehouse"] = {
        "size": [10.2, 8.0, 3.3],
        "tb3_spawn": wh_tb3,
        "cf_spawn": wh_cf,
        "cam_overview": {"pos": [4.30, -3.30, 4.10], "target": [-0.40, 0.40, 0.70], "fov": 1.32},
        "cam_eye": {"pos": [-4.15, -2.10, 1.28], "target": [0.20, 0.05, 0.50], "fov": 1.22},
    }

    # ------------------------------------------------------------------
    # 2. Hybrid-Core Clinical Ward & Nurse Hub (10.0 x 7.8 x 3.0 m)
    # ------------------------------------------------------------------
    ho = SceneBuilder("02_hospital", 10.0, 7.8, 3.0, meta, in_memory=in_memory)
    f_mat = create_material(ho.stage, "/World/Looks/Floor", tex["hospital_floor_map"], roughness=0.48)
    w_mat = create_material(ho.stage, "/World/Looks/Wall", tex["hospital_wall"], roughness=0.65)
    teal_mat = create_material(ho.stage, "/World/Looks/TealPanel", color_rgb=(0.24, 0.56, 0.62), roughness=0.50)
    ho.add_room_shell(f_mat, w_mat, uv_wall=2.5)
    ho.add_lighting()

    # North patient bay dividers + glass observation windows
    ho.add_wall("BayDivider", 0.0, 2.35, 0.16, 3.10, 0.0, 2.35, w_mat)
    # Bay 1 south wall with 1.6m open doorway (x in [-2.6, -1.0])
    ho.add_glass_wall("Bay1GlassFront", -3.80, 0.85, 2.40, along="x", height=2.25)
    ho.add_wall("Bay1DoorWall", -0.55, 0.85, 1.10, 0.14, 0.0, 2.35, w_mat)
    # Bay 2 south wall with 1.6m open doorway (x in [+1.0, +2.6])
    ho.add_wall("Bay2DoorWall", 0.55, 0.85, 1.10, 0.14, 0.0, 2.35, w_mat)
    ho.add_glass_wall("Bay2GlassFront", 3.80, 0.85, 2.40, along="x", height=2.25)

    # Central Open Nurse Hub (breaks the center into looping clinical corridors!)
    ho.add_custom_counter("NurseDeskMain", -0.10, -0.75, 2.50, 0.65, 0.96, teal_mat, ho.mat_terrazzo)
    ho.add_custom_counter("NurseDeskReturn", 0.85, -1.45, 0.60, 0.72, 0.96, teal_mat, ho.mat_terrazzo)
    ho.place_prop("computer_monitor_office_a01", -0.55, -0.75, yaw_deg=180.0, z_bottom=0.96, track_floor=False)
    ho.place_prop("computer_keyboard_a01", -0.55, -0.95, yaw_deg=180.0, z_bottom=0.96, track_floor=False)
    ho.place_prop("computer_monitor_office_a01", 0.45, -0.75, yaw_deg=180.0, z_bottom=0.96, track_floor=False)
    ho.place_prop("stool_mobile_padded_vinyl_a01", -0.25, -1.55, yaw_deg=0.0)
    ho.place_prop("cart_computer_a01", -1.90, -0.80, yaw_deg=-90.0)

    # Bay 1 (NW Patient Ward)
    ho.place_prop("bed_hospital_standard_a02", -3.45, 2.40, yaw_deg=0.0)
    ho.place_prop("screen_hospital_b01", -3.35, 2.40, yaw_deg=90.0, scale=(0.64, 0.68, 0.72), track_floor=False)
    ho.place_prop("stool_mobile_padded_vinyl_a01", -1.75, 2.75, yaw_deg=0.0)
    ho.place_prop("cleaning_trashCan_a01", -0.50, 3.45, yaw_deg=0.0)

    # Bay 2 (NE Diagnostics & Recovery)
    ho.place_prop("bed_hospital_standard_a02", 3.45, 2.45, yaw_deg=180.0)
    ho.place_prop("equipment_utility_cart_e01", 1.15, 2.75, yaw_deg=0.0)
    ho.place_prop("ultrasound_b01", 0.95, 2.75, yaw_deg=-90.0, z_bottom=0.905, track_floor=False)
    ho.place_prop("container_system_sterilising_b01", 1.38, 2.75, yaw_deg=90.0, z_bottom=0.905, track_floor=False)
    ho.place_prop("sign_hospital_board_a01", 2.45, 3.85, yaw_deg=90.0, z_bottom=1.35, track_floor=False)
    ho.place_prop("sign_hospital_sidewall_a01", -0.55, 0.74, yaw_deg=90.0, z_bottom=1.45, track_floor=False)
    ho.place_prop("sign_hospital_doNotEnter_a01", 0.55, 0.74, yaw_deg=90.0, z_bottom=1.45, track_floor=False)

    # South-West Waiting / Triage Lounge & Signage
    ho.place_prop("furniture_couch_a01", -3.15, -3.30, yaw_deg=90.0)
    ho.add_custom_table("WaitingSideTable", -1.55, -3.35, 0.55, 0.55, 0.48, ho.mat_oak)
    ho.place_prop("decor_book_b05", -1.55, -3.35, yaw_deg=18.0, z_bottom=0.48, track_floor=False)
    ho.add_planter("HospitalPlanter", -4.62, -3.40)
    ho.place_prop("sign_floor_movable_a01", 2.15, -1.15, yaw_deg=25.0)
    ho.place_prop("cleaning_trashCan_a01", 4.55, -3.45, yaw_deg=0.0)

    ho_tb3 = [-3.05, -1.35, 0.0]
    ho_cf = [3.15, -1.95, 3.14]
    all_errs.extend(ho.validate(ho_tb3, ho_cf))
    if collect_geo is not None:
        collect_geo["02_hospital"] = ho.export_geometry()
    ho.save()
    spawns["02_hospital"] = {
        "size": [10.0, 7.8, 3.0],
        "tb3_spawn": ho_tb3,
        "cf_spawn": ho_cf,
        "cam_overview": {"pos": [4.30, -3.30, 4.40], "target": [-0.20, 0.40, 0.55], "fov": 1.32},
        "cam_eye": {"pos": [-4.10, -1.85, 1.24], "target": [0.35, -0.35, 0.45], "fov": 1.22},
    }

    # ------------------------------------------------------------------
    # 3. Studio Tech Office + Glass Meeting Room + Lounge (9.6 x 7.6 x 2.9 m)
    # ------------------------------------------------------------------
    of = SceneBuilder("03_office", 9.6, 7.6, 2.9, meta, in_memory=in_memory)
    f_mat = create_material(of.stage, "/World/Looks/Floor", tex["office_floor_map"], roughness=0.62)
    w_mat = create_material(of.stage, "/World/Looks/Wall", tex["office_wall"], roughness=0.72)
    spine_mat = create_material(of.stage, "/World/Looks/AcousticSpine", color_rgb=(0.24, 0.30, 0.36), roughness=0.82)
    of.add_room_shell(f_mat, w_mat, uv_wall=2.4)
    of.add_lighting()
    of.add_wall_board("OfficeWhiteboard", 2.95, 3.76, 2.10, 1.05, 1.05, tex["office_whiteboard"], "N")
    of.add_wood_slats(4.76, -2.05, 2.60, along="y", height=2.40)

    # Glass Meeting Room (NE: x in [1.1, 4.8], y in [0.7, 3.8], 1.4m entry opening on West at y in [0.75, 2.15])
    of.add_glass_wall("MeetGlassW", 1.15, 2.95, 1.65, along="y", height=2.35)
    of.add_glass_wall("MeetGlassS", 2.95, 0.72, 3.60, along="x", height=2.35)
    of.add_custom_table("ConferenceTable", 2.95, 2.25, 1.60, 0.90, 0.75, of.mat_oak, pedestal=False)
    of.place_prop("decor_book_b05", 2.85, 2.25, yaw_deg=12.0, z_bottom=0.75, track_floor=False)
    of.place_prop("dishware_mug_coffee_a01", 3.30, 2.40, yaw_deg=35.0, z_bottom=0.75, track_floor=False)
    of.place_prop("chair_office_amf_black_a01", 2.55, 1.38, yaw_deg=180.0)
    of.place_prop("chair_office_amf_black_a01", 3.35, 1.38, yaw_deg=180.0)
    of.place_prop("chair_office_amf_black_a01", 2.55, 3.12, yaw_deg=0.0)
    of.place_prop("chair_office_amf_black_a01", 3.35, 3.12, yaw_deg=0.0)

    # Central 4-Seat Back-to-Back Desk Island (around (-1.35, 0.0))
    desk_z = 0.755
    add_box_mesh(of.stage, "/World/Architecture/DeskSpine", -1.35, 0.0, 0.75, 0.08, 1.80, 0.44, spine_mat)
    of.wall_boxes.append((-1.35, 0.0, 0.04, 0.90))
    of.obbs_3d.append({"label": "DeskSpine", "cx": -1.35, "cy": 0.0, "hx": 0.04, "hy": 0.90, "yaw": 0.0, "z_min": 0.75, "z_max": 1.19})
    # West half of island (facing -X)
    of.place_prop("desk_a01", -1.80, 0.0, yaw_deg=180.0)
    of.place_prop("computer_monitor_office_a01", -1.62, 0.45, yaw_deg=90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("computer_keyboard_a01", -1.92, 0.45, yaw_deg=90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("computer_monitor_office_a01", -1.62, -0.45, yaw_deg=90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("computer_keyboard_a01", -1.92, -0.45, yaw_deg=90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("chair_office_fabric_manager_a01", -2.62, 0.45, yaw_deg=90.0)
    of.place_prop("chair_office_fabric_manager_a01", -2.62, -0.45, yaw_deg=90.0)
    # East half of island (facing +X)
    of.place_prop("desk_a01", -0.90, 0.0, yaw_deg=0.0)
    of.place_prop("computer_monitor_office_a01", -1.08, 0.45, yaw_deg=-90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("computer_keyboard_a01", -0.78, 0.45, yaw_deg=-90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("computer_monitor_office_a01", -1.08, -0.45, yaw_deg=-90.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("dishware_mug_coffee_a01", -0.78, -0.45, yaw_deg=20.0, z_bottom=desk_z, track_floor=False)
    of.place_prop("chair_office_fabric_manager_a01", -0.08, 0.45, yaw_deg=-90.0)
    of.place_prop("chair_office_fabric_manager_a01", -0.08, -0.45, yaw_deg=-90.0)

    # Print & Archive Wall (West / NW)
    of.place_prop("cabinet_file_b04", -4.45, 3.35, yaw_deg=0.0)
    of.place_prop("cabinet_file_b04", -4.45, 2.75, yaw_deg=0.0)
    of.place_prop("table_packing_heavyduty_c01", -4.05, 1.50, yaw_deg=90.0)
    of.place_prop("computer_printer_office_a01", -4.05, 1.85, yaw_deg=0.0, z_bottom=0.955, track_floor=False)
    of.place_prop("box_paper_office_burgundy_a01", -4.05, 1.05, yaw_deg=15.0, z_bottom=0.955, track_floor=False)
    of.place_prop("cleaning_trashCan_a01", -4.45, -0.15, yaw_deg=0.0)
    of.add_planter("OfficePlanterNW", -4.45, -3.45)

    # South-East Lounge over Area Rug
    of.place_prop("furniture_couch_a01", 4.15, -2.05, yaw_deg=180.0)
    of.add_custom_table("LoungeCoffeeTable", 2.85, -2.05, 0.65, 1.15, 0.44, of.mat_terrazzo)
    of.place_prop("decor_book_b05", 2.85, -1.80, yaw_deg=-15.0, z_bottom=0.44, track_floor=False)
    of.place_prop("dishware_mug_coffee_a01", 2.85, -2.30, yaw_deg=25.0, z_bottom=0.44, track_floor=False)
    of.add_planter("OfficePlanterSE", 4.35, -0.35)

    of_tb3 = [-3.30, -2.25, 0.0]
    of_cf = [0.65, -2.55, 1.57]
    all_errs.extend(of.validate(of_tb3, of_cf))
    if collect_geo is not None:
        collect_geo["03_office"] = of.export_geometry()
    of.save()
    spawns["03_office"] = {
        "size": [9.6, 7.6, 2.9],
        "tb3_spawn": of_tb3,
        "cf_spawn": of_cf,
        "cam_overview": {"pos": [4.20, -3.20, 4.30], "target": [-0.25, 0.35, 0.55], "fov": 1.32},
        "cam_eye": {"pos": [-3.95, -2.30, 1.22], "target": [0.10, 0.05, 0.45], "fov": 1.22},
    }

    # ------------------------------------------------------------------
    # 4. Robotics MoCap Lab & Assembly Cell (9.8 x 7.8 x 3.1 m)
    # ------------------------------------------------------------------
    ws = SceneBuilder("04_workshop_lab", 9.8, 7.8, 3.1, meta, in_memory=in_memory)
    f_mat = create_material(ws.stage, "/World/Looks/Floor", tex["workshop_floor_map"], roughness=0.58)
    w_mat = create_material(ws.stage, "/World/Looks/Wall", tex["workshop_wall"], roughness=0.72)
    ws.add_room_shell(f_mat, w_mat, uv_wall=2.4)
    ws.add_lighting()
    ws.add_wall_board("WorkshopBoard", -1.45, 3.86, 2.20, 1.10, 1.15, tex["workshop_board"], "N")

    # Central Motion-Capture Truss Frame surrounding the dark matte test volume
    ws.add_mocap_truss(-0.95, -0.15, 3.50, 2.90, top_z=2.72)

    # North Fabrication & Electronics Bench Wall
    ws.place_prop("furniture_workbench_modular_a01", -3.65, 3.30, yaw_deg=90.0)
    ws.place_prop("equipment_bench_vise_a01", -3.95, 3.15, yaw_deg=0.0, z_bottom=0.90, track_floor=False)
    ws.place_prop("computer_monitor_office_a01", -3.25, 3.45, yaw_deg=180.0, z_bottom=0.90, track_floor=False)
    ws.place_prop("furniture_highstool_a01", -3.65, 2.35, yaw_deg=0.0)

    ws.place_prop("furniture_workbench_modular_a01", 0.95, 3.30, yaw_deg=90.0)
    ws.place_prop("crate_blue_a01", 0.95, 3.25, yaw_deg=0.0, z_bottom=0.90, track_floor=False)
    ws.place_prop("furniture_highstool_a01", 0.95, 2.35, yaw_deg=0.0)

    ws.place_prop("cabinet_drum_flammable_a02", 2.75, 3.30, yaw_deg=-90.0)
    ws.place_prop("fireExtinguisher_abc_a03", 3.65, 3.58, yaw_deg=0.0)

    # East Automated Conveyor & Assembly Cell
    ws.place_prop("conveyor_belt_a02", 3.35, 0.75, yaw_deg=0.0)
    ws.place_prop("table_metal_a02", 4.10, -1.65, yaw_deg=180.0)
    ws.place_prop("crate_green_a01", 4.10, -2.05, yaw_deg=90.0, z_bottom=0.845, track_floor=False)
    ws.place_prop("box_cardboard_a01", 4.10, -1.25, yaw_deg=90.0, z_bottom=0.845, track_floor=False)
    ws.place_prop("barrier_fence_metal_a02", 1.75, 0.65, yaw_deg=90.0)
    ws.place_prop("barrier_fence_metal_a02", 1.75, -0.75, yaw_deg=90.0)

    # South-West Mobile Tool & Logistics Bay
    ws.place_prop("equipment_mechanic_tool_cart_g01", -3.85, -3.25, yaw_deg=90.0)
    ws.place_prop("equipment_utility_cart_e01", -1.65, -3.25, yaw_deg=0.0)
    ws.place_prop("crate_yellow_a01", -1.65, -3.25, yaw_deg=0.0, z_bottom=0.905, track_floor=False)
    ws.place_prop("handTruck_convertible_aluminum_a02", 0.35, -3.25, yaw_deg=0.0)
    ws.place_prop("cleaning_wetFloorSign_folding_a01", 1.85, -2.95, yaw_deg=25.0)
    ws.place_prop("drum_plastic_blue_a01", -4.45, 0.85, yaw_deg=0.0)
    ws.place_prop("drum_plastic_blue_a01", -4.45, 0.30, yaw_deg=0.0)

    ws_tb3 = [-1.75, -0.15, 0.0]
    ws_cf = [0.05, 0.05, 0.0]
    all_errs.extend(ws.validate(ws_tb3, ws_cf))
    if collect_geo is not None:
        collect_geo["04_workshop_lab"] = ws.export_geometry()
    ws.save()
    spawns["04_workshop_lab"] = {
        "size": [9.8, 7.8, 3.1],
        "tb3_spawn": ws_tb3,
        "cf_spawn": ws_cf,
        "cam_overview": {"pos": [4.20, -3.30, 4.30], "target": [-0.10, 0.25, 0.70], "fov": 1.32},
        "cam_eye": {"pos": [-3.90, -1.95, 1.24], "target": [0.10, 0.15, 0.55], "fov": 1.22},
    }

    # ------------------------------------------------------------------
    # 5. Boutique Coffee Shop & Bistro (9.2 x 7.4 x 2.9 m)
    # ------------------------------------------------------------------
    cf_env = SceneBuilder("05_cafe_lounge", 9.2, 7.4, 2.9, meta, in_memory=in_memory)
    f_mat = create_material(cf_env.stage, "/World/Looks/Floor", tex["cafe_floor_map"], roughness=0.58)
    w_mat = create_material(cf_env.stage, "/World/Looks/Wall", tex["cafe_wall"], roughness=0.72)
    cf_env.add_room_shell(f_mat, w_mat, uv_wall=2.4)
    cf_env.add_lighting()
    cf_env.add_wall_board("CafeMenuBoard", -1.45, 3.66, 2.00, 1.00, 1.25, tex["cafe_menu"], "N")
    cf_env.add_wood_slats(-4.56, -2.00, 2.40, along="y", height=2.35)
    # East storefront glass window bay
    cf_env.add_glass_wall("CafeStorefrontGlass", 4.48, 0.0, 4.20, along="y", height=2.45, mullion_step=1.4)

    # North-West Barista Counter, Kitchen Wall & Hanging Pendant Lamps
    cf_env.place_prop("appliance_refrigerator_a01", -3.95, 3.05, yaw_deg=-90.0)
    cf_env.place_prop("furniture_counter_coffeeStation_a01", -1.85, 3.15, yaw_deg=90.0)
    cf_env.place_prop("dishware_coffeeMaker_enamel_old_a01", -2.15, 3.15, yaw_deg=0.0, z_bottom=0.785, track_floor=False)
    cf_env.place_prop("dishware_mug_coffee_a01", -1.45, 3.15, yaw_deg=15.0, z_bottom=0.785, track_floor=False)

    # Front L-shaped Bistro Espresso Service Counter
    cf_env.add_custom_counter("BarFrontCounter", -1.65, 1.75, 2.25, 0.62, 0.94, cf_env.mat_oak, cf_env.mat_terrazzo)
    cf_env.place_prop("kitchenware_cup_a01", -2.10, 1.75, yaw_deg=0.0, z_bottom=0.94, track_floor=False)
    cf_env.place_prop("dishware_mug_coffee_a01", -1.45, 1.75, yaw_deg=25.0, z_bottom=0.94, track_floor=False)
    cf_env.place_prop("furniture_highstool_a01", -2.15, 1.05, yaw_deg=0.0)
    cf_env.place_prop("furniture_highstool_a01", -1.45, 1.05, yaw_deg=0.0)
    cf_env.place_prop("furniture_highstool_a01", -0.75, 1.05, yaw_deg=0.0)
    # Three matte-black hanging pendant lamps over the barista bar
    for idx, lx in enumerate([-2.25, -1.65, -1.05]):
        add_box_mesh(cf_env.stage, cf_env._next_arch(f"NoCol_LampCord_{idx}"), lx, 1.75, 2.55, 0.03, 0.03, 0.35, cf_env.mat_alum_dark)
        add_box_mesh(cf_env.stage, cf_env._next_arch(f"NoCol_LampShade_{idx}"), lx, 1.75, 2.38, 0.24, 0.24, 0.17, cf_env.mat_alum_dark, yaw_deg=45.0)
        cf_env.obbs_3d.append({"label": f"LampShade_{idx}", "cx": lx, "cy": 1.75, "hx": 0.14, "hy": 0.14, "yaw": 45.0, "z_min": 2.38, "z_max": 2.90})

    # North-East Prep Station
    cf_env.place_prop("table_packing_heavyduty_c01", 1.75, 2.95, yaw_deg=0.0)
    cf_env.place_prop("appliance_microwave_a01", 1.40, 2.95, yaw_deg=90.0, z_bottom=0.955, track_floor=False)
    cf_env.place_prop("kitchenware_bowl_b01", 2.15, 2.95, yaw_deg=0.0, z_bottom=0.955, track_floor=False)
    cf_env.place_prop("cleaning_trashCan_a01", 3.85, 3.25, yaw_deg=0.0)

    # Central & East Staggered Bistro Tables (replaces empty middle!)
    # Table 1 (center-north-east)
    cf_env.add_custom_table("BistroTable1", 1.45, 0.65, 0.78, 0.78, 0.75, cf_env.mat_oak, yaw_deg=12.0)
    cf_env.place_prop("dishware_mug_coffee_a01", 1.38, 0.70, yaw_deg=35.0, z_bottom=0.75, track_floor=False)
    cf_env.place_prop("kitchenware_bowl_b01", 1.60, 0.55, yaw_deg=0.0, z_bottom=0.75, track_floor=False)
    cf_env.place_prop("furniture_chair_wooden_old_a01", 0.68, 0.65, yaw_deg=15.0)
    cf_env.place_prop("furniture_chair_wooden_old_a01", 2.22, 0.65, yaw_deg=195.0)

    # Table 2 (east-south)
    cf_env.add_custom_table("BistroTable2", 2.65, -2.05, 0.78, 0.78, 0.75, cf_env.mat_oak, yaw_deg=-15.0)
    cf_env.place_prop("kitchenware_cup_a01", 2.55, -2.00, yaw_deg=0.0, z_bottom=0.75, track_floor=False)
    cf_env.place_prop("decor_book_b05", 2.80, -2.15, yaw_deg=-25.0, z_bottom=0.75, track_floor=False)
    cf_env.place_prop("furniture_chair_wooden_old_a01", 2.65, -1.25, yaw_deg=-90.0)
    cf_env.place_prop("furniture_chair_wooden_old_a01", 2.65, -2.85, yaw_deg=90.0)

    # Table 3 (center-south)
    cf_env.add_custom_table("BistroTable3", 0.05, -2.25, 0.74, 0.74, 0.75, cf_env.mat_oak, yaw_deg=0.0)
    cf_env.place_prop("dishware_mug_coffee_a01", 0.05, -2.25, yaw_deg=-40.0, z_bottom=0.75, track_floor=False)
    cf_env.place_prop("furniture_chair_wooden_old_a01", -0.68, -2.25, yaw_deg=0.0)
    cf_env.place_prop("furniture_chair_wooden_old_a01", 0.78, -2.25, yaw_deg=180.0)

    # South-West Lounge Corner over Rug
    cf_env.place_prop("furniture_couch_a01", -3.95, -1.55, yaw_deg=0.0)
    cf_env.add_custom_table("CafeCoffeeTable", -2.75, -1.55, 0.58, 1.05, 0.44, cf_env.mat_terrazzo)
    cf_env.place_prop("decor_book_b05", -2.75, -1.35, yaw_deg=20.0, z_bottom=0.44, track_floor=False)
    cf_env.place_prop("dishware_mug_coffee_a01", -2.75, -1.75, yaw_deg=-10.0, z_bottom=0.44, track_floor=False)
    cf_env.add_planter("CafePlanterSW", -4.15, -3.25)
    cf_env.add_planter("CafePlanterNE", 3.95, 2.75)

    cf_tb3 = [-1.45, -0.55, 0.0]
    cf_cf = [3.15, -0.35, 3.14]
    all_errs.extend(cf_env.validate(cf_tb3, cf_cf))
    if collect_geo is not None:
        collect_geo["05_cafe_lounge"] = cf_env.export_geometry()
    cf_env.save()
    spawns["05_cafe_lounge"] = {
        "size": [9.2, 7.4, 2.9],
        "tb3_spawn": cf_tb3,
        "cf_spawn": cf_cf,
        "cam_overview": {"pos": [4.00, -3.10, 4.10], "target": [-0.20, 0.25, 0.55], "fov": 1.32},
        "cam_eye": {"pos": [-3.70, -0.95, 1.22], "target": [0.25, 0.15, 0.45], "fov": 1.22},
    }

    if all_errs:
        raise RuntimeError("Validation errors:\n  " + "\n  ".join(all_errs))
    return spawns


def main() -> int:
    if not ASSETS_META.exists():
        print(f"Missing {ASSETS_META}. Run probe_simready.py first.", file=sys.stderr)
        return 1
    meta = json.loads(ASSETS_META.read_text(encoding="utf-8"))
    USD_DIR.mkdir(parents=True, exist_ok=True)
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)

    tex = generate_textures()
    spawns = build_all(meta, tex)
    spawns_path = WORLDS_DIR / "spawn_points.json"
    spawns_path.write_text(json.dumps(spawns, indent=2) + "\n", encoding="utf-8")

    for name, cfg in spawns.items():
        print(f"OK  usd/{name}.usda  size={cfg['size']}  tb3={cfg['tb3_spawn'][:2]}  cf={cfg['cf_spawn'][:2]}")
    print(f"Wrote {spawns_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
