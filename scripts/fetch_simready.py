#!/usr/bin/env python3
"""Selectively download NVIDIA SimReady assets from Hugging Face with strict disk hygiene."""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ID = "nvidia/simready-assets"
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "assets_simready"
TMP_CACHE = Path("/tmp/hf_simready_cache")

PACKAGES = [
    # Warehouse (10)
    "rack_h3m_s01",
    "rack_large_empty_a01",
    "pallet_a01",
    "palletJack_heavyDuty_a01",
    "crate_blue_a01",
    "crate_yellow_a01",
    "box_cardboard_a01",
    "box_cardboard_b01",
    "construction_trafficCone_18inch_a01",
    "drum_plastic_blue_a01",
    # Hospital (7 + shared cleaning_trashCan_a01)
    "bed_hospital_standard_a02",
    "cart_computer_a01",
    "screen_hospital_b01",
    "ultrasound_b01",
    "stool_mobile_padded_vinyl_a01",
    "container_system_sterilising_b01",
    "sign_hospital_board_a01",
    # Office (9)
    "desk_a01",
    "chair_office_amf_black_a01",
    "chair_office_fabric_manager_a01",
    "computer_monitor_office_a01",
    "computer_keyboard_a01",
    "computer_printer_office_a01",
    "cabinet_file_b04",
    "furniture_couch_a01",
    "cleaning_trashCan_a01",
    # Workshop / Robotics Lab (9)
    "furniture_workbench_modular_a01",
    "table_metal_a02",
    "equipment_mechanic_tool_cart_g01",
    "equipment_utility_cart_e01",
    "conveyor_belt_a02",
    "cabinet_drum_flammable_a02",
    "fireExtinguisher_abc_a03",
    "cleaning_wetFloorSign_folding_a01",
    "furniture_highstool_a01",
    # Cafe / Breakroom Lounge (6)
    "furniture_counter_coffeeStation_a01",
    "appliance_refrigerator_a01",
    "appliance_microwave_a01",
    "furniture_chair_wooden_old_a01",
    "kitchenware_cup_a01",
    "kitchenware_bowl_b01",
    # Extra Warehouse / Logistics / Lighting (9)
    "pallet_composition_a13",
    "handTruck_convertible_aluminum_a02",
    "table_packing_heavyduty_c01",
    "box_corrugated_brown_b07",
    "crate_red_a01",
    "crate_green_a01",
    "barrier_fence_metal_a02",
    "barrier_gate_safety_a02",
    "fixture_ceilingLamp_tube_a02",
    # Extra Hospital Signage (3)
    "sign_hospital_doNotEnter_a01",
    "sign_hospital_sidewall_a01",
    "sign_floor_movable_a01",
    # Extra Office / Workshop / Cafe Details (5)
    "decor_book_b05",
    "box_paper_office_burgundy_a01",
    "equipment_bench_vise_a01",
    "dishware_mug_coffee_a01",
    "dishware_coffeeMaker_enamel_old_a01",
]

MAX_TEX_DIM = 512
ORM_MAX_BYTES = 15 * 1024 * 1024
ALBEDO_KEYS = ("alb", "albedo", "basecolor", "base_color", "diffuse", "color")
ORM_KEYS = ("orm", "metallic", "roughness")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp"}


def check_free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def downscale_texture(img_path: Path) -> tuple[bool, int, int]:
    """Resize any texture larger than MAX_TEX_DIM in-place to save disk space."""
    if not img_path.exists() or img_path.suffix.lower() not in IMAGE_EXTS:
        return False, 0, 0
    old_bytes = img_path.stat().st_size
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            if max(w, h) <= MAX_TEX_DIM and old_bytes <= 2 * 1024 * 1024:
                return False, old_bytes, old_bytes
            if max(w, h) > MAX_TEX_DIM:
                scale = MAX_TEX_DIM / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
            else:
                resized = im.copy()
            tmp_path = img_path.with_suffix(img_path.suffix + ".tmp")
            fmt = "PNG" if img_path.suffix.lower() == ".png" else None
            save_kwargs = {"optimize": True} if fmt == "PNG" else {}
            resized.save(tmp_path, format=fmt, **save_kwargs)
            os.replace(tmp_path, img_path)
            return True, old_bytes, img_path.stat().st_size
    except Exception as exc:
        print(f"  [warn] resize failed for {img_path.name}: {exc}", flush=True)
        return False, old_bytes, old_bytes


def download_file_with_retry(rel_path: str, retries: int = 4) -> Path:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            downloaded = hf_hub_download(
                repo_id=REPO_ID,
                filename=rel_path,
                repo_type="dataset",
                token=False,
                local_dir=str(OUT_DIR),
                cache_dir=str(TMP_CACHE),
            )
            return Path(downloaded)
        except Exception as exc:
            last_err = exc
            wait = 2.0 * (attempt + 1)
            print(f"  [retry {attempt + 1}/{retries}] {rel_path}: {exc} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed downloading {rel_path}: {last_err}")


def is_albedo_name(name: str) -> bool:
    low = name.lower()
    return any(re.search(rf"(^|[_\-.]){k}([_\-.]|$)", low) or k in low for k in ALBEDO_KEYS)


def is_orm_name(name: str) -> bool:
    low = name.lower()
    return any(re.search(rf"(^|[_\-.]){k}([_\-.]|$)", low) or k in low for k in ORM_KEYS)


def collect_referenced_textures(pkg_dir: Path) -> set[str]:
    refs: set[str] = set()
    tex_pattern = re.compile(r"@([^@]*?Textures/[^@]+)@", re.IGNORECASE)
    for usda in pkg_dir.rglob("*.usda"):
        try:
            text = usda.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for match in tex_pattern.findall(text):
            norm = match.replace("\\", "/")
            idx = norm.lower().find("textures/")
            if idx != -1:
                refs.add(norm[idx:].lower())
    return refs


def process_package(pkg: str, api: HfApi) -> dict:
    pkg_dir = OUT_DIR / pkg
    root_json = pkg_dir / ".metadata" / "com.nvidia.simready.root_usds.json"
    if root_json.exists() and any((pkg_dir / "simready_usd").glob("*.usd*")):
        pkg_bytes = sum(f.stat().st_size for f in pkg_dir.rglob("*") if f.is_file())
        return {
            "pkg": pkg,
            "usd_files": 0,
            "tex_files": 0,
            "resized": 0,
            "disk_mb": pkg_bytes / 1e6,
            "skipped": True,
        }

    free_gb = check_free_gb(BASE_DIR)
    if free_gb < 14.0:
        raise RuntimeError(f"Aborted before {pkg}: free disk space {free_gb:.2f} GB < 14.0 GB")

    entries = list(api.list_repo_tree(REPO_ID, path_in_repo=pkg, recursive=True, repo_type="dataset"))
    files = [
        e for e in entries
        if getattr(e, "size", None) is not None
        and "/.thumbs/" not in e.path
        and "/source_assets/" not in e.path
    ]

    usd_and_meta = []
    tex_files = []
    for e in files:
        rel_in_pkg = e.path[len(pkg) + 1 :]
        if rel_in_pkg.startswith("simready_usd/Textures/"):
            tex_files.append(e)
        elif (
            rel_in_pkg in (
                "com.nvidia.simready.packaging.json",
                ".metadata/com.nvidia.simready.root_usds.json",
                ".metadata/LICENSE.txt",
            )
            or rel_in_pkg.startswith("simready_usd/")
        ):
            usd_and_meta.append(e)

    # 1. Download metadata & USD files first
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda e: download_file_with_retry(e.path), usd_and_meta))

    pkg_dir = OUT_DIR / pkg
    ref_tex = collect_referenced_textures(pkg_dir)

    # 2. Decide which textures to download
    selected_tex = []
    has_albedo = False
    for e in tex_files:
        tex_rel = e.path.split("simready_usd/", 1)[-1].lower()
        name = Path(e.path).name
        referenced = (not ref_tex) or (tex_rel in ref_tex)
        if not referenced:
            continue
        if is_albedo_name(name):
            has_albedo = True
            selected_tex.append(e)
        elif is_orm_name(name) and e.size <= ORM_MAX_BYTES:
            selected_tex.append(e)

    if not has_albedo:
        # Fallback for packages without standard albedo naming
        selected_tex = [e for e in tex_files if e.size <= ORM_MAX_BYTES]

    if selected_tex:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda e: download_file_with_retry(e.path), selected_tex))

    # 3. Downscale downloaded textures immediately to <= 512 px
    tex_dir = pkg_dir / "simready_usd" / "Textures"
    resized_count = 0
    if tex_dir.exists():
        for img_file in tex_dir.iterdir():
            if img_file.is_file():
                did_resize, _, _ = downscale_texture(img_file)
                if did_resize:
                    resized_count += 1

    pkg_bytes = sum(f.stat().st_size for f in pkg_dir.rglob("*") if f.is_file())
    return {
        "pkg": pkg,
        "usd_files": len(usd_and_meta),
        "tex_files": len(selected_tex),
        "resized": resized_count,
        "disk_mb": pkg_bytes / 1e6,
    }


def cleanup_caches() -> None:
    for cache_path in (
        TMP_CACHE,
        OUT_DIR / ".cache",
        Path.home() / ".cache" / "huggingface" / "hub" / "datasets--nvidia--simready-assets",
    ):
        if cache_path.exists():
            shutil.rmtree(cache_path, ignore_errors=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_CACHE.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=False)

    print(f"Starting download of {len(PACKAGES)} SimReady packages. Free disk: {check_free_gb(BASE_DIR):.2f} GB")
    total_mb = 0.0
    try:
        for idx, pkg in enumerate(PACKAGES, 1):
            info = process_package(pkg, api)
            total_mb += info["disk_mb"]
            # Periodically clear temp HF cache so disk usage stays bounded
            if TMP_CACHE.exists():
                shutil.rmtree(TMP_CACHE, ignore_errors=True)
                TMP_CACHE.mkdir(parents=True, exist_ok=True)
            print(
                f"[{idx:02d}/{len(PACKAGES)}] {pkg:40s} usd={info['usd_files']:2d} tex={info['tex_files']:2d} "
                f"(resized={info['resized']:2d}) size={info['disk_mb']:6.1f}MB free={check_free_gb(BASE_DIR):.2f}GB",
                flush=True,
            )
    finally:
        cleanup_caches()

    print(f"Done. Total SimReady footprint: {total_mb:.1f} MB. Free disk: {check_free_gb(BASE_DIR):.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
