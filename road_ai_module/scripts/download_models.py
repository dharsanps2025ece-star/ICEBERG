"""Explicit, user-controlled model weight downloader for the Road AI Perception Module."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import MODELS_DIR, ModelSpec, build_default_model_registry


def download_from_url(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def download_model(spec: ModelSpec, force: bool = False) -> Path:
    target = Path(spec.weights_path)
    if target.exists() and not force:
        print(f"[SKIP] '{spec.name}' already exists at {target}")
        return target

    print(f"[INFO] Downloading '{spec.name}' ({spec.architecture})")
    print(f"       Source : {spec.source_url}")
    print(f"       License: {spec.license_name}")
    target.parent.mkdir(parents=True, exist_ok=True)

    if spec.hf_repo_id and spec.hf_filename:
        from huggingface_hub import hf_hub_download

        cached_path = Path(
            hf_hub_download(repo_id=spec.hf_repo_id, filename=spec.hf_filename)
        )
        shutil.copy2(cached_path, target)
    elif spec.direct_url:
        download_from_url(spec.direct_url, target)
    elif spec.ultralytics_builtin:
        from ultralytics import YOLO

        # Ultralytics downloads the built-in checkpoint to cwd or cache; move/copy to target
        temp_model = YOLO(spec.ultralytics_builtin)
        ckpt_path = Path(getattr(temp_model, "ckpt_path", spec.ultralytics_builtin))
        if ckpt_path.exists():
            shutil.copy2(ckpt_path, target)
        else:
            raise FileNotFoundError(
                f"Expected Ultralytics checkpoint '{spec.ultralytics_builtin}' not found after init."
            )
    else:
        raise ValueError(f"No download source configured for model '{spec.name}'.")

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"[DONE] Saved '{spec.name}' to {target} ({size_mb:.2f} MB)")
    return target


def main(argv: List[str] | None = None) -> int:
    registry = build_default_model_registry(MODELS_DIR)
    parser = argparse.ArgumentParser(
        description="Download verified pretrained weights into models/."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["road_damage"],
        help=f"Model keys to download, or 'all'. Available: {', '.join(sorted(registry.keys()))}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download weights even if the file already exists locally.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available pretrained models, licenses, and local status without downloading.",
    )
    args = parser.parse_args(argv)

    if args.list:
        for name, spec in registry.items():
            status = "PRESENT" if spec.weights_path.exists() else "MISSING"
            print(f"- {name} [{status}]")
            print(f"    Arch   : {spec.architecture}")
            print(f"    Dataset: {spec.dataset}")
            print(f"    License: {spec.license_name}")
            print(f"    Source : {spec.source_url}")
            print(f"    File   : {spec.weights_path}")
        return 0

    selected = list(registry.keys()) if "all" in args.models else args.models
    for name in selected:
        if name not in registry:
            print(f"[ERROR] Unknown model '{name}'. Available: {sorted(registry.keys())}")
            return 1

    for name in selected:
        download_model(registry[name], force=args.force)

    return 0


if __name__ == "__main__":
    sys.exit(main())
