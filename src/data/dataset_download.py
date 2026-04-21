from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from src.utils.io_utils import ensure_dir, write_json


DATASET_MANIFESTS: dict[str, dict[str, Any]] = {
    "batadal": {
        "homepage": "https://www.batadal.net/data.html",
        "notes": "BATADAL files can usually be downloaded directly from the official page.",
        "expected_files": ["BATADAL_dataset03.csv", "BATADAL_dataset04_manualflags.csv"],
        "direct_urls": [],
    },
    "wadi": {
        "homepage": "https://service.tib.eu/ldmservice/dataset/swat-and-wadi-datasets",
        "notes": "WADI often requires manual download from the mirror or iTrust distribution links.",
        "expected_files": ["WADI_14days_new.csv", "WADI_attackdataLABLE.csv"],
        "direct_urls": [],
    },
    "swat": {
        "homepage": "https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/",
        "notes": "SWaT access typically requires manual request and acceptance of dataset terms.",
        "expected_files": ["SWaT_Dataset_Normal_v1.csv", "SWaT_Dataset_Attack_v0.csv"],
        "direct_urls": [],
    },
}


def write_manifest(dataset: str, output_dir: str | Path) -> Path:
    output_dir = ensure_dir(output_dir)
    if dataset not in DATASET_MANIFESTS:
        raise ValueError(f"Unknown dataset '{dataset}'. Valid options: {sorted(DATASET_MANIFESTS)}")
    manifest_path = output_dir / "dataset_manifest.json"
    write_json(manifest_path, DATASET_MANIFESTS[dataset])
    instructions = output_dir / "README.txt"
    instructions.write_text(
        (
            f"Dataset: {dataset}\n"
            f"Homepage: {DATASET_MANIFESTS[dataset]['homepage']}\n"
            f"Expected files: {', '.join(DATASET_MANIFESTS[dataset]['expected_files'])}\n"
            f"Notes: {DATASET_MANIFESTS[dataset]['notes']}\n"
        ),
        encoding="utf-8",
    )
    return manifest_path


def download_files(dataset: str, output_dir: str | Path, overwrite: bool = False) -> list[Path]:
    manifest = DATASET_MANIFESTS.get(dataset)
    if manifest is None:
        raise ValueError(f"Unknown dataset '{dataset}'.")
    output = ensure_dir(output_dir)
    downloaded: list[Path] = []
    if not manifest["direct_urls"]:
        write_manifest(dataset, output)
        raise RuntimeError(
            f"No stable direct download URLs are bundled for '{dataset}'. "
            f"A manifest has been written to {output}. Download the official files manually and place them there."
        )
    for url in manifest["direct_urls"]:
        target = output / url.rsplit("/", 1)[-1]
        if target.exists() and not overwrite:
            downloaded.append(target)
            continue
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        target.write_bytes(response.content)
        downloaded.append(target)
    write_manifest(dataset, output)
    return downloaded

