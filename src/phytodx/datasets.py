"""Public plant disease datasets: where they come from, how to download them, and one index per
dataset (a CSV with one row per image).

classes.csv lines the datasets up: one row per (host, condition) with the folder name each dataset
uses for it and the kind of causal agent (fungus, oomycete, bacterium, virus, mite, healthy). The
agent column is what the error analysis groups by.

  plantvillage   laboratory photos, one leaf on a plain background (38 classes)
  plantdoc       photos from the web / the field (28 classes, all of them also in plantvillage)
  plantwild      in-the-wild photos (license: non-commercial, no derivatives; research use only)
"""
from __future__ import annotations

import csv
import re
import subprocess
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from . import paths

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FIELDS = ["path", "dataset", "split", "source_class", "class_id", "host", "condition", "agent"]


@dataclass(frozen=True)
class Source:
    name: str
    kind: str                 # "git" or "hf" (a Hugging Face dataset repo)
    url: str
    license: str
    note: str
    sparse: tuple[str, ...] = ()        # git: only check out these folders
    image_root: str = ""                # folder (inside the download) that holds the images
    splits: tuple[str, ...] = ()        # sub-folders that are splits (each holds class folders)


SOURCES = {
    "plantdoc": Source(
        "plantdoc", "git", "https://github.com/pratikkayal/PlantDoc-Dataset",
        "CC BY 4.0", "Singh et al. 2020. train/ and test/ folders, one folder per class.",
        splits=("train", "test")),
    "plantvillage": Source(
        "plantvillage", "git", "https://github.com/spMohanty/PlantVillage-Dataset",
        "see the dataset's own README (check before redistributing)",
        "Hughes & Salathe 2015. Only raw/color is downloaded (not the grayscale / segmented copies).",
        sparse=("raw/color",), image_root="raw/color"),
    "plantwild": Source(
        "plantwild", "hf", "uqtwei2/PlantWild",
        "CC BY-NC-ND 4.0 (non-commercial, no derivatives)",
        "Wei et al. 2024. The folder layout has not been checked by this project yet: after the "
        "download, `phytodx index plantwild` reports what it found."),
}


def classes() -> list[dict]:
    with resources.files("phytodx").joinpath("classes.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def class_lookup(dataset: str) -> dict[str, dict]:
    """dataset's folder name -> its row in classes.csv."""
    return {r[dataset]: r for r in classes() if r.get(dataset)}


def dataset_dir(name: str) -> Path:
    return paths.data_dir() / name


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def download(name: str) -> Path:
    """Download a dataset into data/<name> (skipped when it is already there)."""
    src = SOURCES[name]
    dest = dataset_dir(name)
    if dest.is_dir() and any(dest.iterdir()):
        print(f"{name}: already in {dest}")
        return dest
    print(f"{name}: {src.url}\n  license: {src.license}\n  {src.note}")
    if src.kind == "git":
        if src.sparse:
            _run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", src.url, str(dest)])
            _run(["git", "sparse-checkout", "set", *src.sparse], cwd=dest)
        else:
            _run(["git", "clone", "--depth", "1", src.url, str(dest)])
    elif src.kind == "hf":
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise SystemExit("this dataset needs huggingface_hub: pip install -e '.[models]'") from e
        snapshot_download(repo_id=src.url, repo_type="dataset", local_dir=str(dest))
    return dest


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def scan(name: str, root: Path | None = None) -> tuple[list[dict], list[str]]:
    """(rows, class folders with no line in classes.csv). A class folder is the folder an image
    sits in; a split is 'train' / 'test' / ... when one of the folders above it is named so."""
    src = SOURCES.get(name)
    root = Path(root) if root else dataset_dir(name)
    base = root / src.image_root if src and src.image_root else root
    if not base.is_dir():
        raise SystemExit(f"{name}: {base} not found. Run: phytodx download {name}")
    known = class_lookup(name) if name in ("plantdoc", "plantvillage") else {}
    split_names = {"train", "test", "val", "valid", "validation"}
    rows, unknown = [], set()
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("."):
            continue
        rel = p.relative_to(base).parts
        if ".git" in rel or len(rel) < 2:
            continue
        folder = rel[-2]
        split = next((s.lower() for s in rel[:-2] if s.lower() in split_names), "all")
        c = known.get(folder)
        if c is None and known:
            unknown.add(folder)
        rows.append({
            "path": str(p), "dataset": name, "split": split, "source_class": folder,
            "class_id": c["class_id"] if c else slug(folder),
            "host": c["host"] if c else "", "condition": c["condition"] if c else "",
            "agent": c["agent"] if c else "",
        })
    return rows, sorted(unknown)


def index_path(name: str) -> Path:
    return paths.index_dir() / f"{name}.csv"


def build_index(name: str, root: Path | None = None) -> list[dict]:
    rows, unknown = scan(name, root)
    with index_path(name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n_class = len({r["class_id"] for r in rows})
    by_split: dict[str, int] = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"{name}: {len(rows)} images, {n_class} classes, splits {by_split} -> {index_path(name)}")
    if unknown:
        print(f"  folders with no line in classes.csv (kept under their own name): {unknown}")
    return rows


def load_index(name: str) -> list[dict]:
    p = index_path(name)
    if not p.is_file():
        raise SystemExit(f"{name}: no index yet. Run: phytodx index {name}")
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
