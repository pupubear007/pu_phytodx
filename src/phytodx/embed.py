"""Images -> one vector each, with frozen models. Vectors are cached per (dataset, model) in
cache/embeddings/, so every image is read once per model; a stopped run continues where it was.

Models (weights go to the visible model/ folder, not a hidden cache):
  colorhist   8x8x8 RGB histogram. No model at all: the floor every real model has to beat.
  mistral     Mistral Multimodal Embed 1B (Apache-2.0); image + text + video in one space.
  siglip2     SigLIP 2 base (Apache-2.0); language-image contrastive.
  dinov2      DINOv2 large (Apache-2.0); vision only, self-supervised.
  dinov3      DINOv3 large (DINOv3 License; the Hugging Face repo asks you to accept it first).
  bioclip2    BioCLIP 2 (trained on the tree of life); biology-specific.

Only colorhist has been run by this project's tests. The Hugging Face names below were taken from
the model pages; `phytodx embed` prints a clear error if one has moved.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import paths

HF = {
    "mistral": "mistralai/Mistral-Multimodal-Embed-1B",
    "siglip2": "google/siglip2-base-patch16-224",
    "dinov2": "facebook/dinov2-large",
    "dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "bioclip2": "hf-hub:imageomics/bioclip-2",
}
MODELS = ["colorhist", *HF]
SAVE_EVERY = 20          # batches between saves of a running job


def device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _open(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def colorhist(images) -> np.ndarray:
    out = []
    for im in images:
        a = np.asarray(im.resize((128, 128)), dtype=np.uint8) // 32            # 8 levels per channel
        idx = a[..., 0].astype(int) * 64 + a[..., 1] * 8 + a[..., 2]
        out.append(np.bincount(idx.ravel(), minlength=512).astype(np.float32))
    return np.stack(out)


def load(model: str):
    """A function: list of PIL images -> array (n, d). Heavy imports happen here, not at start-up."""
    if model == "colorhist":
        return colorhist
    if model not in HF:
        raise SystemExit(f"unknown model {model!r}; choose from {MODELS}")
    cache = str(paths.model_dir())
    os.environ.setdefault("HF_HOME", cache)                 # weights in the visible model/ folder
    import torch
    dev = device()
    name = HF[model]
    if model == "mistral":
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(name, trust_remote_code=True, cache_folder=cache, device=dev)
        return lambda ims: np.asarray(st.encode(ims, convert_to_numpy=True, normalize_embeddings=True))
    if model == "bioclip2":
        import open_clip
        net, _, prep = open_clip.create_model_and_transforms(name, cache_dir=cache)
        net = net.to(dev).eval()

        def f(ims):
            with torch.no_grad():
                x = torch.stack([prep(im) for im in ims]).to(dev)
                return net.encode_image(x).float().cpu().numpy()
        return f
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(name, cache_dir=cache)
    net = AutoModel.from_pretrained(name, cache_dir=cache).to(dev).eval()

    def g(ims):
        with torch.no_grad():
            x = proc(images=ims, return_tensors="pt").to(dev)
            if hasattr(net, "get_image_features"):               # language-image models
                y = net.get_image_features(**x)
            else:                                                # vision-only: the class token
                y = net(**x).last_hidden_state[:, 0]
            return y.float().cpu().numpy()
    return g


def emb_paths(dataset: str, model: str) -> tuple[Path, Path]:
    d = paths.emb_dir()
    return d / f"{dataset}__{model}.npy", d / f"{dataset}__{model}.json"


def embed_dataset(rows: list[dict], dataset: str, model: str, batch: int = 16, encoder=None,
                  log=print) -> np.ndarray:
    """Vectors for every row of a dataset index, in index order. Cached; continues a stopped run.
    Unreadable images get a row of zeros and are listed in the .json next to the vectors."""
    npy, meta_p = emb_paths(dataset, model)
    files = [r["path"] for r in rows]
    done, X, bad = 0, None, []
    if npy.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text())
        if meta.get("files", [])[:meta.get("done", 0)] == files[:meta.get("done", 0)]:
            X, done, bad = np.load(npy), meta["done"], meta.get("bad", [])
            if done >= len(files) and len(X) == len(files):
                return X
            X = X[:done]
    encoder = encoder or load(model)
    parts = [X] if X is not None and done else []

    def save(n):
        arr = np.concatenate(parts) if parts else np.zeros((0, 1), dtype=np.float32)
        np.save(npy, arr)
        meta_p.write_text(json.dumps({"dataset": dataset, "model": model, "done": n, "files": files, "bad": bad}))

    for b, s in enumerate(range(done, len(files), batch)):
        chunk = files[s:s + batch]
        ims, ok = [], []
        for i, p in enumerate(chunk):
            try:
                ims.append(_open(p))
                ok.append(i)
            except Exception:  # noqa: BLE001 - a broken image must not stop the run
                bad.append(p)
        vec = np.asarray(encoder(ims), dtype=np.float32) if ims else np.zeros((0, 1), dtype=np.float32)
        d = vec.shape[1] if len(vec) else (parts[0].shape[1] if parts else 1)
        out = np.zeros((len(chunk), d), dtype=np.float32)
        if len(vec):
            out[ok] = vec
        parts.append(out)
        if (b + 1) % SAVE_EVERY == 0:
            save(s + len(chunk))
            log(f"  {dataset} / {model}: {s + len(chunk)} of {len(files)}")
    save(len(files))
    if bad:
        log(f"  {len(bad)} unreadable images (rows of zeros); listed in {meta_p.name}")
    return np.concatenate(parts)


def load_features(rows: list[dict], dataset: str, models: list[str]) -> np.ndarray:
    """The cached vectors of one or more models, each scaled to length 1, side by side (fusion by
    concatenation: every model then counts the same, whatever the size of its vectors)."""
    parts = []
    for m in models:
        npy, meta_p = emb_paths(dataset, m)
        if not npy.is_file():
            raise SystemExit(f"no vectors for {dataset} / {m}. Run: phytodx embed {dataset} --model {m}")
        meta = json.loads(meta_p.read_text())
        if meta.get("done") != len(rows) or meta.get("files") != [r["path"] for r in rows]:
            raise SystemExit(f"vectors for {dataset} / {m} do not match the index (unfinished, or the "
                             f"index changed). Run: phytodx embed {dataset} --model {m}")
        X = np.load(npy).astype(np.float64)
        n = np.linalg.norm(X, axis=1, keepdims=True)
        n[n == 0] = 1
        parts.append(X / n)
    return np.concatenate(parts, axis=1)
