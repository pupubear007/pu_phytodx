"""Runs without any model or download: tiny made-up datasets with the real folder names, and the
colour-histogram vectors."""
import csv

import numpy as np
import pytest
from PIL import Image

from phytodx import cli, datasets, embed, paths, probe

COLORS = {"tomato_healthy": (40, 160, 40), "tomato_late_blight": (90, 60, 30), "potato_late_blight": (60, 60, 90),
          "apple_scab": (150, 150, 40)}
PD = {"tomato_healthy": "Tomato leaf", "tomato_late_blight": "Tomato leaf late blight",
      "potato_late_blight": "Potato leaf late blight", "apple_scab": "Apple Scab Leaf"}
PV = {"tomato_healthy": "Tomato___healthy", "tomato_late_blight": "Tomato___Late_blight",
      "potato_late_blight": "Potato___Late_blight", "apple_scab": "Apple___Apple_scab"}


def _images(folder, color, n, rng):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        a = np.clip(np.array(color) + rng.integers(-25, 25, (32, 32, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(a).save(folder / f"{i}.jpg")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYTODX_HOME", str(tmp_path))
    rng = np.random.default_rng(0)
    for cid, color in COLORS.items():
        _images(tmp_path / "data/plantdoc/train" / PD[cid], color, 12, rng)
        _images(tmp_path / "data/plantdoc/test" / PD[cid], color, 5, rng)
        _images(tmp_path / "data/plantvillage/raw/color" / PV[cid], color, 10, rng)
    _images(tmp_path / "data/plantvillage/raw/color/Tomato___Target_Spot", (200, 30, 30), 6, rng)   # not in plantdoc
    return tmp_path


def test_class_table_lines_up():
    rows = datasets.classes()
    ids = [r["class_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 38
    assert sum(bool(r["plantdoc"]) for r in rows) == 28
    assert all(r["plantvillage"] for r in rows)
    assert {r["agent"] for r in rows} == {"fungus", "oomycete", "bacterium", "virus", "mite", "healthy"}
    assert all((r["agent"] == "healthy") == (r["condition"] == "healthy") for r in rows)


def test_index_maps_both_datasets_to_one_class_id(home):
    pd, pv = datasets.build_index("plantdoc"), datasets.build_index("plantvillage")
    assert {r["split"] for r in pd} == {"train", "test"} and {r["split"] for r in pv} == {"all"}
    assert {r["class_id"] for r in pd} == set(COLORS)
    assert {r["class_id"] for r in pv} == set(COLORS) | {"tomato_target_spot"}
    late = next(r for r in pd if r["source_class"] == "Potato leaf late blight")
    assert (late["host"], late["agent"]) == ("potato", "oomycete")
    assert datasets.load_index("plantdoc") == pd


def test_unknown_folder_is_reported_and_kept(home, capsys):
    (home / "data/plantdoc/train/Mystery leaf").mkdir()
    Image.new("RGB", (8, 8)).save(home / "data/plantdoc/train/Mystery leaf/a.jpg")
    rows = datasets.build_index("plantdoc")
    assert "Mystery leaf" in capsys.readouterr().out
    assert any(r["class_id"] == "mystery_leaf" and r["host"] == "" for r in rows)


def test_embed_caches_and_resumes(home, monkeypatch):
    rows = datasets.build_index("plantdoc")
    calls = []

    def enc(ims):
        calls.append(len(ims))
        return embed.colorhist(ims)

    monkeypatch.setattr(embed, "SAVE_EVERY", 1)
    X = embed.embed_dataset(rows, "plantdoc", "colorhist", batch=8, encoder=enc)
    assert X.shape == (len(rows), 512) and sum(calls) == len(rows)
    calls.clear()
    assert np.array_equal(embed.embed_dataset(rows, "plantdoc", "colorhist", encoder=enc), X) and not calls
    # a run that stopped half way: only the rest is read
    npy, meta = embed.emb_paths("plantdoc", "colorhist")
    import json
    m = json.loads(meta.read_text())
    m["done"] = 16
    meta.write_text(json.dumps(m))
    np.save(npy, X[:16])
    X2 = embed.embed_dataset(rows, "plantdoc", "colorhist", batch=8, encoder=enc)
    assert sum(calls) == len(rows) - 16 and np.allclose(X2, X)


def test_unreadable_image_does_not_stop_the_run(home):
    (home / "data/plantdoc/train/Tomato leaf/broken.jpg").write_bytes(b"not an image")
    rows = datasets.build_index("plantdoc")
    X = embed.embed_dataset(rows, "plantdoc", "colorhist", batch=4)
    i = next(k for k, r in enumerate(rows) if r["path"].endswith("broken.jpg"))
    assert len(X) == len(rows) and not X[i].any() and X[i - 1].any()


def test_load_features_refuses_stale_vectors(home):
    rows = datasets.build_index("plantdoc")
    embed.embed_dataset(rows, "plantdoc", "colorhist")
    assert embed.load_features(rows, "plantdoc", ["colorhist", "colorhist"]).shape == (len(rows), 1024)
    with pytest.raises(SystemExit):
        embed.load_features(rows[:-1], "plantdoc", ["colorhist"])
    with pytest.raises(SystemExit):
        embed.load_features(rows, "plantdoc", ["mistral"])


def test_score_and_error_groups():
    s = probe.score(["a", "a", "b", "b", "c"], ["a", "b", "b", "b", "a"])
    assert s.accuracy == pytest.approx(0.6) and s.recall == {"a": 0.5, "b": 1.0, "c": 0.0}
    assert s.macro_f1 == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert probe.top_confusions(s)[0][2] == 1
    info = {"t_h": {"host": "tomato", "agent": "healthy"}, "t_lb": {"host": "tomato", "agent": "oomycete"},
            "p_lb": {"host": "potato", "agent": "oomycete"}}
    g = probe.error_groups(["t_lb", "t_lb", "t_h", "t_h"], ["p_lb", "t_h", "t_lb", "t_h"], info)
    assert g["errors"] == 3 and g["same_agent"] == pytest.approx(1 / 3) and g["same_host"] == pytest.approx(2 / 3)
    assert g["diseased_called_healthy"] == pytest.approx(1 / 3) and g["healthy_called_diseased"] == pytest.approx(1 / 3)


def test_few_shot_takes_k_per_class():
    y = np.array(["a"] * 10 + ["b"] * 3)
    k = probe.few_shot(y, 5, seed=1)
    assert (y[k] == "a").sum() == 5 and (y[k] == "b").sum() == 3
    assert not np.array_equal(k, probe.few_shot(y, 5, seed=2))


@pytest.mark.parametrize("head", probe.HEADS)
def test_heads_separate_easy_classes(head):
    rng = np.random.default_rng(0)
    C = rng.normal(size=(3, 20)) * 4
    y = np.repeat(np.array(["a", "b", "c"]), 30)
    X = C[np.repeat(np.arange(3), 30)] + rng.normal(size=(90, 20))
    tr = np.arange(90) % 3 != 0
    assert (probe.predict(head, X[tr], y[tr], X[~tr]) == y[~tr]).mean() > 0.95


def test_cli_end_to_end(home, capsys):
    cli.run(["index", "plantdoc", "plantvillage"])
    cli.run(["embed", "plantdoc"])
    cli.run(["embed", "plantvillage"])
    cli.run(["probe", "plantdoc"])
    cli.run(["probe", "plantvillage", "--test", "plantdoc", "--shots", "3", "--seeds", "2", "--name", "lab2field"])
    cli.run(["status"])
    out = capsys.readouterr().out
    assert "vectors: colorhist" in out
    res = home / "results"
    with (res / "plantdoc_to_plantdoc__colorhist/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["head"] for r in rows] == list(probe.HEADS) and all(r["runs"] == "1" for r in rows)
    assert all(r["test_images"] == "20" and float(r["accuracy"]) > 0.9 for r in rows)
    with (res / "lab2field/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    # tomato_target_spot is only in plantvillage: it must not be trained on
    assert all(r["runs"] == "2" and r["train_images"] == "12" and r["classes"] == "4" for r in rows)
    for name in ("confusion.csv", "recall_per_class.csv", "error_groups.csv", "top_confusions.csv"):
        assert (res / "lab2field" / name).is_file()
    assert list((home / "log").glob("probe_lab2field_*.log")) and list((home / "log").glob("embed_*.log"))
