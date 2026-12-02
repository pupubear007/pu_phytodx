"""Command line.

  phytodx status                               what is downloaded, indexed and embedded
  phytodx download plantdoc                    into data/plantdoc
  phytodx index plantdoc                       data/index/plantdoc.csv (one row per image)
  phytodx embed plantdoc --model mistral       cache/embeddings/plantdoc__mistral.npy
  phytodx probe plantdoc --models mistral      in-domain: its own train / test split
  phytodx probe plantvillage --test plantdoc --models mistral dinov2     laboratory -> field
  phytodx probe plantdoc --models mistral --shots 5                      5 images per class

Several names after --models = their vectors side by side (fusion). Every probe run writes its
tables to results/<name>/ and a copy of what it printed to log/.
"""
from __future__ import annotations

import argparse
import sys
import time

from . import __version__, datasets, embed, paths, probe


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()


def cmd_status(_):
    print(f"pu_phytodx {__version__}   home: {paths.root()}")
    for name, src in datasets.SOURCES.items():
        d, ix = datasets.dataset_dir(name), datasets.index_path(name)
        have = "downloaded" if d.is_dir() and any(d.iterdir()) else "not downloaded"
        n = f"{len(datasets.load_index(name))} images indexed" if ix.is_file() else "no index"
        done = [m for m in embed.MODELS if embed.emb_paths(name, m)[0].is_file()]
        print(f"  {name:<13} {have:<15} {n:<22} vectors: {', '.join(done) or '-'}\n"
              f"  {'':<13} license: {src.license}")


def cmd_download(a):
    for name in a.dataset:
        datasets.download(name)
        datasets.build_index(name)


def cmd_index(a):
    for name in a.dataset:
        datasets.build_index(name, a.root)


def cmd_embed(a):
    log = Tee(paths.log_dir() / f"embed_{time.strftime('%Y%m%d-%H%M%S')}.log")
    rows = datasets.load_index(a.dataset)
    for m in a.model:
        t = time.time()
        X = embed.embed_dataset(rows, a.dataset, m, batch=a.batch, log=log)
        log(f"{a.dataset} / {m}: {X.shape[0]} images x {X.shape[1]} numbers  ({time.time() - t:.0f} s)")


def cmd_probe(a):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    test = a.test or a.dataset
    label = a.name or f"{a.dataset}_to_{test}__{'+'.join(a.models)}" + (f"__{a.shots}shot" if a.shots else "")
    log = Tee(paths.log_dir() / f"probe_{label}_{stamp}.log")
    tr_rows = datasets.load_index(a.dataset)
    Xtr = embed.load_features(tr_rows, a.dataset, a.models)
    if test == a.dataset:
        te_rows, Xte = tr_rows, Xtr
    else:
        te_rows = datasets.load_index(test)
        Xte = embed.load_features(te_rows, test, a.models)
    log(f"{label}: train on {a.dataset}, test on {test}; vectors: {' + '.join(a.models)} ({Xtr.shape[1]} numbers)")
    out = paths.results_dir() / label
    probe.run(tr_rows, Xtr, te_rows, Xte, same_dataset=test == a.dataset, heads=a.heads, shots=a.shots,
              seeds=a.seeds, label=label, out=out, log=log)
    log(f"tables: {out}")


def run(argv=None):
    p = argparse.ArgumentParser(prog="phytodx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    s = sub.add_parser("download")
    s.add_argument("dataset", nargs="+", choices=list(datasets.SOURCES))
    s.set_defaults(fn=cmd_download)
    s = sub.add_parser("index")
    s.add_argument("dataset", nargs="+")
    s.add_argument("--root", help="index images from this folder instead of data/<dataset> (one folder per class)")
    s.set_defaults(fn=cmd_index)
    s = sub.add_parser("embed")
    s.add_argument("dataset")
    s.add_argument("--model", nargs="+", default=["colorhist"], choices=embed.MODELS)
    s.add_argument("--batch", type=int, default=16)
    s.set_defaults(fn=cmd_embed)
    s = sub.add_parser("probe")
    s.add_argument("dataset", help="the dataset to train on")
    s.add_argument("--test", help="the dataset to test on (default: the same one)")
    s.add_argument("--models", nargs="+", default=["colorhist"], choices=embed.MODELS)
    s.add_argument("--heads", nargs="+", default=list(probe.HEADS), choices=probe.HEADS)
    s.add_argument("--shots", type=int, help="training images per class (default: all)")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--name", help="name of the results folder")
    s.set_defaults(fn=cmd_probe)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    run(sys.argv[1:])
