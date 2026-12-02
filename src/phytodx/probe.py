"""Classifiers on frozen vectors, and the tables a run writes.

Heads
  linear      logistic regression on the vectors (the usual "linear probe")
  prototype   nearest class mean, by cosine similarity (no fitting; works with one image per class)
  knn         the 5 most similar training images vote, weighted by similarity

Protocols
  in-domain      train and test come from one dataset (its own train / test split, or a stratified
                 random split when it has none)
  cross-domain   train on one dataset, test on another, on the classes they share
                 (plantvillage -> plantdoc is the laboratory-to-field test)
  few-shot       --shots K: only K training images per class, repeated over --seeds

What a run reports: accuracy, macro F1 (every class counts the same, however many images it has),
recall per class, the confusion table, and where the mistakes go: same host?, same kind of causal
agent (fungus, bacterium, virus, ...)?
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADS = ("linear", "prototype", "knn")


def _unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def predict(head: str, Xtr, ytr, Xte, seed: int = 0) -> np.ndarray:
    classes = np.unique(ytr)
    if head == "prototype":
        P = _unit(np.stack([Xtr[ytr == c].mean(0) for c in classes]))
        return classes[(_unit(Xte) @ P.T).argmax(1)]
    if head == "knn":
        k = min(5, len(Xtr))
        A, B = _unit(Xte), _unit(Xtr)
        col = np.searchsorted(classes, ytr)
        out = np.empty(len(Xte), dtype=int)
        for s in range(0, len(A), 512):                      # in slices: never a test x train table
            S = A[s:s + 512] @ B.T
            top = np.argpartition(-S, k - 1, axis=1)[:, :k]
            votes = np.zeros((len(S), len(classes)))
            r = np.arange(len(S))
            for j in range(k):
                np.add.at(votes, (r, col[top[:, j]]), S[r, top[:, j]])
            out[s:s + 512] = votes.argmax(1)
        return classes[out]
    if head == "linear":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if len(classes) < 2:
            return np.full(len(Xte), classes[0])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=seed))
        return clf.fit(Xtr, ytr).predict(Xte)
    raise SystemExit(f"unknown head {head!r}; choose from {HEADS}")


def few_shot(y: np.ndarray, shots: int, seed: int) -> np.ndarray:
    """Row numbers: `shots` random rows per class (all of a class that has fewer)."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        keep.extend(rng.choice(rows, min(shots, len(rows)), replace=False))
    return np.sort(np.array(keep, dtype=int))


def split_rows(rows: list[dict], seed: int, test_share: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """(train rows, test rows): the dataset's own split when it has one, else a stratified one."""
    split = np.array([r["split"] for r in rows])
    if "test" in split and "train" in split:
        return np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    y = np.array([r["class_id"] for r in rows])
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = max(1, int(round(len(idx) * test_share))) if len(idx) > 1 else 0
        te.extend(idx[:n])
        tr.extend(idx[n:])
    return np.sort(np.array(tr, dtype=int)), np.sort(np.array(te, dtype=int))


@dataclass
class Scores:
    accuracy: float
    macro_f1: float
    recall: dict
    confusion: np.ndarray       # true x predicted, in `classes` order
    classes: list


def score(y_true, y_pred) -> Scores:
    classes = sorted(set(y_true) | set(y_pred))
    ix = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[ix[t], ix[p]] += 1
    tp = np.diag(M).astype(float)
    support, called = M.sum(1), M.sum(0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    pre = np.divide(tp, called, out=np.zeros_like(tp), where=called > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros_like(tp), where=(pre + rec) > 0)
    seen = support > 0                                  # classes that really occur in the test set
    return Scores(float(tp.sum() / max(1, M.sum())), float(f1[seen].mean()) if seen.any() else 0.0,
                  {c: float(rec[ix[c]]) for c in classes if support[ix[c]] > 0}, M, classes)


def error_groups(y_true, y_pred, info: dict[str, dict]) -> dict:
    """Of the mistakes: how many stay on the same host, and how many stay within the same kind of
    causal agent. info: class_id -> {'host', 'agent'} (classes without them are left out)."""
    wrong = [(t, p) for t, p in zip(y_true, y_pred) if t != p
             and info.get(t, {}).get("host") and info.get(p, {}).get("host")]
    n = len(wrong)
    same_host = sum(info[t]["host"] == info[p]["host"] for t, p in wrong)
    same_agent = sum(info[t]["agent"] == info[p]["agent"] for t, p in wrong)
    sick_as_healthy = sum(info[t]["agent"] != "healthy" and info[p]["agent"] == "healthy" for t, p in wrong)
    healthy_as_sick = sum(info[t]["agent"] == "healthy" and info[p]["agent"] != "healthy" for t, p in wrong)
    share = (lambda k: k / n if n else 0.0)
    return {"errors": n, "same_host": share(same_host), "same_agent": share(same_agent),
            "diseased_called_healthy": share(sick_as_healthy), "healthy_called_diseased": share(healthy_as_sick)}


def write_run(out: Path, summary: list[dict], last: Scores, groups: dict, pairs: list[tuple]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with (out / "confusion.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted", *last.classes])
        for c, row in zip(last.classes, last.confusion):
            w.writerow([c, *row.tolist()])
    with (out / "recall_per_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "recall"])
        for c, r in sorted(last.recall.items(), key=lambda kv: kv[1]):
            w.writerow([c, f"{r:.4f}"])
    with (out / "error_groups.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "value"])
        for k, v in groups.items():
            w.writerow([k, v if isinstance(v, int) else f"{v:.4f}"])
    with (out / "top_confusions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "predicted", "images"])
        w.writerows(pairs)


def top_confusions(s: Scores, n: int = 25) -> list[tuple]:
    M = s.confusion.copy()
    np.fill_diagonal(M, 0)
    order = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0][:n]
    return [(s.classes[i], s.classes[j], int(M[i, j])) for i, j in order if M[i, j] > 0]


def run(train_rows, Xtr_all, test_rows, Xte_all, *, same_dataset: bool, heads=HEADS, shots: int | None = None,
        seeds: int = 5, label: str = "", out: Path | None = None, log=print) -> list[dict]:
    """Fit and score every head over the seeds; returns the summary rows (mean and spread)."""
    ytr_all = np.array([r["class_id"] for r in train_rows])
    yte_all = np.array([r["class_id"] for r in test_rows])
    info = {r["class_id"]: {"host": r["host"], "agent": r["agent"]} for r in [*train_rows, *test_rows]}
    summary, last, last_pred, last_true = [], None, None, None
    for head in heads:
        acc, f1 = [], []
        for seed in range(seeds):
            if same_dataset:
                tr, te = split_rows(train_rows, seed)
                Xtr, ytr, Xte, yte = Xtr_all[tr], ytr_all[tr], Xte_all[te], yte_all[te]
            else:
                shared = np.intersect1d(ytr_all, yte_all)
                tr, te = np.flatnonzero(np.isin(ytr_all, shared)), np.flatnonzero(np.isin(yte_all, shared))
                Xtr, ytr, Xte, yte = Xtr_all[tr], ytr_all[tr], Xte_all[te], yte_all[te]
            if shots:
                k = few_shot(ytr, shots, seed)
                Xtr, ytr = Xtr[k], ytr[k]
            if not len(Xtr) or not len(Xte):
                raise SystemExit("nothing to train or test on (no shared classes, or an empty split)")
            pred = predict(head, Xtr, ytr, Xte, seed)
            s = score(yte.tolist(), pred.tolist())
            acc.append(s.accuracy)
            f1.append(s.macro_f1)
            last, last_pred, last_true = s, pred.tolist(), yte.tolist()
            if not shots and (not same_dataset or {"train", "test"} <= {r["split"] for r in train_rows}):
                break                                   # a fixed split and no sampling: one run is all there is
        row = {"run": label, "head": head, "shots": shots or "all", "runs": len(acc),
               "train_images": len(ytr), "test_images": len(yte), "classes": len(np.unique(yte)),
               "accuracy": f"{np.mean(acc):.4f}", "accuracy_sd": f"{np.std(acc):.4f}",
               "macro_f1": f"{np.mean(f1):.4f}", "macro_f1_sd": f"{np.std(f1):.4f}"}
        summary.append(row)
        log(f"  {head:<10} accuracy {np.mean(acc):.3f} ± {np.std(acc):.3f}   macro F1 {np.mean(f1):.3f} ± "
            f"{np.std(f1):.3f}   ({len(acc)} run{'s' if len(acc) > 1 else ''}, {len(yte)} test images)")
    if out is not None:
        write_run(out, summary, last, error_groups(last_true, last_pred, info), top_confusions(last))
    return summary
