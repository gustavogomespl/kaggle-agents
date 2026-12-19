"""
Offline benchmark for LLM-guided weight surgery (no Kaggle, no GPU needed).

Trains a 5-fold PyTorch MLP on a bundled sklearn dataset, writes the same
weight-surgery contract the developer is asked to write (fold_k.pt + entry.py),
then runs the search through the real subprocess worker with each proposer.
The honest number is the TEST score: a split the search never sees.

  uv run python scripts/weight_surgery_benchmark.py --proposers none random llm --seeds 0 1 2

`llm` uses the configured developer LLM (e.g. LLM_PROVIDER=gemini,
LLM_MODEL=gemini-3-flash-preview, GOOGLE_API_KEY=...). Without a key, run
`none random` only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from kaggle_agents.optimization import weight_surgery as ws


ENTRY = textwrap.dedent(
    '''
    import numpy as np, torch
    from pathlib import Path
    from sklearn.metrics import log_loss
    HERE = Path(__file__).parent
    D = np.load(HERE / "data.npz")
    N_FOLDS = int(D["n_folds"]); N_CLASSES = int(D["n_classes"]); HIDDEN = int(D["hidden"])

    def build():
        return torch.nn.Sequential(
            torch.nn.Linear(D["X"].shape[1], HIDDEN), torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, N_CLASSES))

    def load_models():
        models = []
        for k in range(N_FOLDS):
            m = build(); m.load_state_dict(torch.load(HERE / f"fold_{k}.pt")); m.eval(); models.append(m)
        return models

    def _proba(m, X):
        with torch.no_grad():
            return torch.softmax(m(torch.tensor(X, dtype=torch.float32)), 1).numpy()

    def oof(models):
        out = np.zeros((len(D["y"]), N_CLASSES))
        for k, m in enumerate(models):
            idx = np.where(D["folds"] == k)[0]
            out[idx] = _proba(m, D["X"][idx])
        return out

    def evaluate(models, split):
        p = oof(models); rows = np.arange(len(p))
        mask = rows % 2 == (0 if split == "select" else 1)
        return float(log_loss(D["y"][mask], np.clip(p[mask], 1e-7, 1), labels=list(range(N_CLASSES))))

    def export(models):
        np.save(HERE / "oof_export.npy", oof(models))
        np.save(HERE / "test_export.npy", np.mean([_proba(m, D["X_test"]) for m in models], 0))
    '''
)


def train_folds(X, y, folds, n_classes, hidden, seed, epochs):
    models = []
    for k in range(int(folds.max()) + 1):
        torch.manual_seed(seed)  # shared init across folds: soups are meaningful
        m = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_classes))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        tr = folds != k
        Xt, yt = torch.tensor(X[tr], dtype=torch.float32), torch.tensor(y[tr])
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                b = perm[i : i + 64]
                opt.zero_grad()
                torch.nn.functional.cross_entropy(m(Xt[b]), yt[b]).backward()
                opt.step()
        models.append(m.eval())
    return models


def run(dataset: str, seed: int, proposers: list[str], cfg: ws.SurgeryConfig, epochs: int):
    data = load_digits() if dataset == "digits" else load_breast_cancer()
    X, y = data.data.astype(np.float32), data.target
    X, X_test, y, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sc = StandardScaler().fit(X)
    X, X_test = sc.transform(X), sc.transform(X_test)
    n_classes = int(y.max()) + 1
    folds = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        folds[va] = k
    hidden = 256
    models = train_folds(X, y, folds, n_classes, hidden, seed, epochs)

    rows = []
    for proposer_name in proposers:
        tmp = Path(tempfile.mkdtemp(prefix="wsbench_"))
        try:
            np.savez(tmp / "data.npz", X=X, y=y, folds=folds, X_test=X_test,
                     n_folds=5, n_classes=n_classes, hidden=hidden)
            for k, m in enumerate(models):
                torch.save(m.state_dict(), tmp / f"fold_{k}.pt")
            (tmp / "entry.py").write_text(ENTRY)
            ev = ws.WorkerEvaluator(tmp / "entry.py", tmp)
            try:
                ev.export([])
                base_test = log_loss(y_test, np.load(tmp / "test_export.npy"), labels=list(range(n_classes)))
                if proposer_name == "none":
                    res = None
                else:
                    proposer = ws.RandomProposer(seed) if proposer_name == "random" else ws.LLMProposer(fallback_seed=seed)
                    res = ws.run_surgery(ev, proposer, cfg, higher_is_better=False, metric="log_loss")
                after_test = base_test
                if res is not None and res.applied:
                    after_test = log_loss(y_test, np.load(tmp / "test_export.npy"), labels=list(range(n_classes)))
            finally:
                ev.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        row = {
            "dataset": dataset, "seed": seed, "proposer": proposer_name,
            "test_logloss_before": round(base_test, 5), "test_logloss_after": round(after_test, 5),
            "applied": bool(res and res.applied), "evaluations": res.evaluations if res else 0,
            "accepted_ops": res.accepted_ops if res else [], "reason": res.reason if res else "",
        }
        print(json.dumps(row))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["digits", "breast_cancer"])
    ap.add_argument("--proposers", nargs="+", default=["none", "random"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="weight_surgery_benchmark.jsonl")
    args = ap.parse_args()
    cfg = ws.SurgeryConfig()
    with open(args.out, "w") as fh:
        for ds in args.datasets:
            for seed in args.seeds:
                for row in run(ds, seed, args.proposers, cfg, args.epochs):
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
