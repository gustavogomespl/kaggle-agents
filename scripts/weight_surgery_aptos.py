"""
Controlled weight-surgery experiment on APTOS 2019 (diabetic retinopathy, QWK).

Why this exists: inside the full agent run, the weight-surgery contract
(fold_k.pt + entry.py) is written by the developer LLM, and on aptos2019 it once
wrote an evaluate() that returned a hard-coded number. This script removes that
variable: it trains ONE fixed 5-fold EfficientNet-B0 regressor, writes a correct
entry.py itself, and then compares proposers on the SAME checkpoints:

  none    -> no edits (baseline)
  random  -> random edits, same search budget
  llm     -> the agent's LLM (developer role) proposes the edits

Edits are chosen on the "select" half of the OOF rows and judged on the
held-out "confirm" half, so the confirm column is the honest number.

  python scripts/weight_surgery_aptos.py \
      --data-dir /root/.cache/mle-bench/data/aptos2019-blindness-detection/prepared/public \
      --out /content/ws_aptos --proposers llm random none
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


ENTRY = textwrap.dedent(
    '''
    import numpy as np, torch, timm
    from pathlib import Path
    from sklearn.metrics import cohen_kappa_score
    HERE = Path(__file__).parent
    META = np.load(HERE / "meta.npz")
    X = np.load(META["cache"].item(), mmap_mode="r")
    Y = META["y"]; FOLDS = META["folds"]; N_FOLDS = int(META["n_folds"]); ARCH = str(META["arch"])
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    def build():
        return timm.create_model(ARCH, pretrained=False, num_classes=1)

    def load_models():
        out = []
        for k in range(N_FOLDS):
            m = build(); m.load_state_dict(torch.load(HERE / f"fold_{k}.pt", map_location="cpu"))
            out.append(m.to(DEV).eval())
        return out

    @torch.no_grad()
    def _predict(m, idx, bs=64):
        preds = []
        for s in range(0, len(idx), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + bs]])).to(DEV)
            xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                preds.append(m(xb).float().squeeze(1).cpu().numpy())
        return np.concatenate(preds)

    def oof(models):
        out = np.zeros(len(Y), dtype=np.float32)
        for k, m in enumerate(models):
            idx = np.where(FOLDS == k)[0]
            out[idx] = _predict(m, idx)
        return out

    def to_class(p):
        return np.digitize(p, [0.5, 1.5, 2.5, 3.5])

    def evaluate(models, split):
        p = oof(models)
        if not np.all(np.isfinite(p)):
            return float("-inf")
        rows = np.arange(len(p))
        mask = rows % 2 == (0 if split == "select" else 1)
        return float(cohen_kappa_score(Y[mask], to_class(p[mask]), weights="quadratic"))

    def export(models):
        np.save(HERE / "oof_export.npy", oof(models))
    '''
)


def crop_gray(img, tol=7):
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    rows, cols = np.ix_(mask.any(1), mask.any(0))
    return img[rows, cols]


def load_one(path: Path, size: int):
    import cv2

    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_gray(img), (size, size), interpolation=cv2.INTER_AREA)


def build_cache(data_dir: Path, out: Path, size: int):
    import pandas as pd

    df = pd.read_csv(data_dir / "train.csv")
    cache = out / f"train_{size}.npy"
    if not cache.exists():
        paths = [data_dir / "train_images" / f"{i}.png" for i in df["id_code"]]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            imgs = list(pool.map(lambda p: load_one(p, size), paths))
        np.save(cache, np.stack(imgs).astype(np.uint8))
        print(f"cached {len(imgs)} images at {size}px in {time.time() - t0:.0f}s")
    return cache, df["diagnosis"].to_numpy()


def train_folds(cache: Path, y, folds, out: Path, arch: str, epochs: int, seed: int, bs: int,
                pretrained: bool = True):
    import timm
    import torch

    X = np.load(cache, mmap_mode="r")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for k in range(int(folds.max()) + 1):
        torch.manual_seed(seed + k)
        tr = np.where((folds != k) & (folds >= 0))[0]  # fold -1 = held-out test rows
        m = timm.create_model(arch, pretrained=pretrained, num_classes=1).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        steps = epochs * int(np.ceil(len(tr) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps)
        scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
        rng = np.random.default_rng(seed + k)
        t0 = time.time()
        m.train()
        for _ in range(epochs):
            order = rng.permutation(tr)
            for s in range(0, len(order), bs):
                idx = np.sort(order[s:s + bs])
                xb = torch.from_numpy(np.ascontiguousarray(X[idx])).to(dev)
                xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                if rng.random() < 0.5:
                    xb = xb.flip(3)
                if rng.random() < 0.5:
                    xb = xb.flip(2)
                yb = torch.tensor(y[idx], dtype=torch.float32, device=dev)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    loss = torch.nn.functional.smooth_l1_loss(m(xb).float().squeeze(1), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
        torch.save(m.state_dict(), out / f"fold_{k}.pt")
        print(f"fold {k}: trained in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("ws_aptos"))
    ap.add_argument("--arch", default="tf_efficientnet_b0.ns_jft_in1k")
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    ap.add_argument("--proposers", nargs="+", default=["llm", "random", "none"])
    args = ap.parse_args()

    from sklearn.model_selection import StratifiedKFold

    from kaggle_agents.optimization import weight_surgery as ws

    comp = "effnet_b0_regressor"
    surgery_dir = args.out / ws.SURGERY_DIRNAME / comp
    surgery_dir.mkdir(parents=True, exist_ok=True)
    cache, y = build_cache(args.data_dir, args.out, args.img)
    folds = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[va] = k
    np.savez(surgery_dir / "meta.npz", cache=str(cache.resolve()), y=y, folds=folds,
             n_folds=args.folds, arch=args.arch)
    if not all((surgery_dir / f"fold_{k}.pt").exists() for k in range(args.folds)):
        train_folds(cache, y, folds, surgery_dir, args.arch, args.epochs, args.seed, args.batch,
                    pretrained=not args.no_pretrained)
    (surgery_dir / "entry.py").write_text(ENTRY)

    os.environ["WEIGHT_SURGERY_PROPOSER"] = ",".join(args.proposers)
    report_path = args.out / ws.SURGERY_DIRNAME / "reports.jsonl"
    if report_path.exists():
        report_path.unlink()
    ws.run_for_component(comp, args.out, higher_is_better=True,
                         metric="quadratic_weighted_kappa")
    rows = [json.loads(line) for line in report_path.read_text().splitlines()]
    print("\nproposer | evaluations | select before -> after | confirm before -> after | kept edits")
    for r in rows:
        print(f"{r.get('proposer')} | {r.get('evaluations')} | {r.get('select_before')} -> "
              f"{r.get('select_after')} | {r.get('confirm_before')} -> {r.get('confirm_after')} | "
              f"{json.dumps(r.get('accepted_ops', []))[:300]} | {r.get('reason')} | "
              f"llm_fallback_rounds={r.get('llm_fallback_rounds')}")
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2, default=str))


if __name__ == "__main__":
    main()
