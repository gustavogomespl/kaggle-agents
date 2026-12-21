"""
Agentic weight editing on APTOS 2019 ("weight-space programming" setup).

The LLM edits a trained network through a Python session instead of picking
from a fixed menu (arXiv 2611.26841, 2611.21885), with the controls asked for
by 2612.07194 (matched information access for every method).

Data layout per seed
  test   25% of the images, held out BEFORE cross-validation and grouped by a
         coarse image hash so duplicate photos stay on one side. No fold model
         trains on these rows. This is the only judge.
  train  the other 75%, 5-fold CV. Its out-of-fold (OOF) rows, images and
         labels, are what every method may use to choose edits.

What the LLM gets, in an isolated worker process
  all 5 fold models (every tensor readable and writable), the OOF images and
  labels, forward passes, activation hooks, a confusion matrix and a score
  call. Every row passed through a model counts against a budget. It never
  gets test images, test labels or file paths. No gradients.

Methods, all judged on the test set (5-fold ensemble average)
  none        trained weights
  thresholds  same weights, 4 QWK thresholds refit on OOF (calibration only)
  random      random menu edits (low_rank, scale_singular, scale, prune),
              same OOF budget as the agent, best on OOF kept
  finetune    small grid of gradient fine-tunes, each fold model on its OOF
              rows with BN frozen, best on OOF kept
  agent       the LLM editor (model id from --model)
Each row has the test QWK with fixed thresholds and with thresholds refit on
OOF, the deltas against `none`, and paired bootstrap 95% CIs.

  python scripts/weight_edit_agent.py --data-dir .../prepared/public --cache /content/ws_aptos/train_256.npy \
      --out /content/ws_agentic --seed 42 --methods none thresholds random finetune agent \
      --model google/gemini-4-neon
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np


THRESH = (0.5, 1.5, 2.5, 3.5)

# ---------------------------------------------------------------- worker --

WORKER = textwrap.dedent(
    r'''
    import contextlib, io, json, sys, traceback, copy
    import numpy as np, torch, timm
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    def _boot():
        cfg = json.loads(sys.stdin.readline())
        d = np.load(cfg["input"], allow_pickle=False)
        X, y, f = d["X"], d["y"], d["fold"]
        ms = []
        for p in cfg["ckpts"]:
            m = timm.create_model(cfg["arch"], pretrained=False, num_classes=1)
            m.load_state_dict(torch.load(p, map_location="cpu")); ms.append(m)
        return cfg, X, y, f, ms

    _cfg, X_sel, y_sel, fold_sel, models = _boot()
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    models = [m.to(DEV).eval() for m in models]
    _orig = [copy.deepcopy(m.state_dict()) for m in models]
    _MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    _STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    _N = len(y_sel)
    _state = {"rows": 0}
    _ROW_BUDGET = int(_cfg["budget"]) * _N

    def _charge(n):
        if _state["rows"] + n > _ROW_BUDGET:
            raise RuntimeError("evaluation budget used up")
        _state["rows"] += n

    def _batch(rows):
        xb = torch.from_numpy(np.ascontiguousarray(X_sel[rows])).to(DEV)
        return (xb.permute(0, 3, 1, 2).float() / 255.0 - _MEAN) / _STD

    @torch.no_grad()
    def forward(k, rows, bs=64):
        """Raw outputs of fold model k on rows. Every row counts against the budget."""
        rows = np.asarray(rows, dtype=int)
        _charge(len(rows))
        out = []
        for s in range(0, len(rows), bs):
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                out.append(models[k](_batch(rows[s:s + bs])).float().squeeze(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def predict():
        """Out-of-fold raw outputs for every row (each row scored by its own fold model)."""
        p = np.zeros(_N, dtype=np.float32)
        for k in range(len(models)):
            r = np.where(fold_sel == k)[0]
            p[r] = forward(k, r)
        return p

    def to_class(p):
        return np.digitize(p, (0.5, 1.5, 2.5, 3.5))

    def qwk(y, cls):
        return float(cohen_kappa_score(y, cls, weights="quadratic"))

    def confusion(p):
        return confusion_matrix(y_sel, to_class(p), labels=[0, 1, 2, 3, 4])

    def budget_used():
        return f"{_state['rows'] / _N:.2f} of {_ROW_BUDGET // _N} full passes"

    _best = {"score": None, "sd": None}

    def score():
        """QWK on your rows with the fixed thresholds (one full pass)."""
        s = qwk(y_sel, to_class(predict()))
        print(f"QWK = {s:.5f}   (budget used: {budget_used()})")
        if _best["score"] is None or s > _best["score"]:
            # kept for a session that ends without FINAL: the best weights it scored are judged
            _best["score"] = s
            _best["sd"] = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in models]
        return s

    @torch.no_grad()
    def activations(k, layer_name, rows):
        """Output of module `layer_name` of fold model k on rows (counts against the budget)."""
        rows = np.asarray(rows, dtype=int)
        _charge(len(rows))
        mod = dict(models[k].named_modules())[layer_name]; got = []
        h = mod.register_forward_hook(lambda m, i, o: got.append(o.detach().float().cpu()))
        try:
            for s in range(0, len(rows), 64):
                with torch.autocast(DEV, enabled=DEV == "cuda"):
                    models[k](_batch(rows[s:s + 64]))
        finally:
            h.remove()
        return torch.cat(got) if got else torch.zeros(0)

    def reset():
        """Restore the original trained weights of every fold model."""
        for m, sd in zip(models, _orig):
            m.load_state_dict(sd)

    def param_table(max_rows=400):
        """Every parameter of models[0] with shape and statistics."""
        rows = []
        for name, p in models[0].named_parameters():
            w = p.detach().float()
            sd = w.std() if w.numel() > 1 else w.new_tensor(0.0)
            rows.append(f"{name} {tuple(w.shape)} mean={w.mean():.4g} std={sd:.4g} absmax={w.abs().max():.4g}")
        print("\n".join(rows[:max_rows]))

    _PUBLIC = ["models", "X_sel", "y_sel", "fold_sel", "forward", "predict", "to_class", "qwk",
               "confusion", "score", "budget_used", "activations", "reset", "param_table", "np", "torch"]
    NS = {k: globals()[k] for k in _PUBLIC}
    torch.set_grad_enabled(False)
    out = sys.stdout
    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("cmd") == "export":
            bad = any(not torch.isfinite(p).all() for m in models for p in m.state_dict().values()
                      if torch.is_floating_point(p))
            used_best = False
            if msg.get("reset") or bad:
                reset()
                if msg.get("reset") and _best["sd"] is not None and _best["score"] > msg.get("base", 1e9):
                    for m, sd in zip(models, _best["sd"]):
                        m.load_state_dict(sd)
                    used_best = True
            for m, p in zip(models, _cfg["outs"]):
                torch.save(m.state_dict(), p)
            out.write(json.dumps({"ok": True, "nonfinite_reset": bool(bad), "used_best_scored": used_best,
                                  "best_scored": _best["score"]}) + "\n"); out.flush(); continue
        if msg.get("cmd") == "quit":
            break
        buf = io.StringIO(); err = None
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(msg["code"], "<agent>", "exec"), NS)
        except Exception:
            err = traceback.format_exc(limit=3)
        out.write(json.dumps({"ok": err is None, "stdout": buf.getvalue()[-6000:], "error": err,
                              "budget": budget_used()}) + "\n")
        out.flush()
    '''
)

# The worker only holds OOF data, so this list is defence in depth against
# touching the budget counter or the harness. The logs are audited too.
FORBIDDEN = re.compile(
    r"(\bopen\s*\(|np\.load|memmap|fromfile|torch\.load|torch\.save|\bos\b|\bsys\b|subprocess|shutil|"
    r"pathlib|__import__|importlib|^\s*(?:import|from)\s|__globals__|__closure__|__code__|__builtins__|"
    r"globals\s*\(|vars\s*\(|\b_state\b|\b_orig\b|\b_cfg\b|_ROW_BUDGET|\b_charge\b|\b_best\b|\.backward\s*\(|torch\.optim|autograd|"
    r"requires_grad_?\s*\(\s*True|requires_grad\s*=\s*True|set_grad_enabled|enable_grad|inference_mode|"
    r"socket|requests|urllib|(?<!\.)\beval\s*\(|\bexec\s*\(|\bcompile\s*\(|getattr\s*\(|setattr\s*\()",
    re.MULTILINE,
)

SYSTEM = """You are an expert ML engineer editing a TRAINED image model directly in weight space.
Goal: raise the quadratic weighted kappa (QWK) of a diabetic-retinopathy grader on NEW eyes.

Task: APTOS 2019. Each image is a retina photo graded 0 (no DR) .. 4 (proliferative DR).
Model: {arch} (timm), one regression output; the grade is the output cut at the fixed
thresholds (0.5, 1.5, 2.5, 3.5). There are {n_folds} cross-validation fold models; each of your
{n_sel} labeled images is scored out-of-fold by the model that did not train on it.
Your final weights are judged on a separate held-out test set that no model trained on and that
you never see (there the {n_folds} fold models are averaged). Edits that only fit these rows will
not carry over.

Persistent Python session (np and torch already available). Names:
  models            list of {n_folds} torch modules (eval mode, GPU). Read and overwrite any tensor
                    in place, e.g.  models[k].conv_head.weight.mul_(0.9)  (grad is disabled)
  X_sel, y_sel      uint8 images (n, 256, 256, 3) and integer grades of your labeled rows
  fold_sel          which fold model scores each row
  forward(k, rows)  raw outputs of fold model k on rows
  predict()         out-of-fold raw outputs for all rows (one full pass)
  score()           predict() + QWK with the fixed thresholds
  to_class(p), qwk(y, cls), confusion(p)
  activations(k, layer_name, rows)   module output via a forward hook
  param_table()     every parameter with shape and statistics
  reset()           restore the original weights;  budget_used()
Budget: at most {budget} full passes over your rows in total (forward, predict, score and
activations all count rows). Rules: no gradients, backward passes or optimizers; no imports,
files, OS or network. Each turn: brief reasoning, then ONE ```python``` block; you get its output.
When the session holds the weights you want judged, reply FINAL (no code). If nothing helped,
call reset() first. At most {turns} turns; without FINAL, the best weights you checked with score() are
judged (or the original ones if none beat them).

Starting point on your rows: QWK = {base:.5f}
Confusion matrix (rows = true grade, cols = predicted grade):
{cm}
Grade counts: {counts}
"""


class Worker:
    def __init__(self, workdir: Path, cfg: dict, timeout_s: int = 900):
        workdir.mkdir(parents=True, exist_ok=True)
        script = workdir / "_agent_worker.py"
        script.write_text(WORKER)
        env = {k: v for k, v in os.environ.items()
               if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
        env.pop("PYTHONPATH", None)
        self.timeout_s = timeout_s
        self.proc = subprocess.Popen([sys.executable, "-I", str(script)], cwd=str(workdir), env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(workdir / "worker_stderr.txt", "w"), text=True)
        self.proc.stdin.write(json.dumps(cfg) + "\n")
        self.proc.stdin.flush()

    def run(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], self.timeout_s)
        if not ready:
            self.proc.kill()
            raise RuntimeError("edit worker timed out")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("edit worker exited")
        return json.loads(line)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self):
        try:
            if self.alive():
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
        except Exception:
            pass
        if self.alive():
            self.proc.kill()


def extract_code(text: str) -> str | None:
    m = re.search(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else None


class _FakeLLM:
    """Offline smoke test of the loop."""

    _script = [
        "Look first.\n```python\nparam_table(5)\np = predict()\nprint(confusion(p))\nscore()\n```",
        "Try a file read (must be refused).\n```python\nopen('x')\n```",
        "Try the counter (must be refused).\n```python\nscore.__globals__['_state']\n```",
        "Shrink the head.\n```python\nfor m in models:\n    list(m.parameters())[-2].mul_(0.9)\nscore()\n```",
        "FINAL",
    ]

    def __init__(self):
        self.i = 0

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        text = self._script[min(self.i, len(self._script) - 1)]
        self.i += 1
        return AIMessage(content=text)


def _invoke(llm, messages, timeout_s: int):
    """LLM call with a wall-clock limit (a hung request must not stall the run)."""
    import concurrent.futures as cf

    pool = cf.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(llm.invoke, messages)
    try:
        return fut.result(timeout=timeout_s)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _as_transcript(messages):
    """One system + one user message holding the whole session.

    Gemini 4 Neon over OpenRouter often returns empty text in long multi-turn chats; the same
    history sent as a single message gets normal replies.
    """
    from langchain_core.messages import AIMessage, HumanMessage

    parts = []
    for m in messages[1:]:
        who = "YOU (an earlier turn of yours)" if isinstance(m, AIMessage) else "SESSION"
        parts.append(f"### {who}\n{m.content}")
    return [messages[0], HumanMessage(content="The session so far, oldest first:\n\n" + "\n\n".join(parts)
                                      + "\n\nWrite your next turn now: brief reasoning and ONE ```python``` "
                                        "block, or FINAL.")]


def _compact(text: str, code: str | None) -> str:
    """What an earlier turn looks like in the history: the start of the reasoning and the code."""
    head = text if code is None else text.split("```")[0]
    out = head.strip()[:1500]
    return out + (f"\n```python\n{code}```" if code else "")


def run_agent(model_name: str, worker: Worker, info: dict, turns: int, log: list,
              log_path: Path | None = None, llm_timeout_s: int = 600, prompt_mode: str = "transcript") -> dict:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    def flush_log():
        if log_path is not None:
            log_path.write_text(json.dumps(log, indent=1, default=str))

    if model_name == "fake":
        llm = _FakeLLM()
    else:
        os.environ["DEVELOPER_MODEL"] = model_name
        from kaggle_agents.core.config import get_llm_for_role

        llm = get_llm_for_role("developer", temperature=0.4, max_tokens=16000)
    messages = [SystemMessage(content=SYSTEM.format(**info)), HumanMessage(content="Begin.")]
    final, t, llm_errors = False, 0, 0
    while t < turns and llm_errors < 20:
        t0 = time.time()
        try:
            reply = _invoke(llm, _as_transcript(messages) if prompt_mode == "transcript" else messages,
                            llm_timeout_s)
        except Exception as exc:  # noqa: BLE001 - an API hiccup or timeout does not cost a turn
            llm_errors += 1
            log.append({"llm_error": f"{type(exc).__name__}: {str(exc)[:300]}"})
            print(f"  agent: LLM error {llm_errors} ({type(exc).__name__})", flush=True)
            flush_log()
            time.sleep(15)
            continue
        content = reply.content
        text = content if isinstance(content, str) else "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        if not text.strip():  # empty reply (e.g. reasoning used the whole output): retry, no turn spent
            llm_errors += 1
            log.append({"llm_error": "empty reply"})
            print(f"  agent: empty reply {llm_errors}", flush=True)
            flush_log()
            if not (messages[-1].content or "").startswith("Your last reply was empty"):
                # Some reasoning models end a turn after thinking with no text; a nudge helps more than a resend.
                messages.append(HumanMessage(content="Your last reply was empty. Write your brief reasoning "
                                                     "and ONE ```python``` block now, or FINAL."))
            continue
        if (messages[-1].content or "").startswith("Your last reply was empty"):
            messages.pop()
        code = extract_code(text)
        messages.append(AIMessage(content=_compact(text, code) if prompt_mode == "transcript" else text))
        entry = {"turn": t, "seconds": round(time.time() - t0, 1), "reply": text[-3000:]}
        t += 1
        if code is None:
            log.append(entry)
            flush_log()
            print(f"  agent turn {t}: {entry['seconds']}s, no code "
                  f"({'FINAL' if 'FINAL' in text else repr(text[-80:])})", flush=True)
            if "FINAL" in text:
                final = True
                break
            messages.append(HumanMessage(content="Reply with one ```python``` block, or FINAL."))
            continue
        bad = FORBIDDEN.search(code)
        try:
            result = ({"ok": False, "stdout": "", "error": f"refused: '{bad.group(0).strip()}' is not allowed here"}
                      if bad else worker.run({"code": code}))
        except (RuntimeError, OSError) as exc:
            log.append({**entry, "code": code[-4000:], "worker_error": str(exc),
                        "worker_returncode": worker.proc.poll()})
            print(f"  agent: worker stopped ({exc}, return code {worker.proc.poll()})", flush=True)
            flush_log()
            break
        entry.update({"code": code[-4000:], "result": result})
        log.append(entry)
        flush_log()
        print(f"  agent turn {t}: {entry['seconds']}s, ok={result.get('ok')}, budget {result.get('budget')}, "
              f"{(result.get('stdout') or '').strip().splitlines()[-1:] or (result.get('error') or '')[-80:]}",
              flush=True)
        feedback = (result.get("stdout") or "")[-4000:]
        if result.get("error"):
            feedback += "\nERROR:\n" + result["error"][-2000:]
        left = turns - t
        note = ""
        if left == 3:
            note = ("\n\nOnly 3 turns left. Leave in the session the weights you want judged, then reply FINAL. "
                    "If you end without FINAL, the best weights you checked with score() are judged instead.")
        elif left == 1:
            note = "\n\nThis is your last turn: reply FINAL now if the session holds the weights you want judged."
        messages.append(HumanMessage(
            content=f"Output (turn {t}/{turns}, budget {result.get('budget', '?')}):\n{feedback or '(no output)'}{note}"))
    # Without FINAL the session may hold a half-done experiment, so the original weights are judged.
    try:
        exported = worker.run({"cmd": "export", "reset": not final, "base": info["base"]}) if worker.alive() else {}
    except (RuntimeError, OSError) as exc:
        exported = {}
        log.append({"export_error": str(exc), "worker_returncode": worker.proc.poll()})
        flush_log()
    return {"final_declared": final, "turns_used": t, "llm_errors": llm_errors, "prompt_mode": prompt_mode,
            "exported": bool(exported.get("ok")), "nonfinite_reset": exported.get("nonfinite_reset"),
            "used_best_scored": exported.get("used_best_scored"), "best_scored": exported.get("best_scored")}


# ------------------------------------------------------------- harness --

def image_groups(X) -> np.ndarray:
    """Group ids from a coarse image hash, so duplicate photos never straddle a split."""
    ids, seen = np.zeros(len(X), dtype=int), {}
    for i in range(len(X)):
        small = (np.asarray(X[i][::16, ::16], dtype=np.float32).mean(axis=2) // 16).astype(np.uint8)
        ids[i] = seen.setdefault(hashlib.md5(small.tobytes()).hexdigest(), len(seen))
    return ids


def make_split(y, groups, seed, n_folds=5, test_frac=0.25):
    from sklearn.model_selection import StratifiedGroupKFold

    folds = np.full(len(y), -1, dtype=int)
    outer = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    train_idx, _ = next(outer.split(np.zeros(len(y)), y, groups))
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(inner.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx])):
        folds[train_idx[va]] = k
    return folds  # -1 = held-out test


def load_models(arch, paths, dev):
    import timm
    import torch

    out = []
    for p in paths:
        m = timm.create_model(arch, pretrained=False, num_classes=1)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        out.append(m.to(dev).eval())
    return out


def _run(m, X, idx, dev, bs=64):
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + bs]])).to(dev)
            xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            with torch.autocast(dev, enabled=dev == "cuda"):
                out.append(m(xb).float().squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def predict_oof(models, X, folds, dev):
    oof = np.full(len(folds), np.nan, dtype=np.float32)
    for k, m in enumerate(models):
        idx = np.where(folds == k)[0]
        oof[idx] = _run(m, X, idx, dev)
    return oof


def predict_test(models, X, folds, dev):
    idx = np.where(folds < 0)[0]
    return sum(_run(m, X, idx, dev) for m in models) / len(models)


def qwk(y, cls):
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(y, cls, weights="quadratic"))


def fit_thresholds(p, y, iters=3):
    """Coordinate search of the 4 thresholds that maximize QWK on (p, y)."""
    t = list(THRESH)
    for _ in range(iters):
        for i in range(4):
            lo = t[i - 1] + 0.01 if i > 0 else -1.0
            hi = t[i + 1] - 0.01 if i < 3 else 5.0
            grid = np.linspace(lo, hi, 61)
            t[i] = float(max(grid, key=lambda v: qwk(y, np.digitize(p, t[:i] + [v] + t[i + 1:]))))
    return t


def boot_ci(y, cls_a, cls_b, n=1000, seed=0):
    """Paired bootstrap 95% CI of QWK(b) - QWK(a) on the same rows."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        r = rng.integers(0, len(y), len(y))
        d.append(qwk(y[r], cls_b[r]) - qwk(y[r], cls_a[r]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def evaluate(name, oof, test, base, y, folds, extra=None, refit_only=False):
    """Judge on held-out test. `refit_only` reports the threshold-refit as the method's own result."""
    tr, te = folds >= 0, folds < 0
    yt = y[te]
    base_oof, base_test = base
    extra = dict(extra or {})
    if not (np.isfinite(oof[tr]).all() and np.isfinite(test).all()):
        oof, test, extra["nonfinite"] = base_oof, base_test, "judged as no edit"
    t_fit = fit_thresholds(oof[tr], y[tr])
    t_base = fit_thresholds(base_oof[tr], y[tr])
    fixed = np.digitize(test, t_fit if refit_only else THRESH)
    refit = np.digitize(test, t_fit)
    b_fixed, b_refit = np.digitize(base_test, THRESH), np.digitize(base_test, t_base)
    row = {"method": name,
           "oof_fixed": round(qwk(y[tr], np.digitize(oof[tr], THRESH)), 5),
           "test_fixed": round(qwk(yt, fixed), 5),
           "test_refit": round(qwk(yt, refit), 5),
           "delta_fixed": round(qwk(yt, fixed) - qwk(yt, b_fixed), 5),
           "ci95_fixed": boot_ci(yt, b_fixed, fixed),
           "delta_refit": round(qwk(yt, refit) - qwk(yt, b_refit), 5),
           "ci95_refit": boot_ci(yt, b_refit, refit),
           "n_test": int(te.sum()), "thresholds_refit": [round(v, 3) for v in t_fit], **extra}
    print(json.dumps(row, default=str), flush=True)
    return row


def random_search(models, X, y, folds, dev, budget, seed):
    """Random menu edits, greedy: each candidate costs one full OOF pass; best on OOF kept."""
    from kaggle_agents.optimization import weight_surgery as ws

    layers = ws.editable_layers(models[0])
    tr = folds >= 0
    pristine = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in models]
    best_ops = []
    best = qwk(y[tr], np.digitize(predict_oof(models, X, folds, dev)[tr], THRESH))
    proposer = ws.RandomProposer(seed)
    summary = {"layers": [{"layer": layer} for layer in layers]}
    for _ in range(budget - 1):
        proposed = proposer.propose(summary, [], 1)
        op = ws.validate_op(proposed[0], layers) if proposed else None
        if op is None:
            continue
        for m, sd in zip(models, pristine):
            m.load_state_dict(sd)
        for o in best_ops + [op]:
            ws.apply_op(models, o)
        s = qwk(y[tr], np.digitize(predict_oof(models, X, folds, dev)[tr], THRESH))
        if np.isfinite(s) and s > best + 1e-5:
            best_ops, best = best_ops + [op], s
    for m, sd in zip(models, pristine):
        m.load_state_dict(sd)
    for o in best_ops:
        ws.apply_op(models, o)
    return models, {"kept_ops": best_ops}


def finetune(arch, ckpts, X, y, folds, dev, grid=((20, 1e-5), (40, 2e-5), (80, 3e-5)), bs=16, seed=0):
    """Gradient baseline with the same data: each fold model on its own OOF rows, BN frozen.
    Small grid, config with the best OOF QWK kept (same selection rule as the other methods)."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    tr = folds >= 0
    best = None
    for steps, lr in grid:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        ms = load_models(arch, ckpts, dev)
        for k, m in enumerate(ms):
            rows = np.where(folds == k)[0]
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            m.eval()  # BN statistics and dropout frozen
            with torch.enable_grad():
                for _ in range(steps):
                    r = np.sort(rng.choice(rows, size=min(bs, len(rows)), replace=False))
                    xb = torch.from_numpy(np.ascontiguousarray(X[r])).to(dev)
                    xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                    if rng.random() < 0.5:
                        xb = xb.flip(3)
                    yb = torch.tensor(y[r], dtype=torch.float32, device=dev)
                    loss = torch.nn.functional.smooth_l1_loss(m(xb).float().squeeze(1), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
        oof = predict_oof(ms, X, folds, dev)
        s = qwk(y[tr], np.digitize(oof[tr], THRESH))
        if best is None or s > best[0]:
            best = (s, oof, predict_test(ms, X, folds, dev), {"steps": steps, "lr": lr})
        del ms
    return best[1], best[2], best[3]


def _features(m, X, idx, dev, bs=64):
    """Pre-logit features (input of the final Linear layer)."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + bs]])).to(dev)
            xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            with torch.autocast(dev, enabled=dev == "cuda"):
                f = m.forward_head(m.forward_features(xb), pre_logits=True)
            out.append(f.float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def _ridge_fit(F, y, lam, w0, b0):
    """min ||F w + b - y||^2 + lam ||w - w0||^2 (intercept free). Returns (w, b)."""
    fm, ym = F.mean(0), y.mean()
    Fc = F - fm
    A = Fc.T @ Fc + lam * np.eye(F.shape[1])
    w = w0 + np.linalg.solve(A, Fc.T @ (y - ym - Fc @ w0))
    return w, float(ym - fm @ w)


def ridge_head(arch, ckpts, X, y, folds, dev, prior, n_inner=5, seed=0):
    """Closed-form baseline, no LLM: refit each fold model's final Linear layer by ridge on that
    model's own OOF rows (rows it never trained on). prior=True shrinks toward the trained head,
    prior=False toward zero. The penalty is picked by inner CV (MSE); OOF predictions are the inner
    cross-fitted ones, so OOF is not in-sample; test uses the head fit on all of the fold's rows."""
    from sklearn.model_selection import KFold, StratifiedKFold

    models = load_models(arch, ckpts, dev)
    te = np.where(folds < 0)[0]
    oof = np.full(len(folds), np.nan)
    test = np.zeros(len(te))
    chosen = []
    for k, m in enumerate(models):
        rows = np.where(folds == k)[0]
        F, Ft, yk = _features(m, X, rows, dev), _features(m, X, te, dev), y[rows].astype(np.float64)
        w0 = m.get_classifier().weight.detach().double().cpu().numpy().ravel() if prior else np.zeros(F.shape[1])
        b0 = float(m.get_classifier().bias.detach().double().cpu()) if prior else 0.0
        scale = np.trace(np.cov(F.T)) if F.shape[0] > 1 else 1.0
        grid = scale * np.logspace(-4, 2, 13)
        strat = int(np.unique(yk, return_counts=True)[1].min())
        cv = (StratifiedKFold if strat >= n_inner else KFold)(n_inner, shuffle=True, random_state=seed)
        splits = list(cv.split(F, yk))
        errs = []
        for lam in grid:
            e = 0.0
            for a, b in splits:
                w, c = _ridge_fit(F[a], yk[a], lam, w0, b0)
                e += float(((F[b] @ w + c - yk[b]) ** 2).sum())
            errs.append(e)
        lam = float(grid[int(np.argmin(errs))])
        for a, b in splits:
            w, c = _ridge_fit(F[a], yk[a], lam, w0, b0)
            oof[rows[b]] = F[b] @ w + c
        w, c = _ridge_fit(F, yk, lam, w0, b0)
        test += (Ft @ w + c) / len(models)
        chosen.append(round(lam / scale, 5))
    del models
    return oof.astype(np.float32), test.astype(np.float32), {"lam_over_trace": chosen, "prior": prior}


def _multi_features(m, X, idx, dev, blocks=(3, 4, 5, 6), bs=64):
    """Global-average-pooled outputs of intermediate blocks plus the pre-logit features."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    grabbed = {}
    hooks = [m.blocks[b].register_forward_hook(
        lambda _m, _i, o, b=b: grabbed.__setitem__(b, o.float().mean((2, 3)))) for b in blocks]
    out = []
    try:
        with torch.no_grad():
            for s in range(0, len(idx), bs):
                xb = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + bs]])).to(dev)
                xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                with torch.autocast(dev, enabled=dev == "cuda"):
                    f = m.forward_head(m.forward_features(xb), pre_logits=True)
                out.append(torch.cat([grabbed[b] for b in blocks] + [f.float()], 1).cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(out).astype(np.float64)


def multi_readout(arch, ckpts, X, y, folds, dev, kernel, n_inner=5, seed=0):
    """Classic no-LLM readout on the same kind of inputs Helium built: pooled features of blocks
    3-6 plus the pre-logit features, standardized, from each fold model on its own OOF rows.
    kernel=False: linear ridge; kernel=True: RBF kernel ridge (median-heuristic width x grid).
    Penalty (and width) by inner CV on MSE; OOF from inner cross-fit, test from the full fit."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, StratifiedKFold

    models = load_models(arch, ckpts, dev)
    te = np.where(folds < 0)[0]
    oof = np.full(len(folds), np.nan)
    test = np.zeros(len(te))
    chosen = []
    for k, m in enumerate(models):
        rows = np.where(folds == k)[0]
        F, Ft, yk = _multi_features(m, X, rows, dev), _multi_features(m, X, te, dev), y[rows].astype(np.float64)
        mu, sd = F.mean(0), F.std(0) + 1e-6
        F, Ft = (F - mu) / sd, (Ft - mu) / sd
        if kernel:
            d2 = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
            g0 = 1.0 / np.median(d2[d2 > 0])
            grid = [(a, g0 * gm) for a in np.logspace(-4, 2, 7) for gm in (0.25, 1.0, 4.0)]
            make = lambda p: KernelRidge(alpha=p[0], kernel="rbf", gamma=p[1])
        else:
            grid = [(a,) for a in np.logspace(-2, 5, 15)]
            make = lambda p: Ridge(alpha=p[0])
        strat = int(np.unique(yk, return_counts=True)[1].min())
        cv = (StratifiedKFold if strat >= n_inner else KFold)(n_inner, shuffle=True, random_state=seed)
        splits = list(cv.split(F, yk))
        errs = []
        for prm in grid:
            e = 0.0
            for a, b in splits:
                r = make(prm).fit(F[a], yk[a])
                e += float(((r.predict(F[b]) - yk[b]) ** 2).sum())
            errs.append(e)
        prm = grid[int(np.argmin(errs))]
        for a, b in splits:
            oof[rows[b]] = make(prm).fit(F[a], yk[a]).predict(F[b])
        test += make(prm).fit(F, yk).predict(Ft) / len(models)
        chosen.append([round(float(v), 6) for v in prm])
    del models
    return oof.astype(np.float32), test.astype(np.float32), {"params": chosen, "n_features": int(F.shape[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True, help="train_256.npy from weight_surgery_aptos.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", default="tf_efficientnet_b0.ns_jft_in1k")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--methods", nargs="+", default=["none", "thresholds", "random", "finetune", "agent"])
    ap.add_argument("--model", default="google/gemini-4-neon", help="OpenRouter model id for the agent")
    ap.add_argument("--turns", type=int, default=25)
    ap.add_argument("--budget", type=int, default=30, help="full OOF passes for agent and random")
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    ap.add_argument("--prompt-mode", choices=["transcript", "chat"], default="transcript",
                    help="transcript: whole session in one message each turn (avoids Neon empty replies)")
    args = ap.parse_args()

    import pandas as pd
    import torch
    from sklearn.metrics import confusion_matrix

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from weight_surgery_aptos import train_folds

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.load(args.cache, mmap_mode="r")
    y = pd.read_csv(args.data_dir / "train.csv")["diagnosis"].to_numpy()
    seed_dir = args.out / f"seed{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    split_path = seed_dir / "split.npz"
    if split_path.exists():
        folds = np.load(split_path)["folds"]
    else:
        folds = make_split(y, image_groups(X), args.seed)
        np.savez(split_path, folds=folds)
    tr = folds >= 0
    n_folds = int(folds.max()) + 1
    print(f"seed {args.seed}: {int(tr.sum())} train rows in {n_folds} folds, {int((~tr).sum())} test rows", flush=True)
    ckpts = [seed_dir / f"fold_{k}.pt" for k in range(n_folds)]
    if not all(c.exists() for c in ckpts):
        train_folds(args.cache, y, folds, seed_dir, args.arch, args.epochs, args.seed, 32,
                    pretrained=not args.no_pretrained)
    base_models = load_models(args.arch, ckpts, dev)
    base = (predict_oof(base_models, X, folds, dev), predict_test(base_models, X, folds, dev))
    del base_models
    results_path = seed_dir / "results.jsonl"

    class _Rows(list):
        def append(self, r):  # write each result as soon as it exists
            super().append(r)
            with results_path.open("a") as fh:
                fh.write(json.dumps({"seed": args.seed, **r}, default=str) + "\n")

    rows = _Rows()

    if "none" in args.methods:
        rows.append(evaluate("none", *base, base, y, folds))
    if "thresholds" in args.methods:
        rows.append(evaluate("thresholds", *base, base, y, folds, refit_only=True))
    if "random" in args.methods:
        ms, extra = random_search(load_models(args.arch, ckpts, dev), X, y, folds, dev, args.budget, args.seed)
        rows.append(evaluate("random", predict_oof(ms, X, folds, dev), predict_test(ms, X, folds, dev),
                             base, y, folds, extra))
        del ms
    if "finetune" in args.methods:
        oof, test, extra = finetune(args.arch, ckpts, X, y, folds, dev, seed=args.seed)
        rows.append(evaluate("finetune", oof, test, base, y, folds, extra))
    for name, prior in (("ridge_head", False), ("ridge_head_prior", True)):
        if name in args.methods:
            oof, test, extra = ridge_head(args.arch, ckpts, X, y, folds, dev, prior, seed=args.seed)
            rows.append(evaluate(name, oof, test, base, y, folds, extra))
    for name, kern in (("multi_ridge", False), ("multi_kridge", True)):
        if name in args.methods:
            oof, test, extra = multi_readout(args.arch, ckpts, X, y, folds, dev, kern, seed=args.seed)
            rows.append(evaluate(name, oof, test, base, y, folds, extra))
    if "agent" in args.methods:
        tag = args.model.replace("/", "_")
        work = Path("/tmp") / f"wedit_{args.seed}_{tag}_{int(time.time())}"  # holds no test rows, no paths
        work.mkdir(parents=True)
        sel = np.where(tr)[0]
        np.savez(work / "input.npz", X=np.asarray(X[sel]), y=y[sel], fold=folds[sel])
        outs = [str(seed_dir / f"agent_{tag}_fold_{k}.pt") for k in range(n_folds)]
        cfg = {"input": str(work / "input.npz"), "ckpts": [str(c) for c in ckpts], "outs": outs,
               "arch": args.arch, "budget": args.budget}
        p0 = np.digitize(base[0][tr], THRESH)
        info = {"arch": args.arch, "n_folds": n_folds, "n_sel": int(tr.sum()), "budget": args.budget,
                "turns": args.turns, "base": qwk(y[tr], p0),
                "cm": confusion_matrix(y[tr], p0, labels=[0, 1, 2, 3, 4]),
                "counts": dict(zip(*[v.tolist() for v in np.unique(y[tr], return_counts=True)]))}
        worker = Worker(work, cfg)
        log: list = []
        t0 = time.time()
        try:
            extra = run_agent(args.model, worker, info, args.turns, log,
                              log_path=seed_dir / f"agent_log_{tag}_{args.prompt_mode}.json",
                              prompt_mode=args.prompt_mode)
        finally:
            worker.close()
            (seed_dir / f"agent_log_{tag}_{args.prompt_mode}.json").write_text(json.dumps(log, indent=1, default=str))
            (work / "input.npz").unlink(missing_ok=True)
        extra["minutes"] = round((time.time() - t0) / 60, 1)
        if not extra.get("exported"):
            outs = [str(c) for c in ckpts]
        ms = load_models(args.arch, outs, dev)
        rows.append(evaluate(f"agent:{args.model}", predict_oof(ms, X, folds, dev),
                             predict_test(ms, X, folds, dev), base, y, folds, extra))



if __name__ == "__main__":
    main()
