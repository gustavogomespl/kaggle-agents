"""
LLM-guided weight surgery on the trained solution network.

Experimental component (off by default; ``KAGGLE_AGENTS_WEIGHT_SURGERY=true``).
After the developer trains a PyTorch model component, the agent's own LLM
(the same Gemini that writes the solution) reads per-layer statistics of the
trained network and proposes direct edits in weight space. Each proposal is
applied to the fold models, scored on half of the out-of-fold rows
("select"), and kept only if it improves the score. The accepted sequence must
then also improve the other half ("confirm") or the network is left untouched.
Only then are the component's OOF/test predictions rewritten, so the
pipeline's usual trusted OOF recomputation and hill-climbing gate still decide
whether the component is accepted.

The LLM chooses *operators and their arguments*, never raw weight values:
LLM-as-optimizer results (OPRO arXiv:2309.03409; EvoLLM arXiv:2402.18381)
only beat random search in small search spaces. Operators come from
weight-space editing work:

* ``low_rank``       - LASER-style rank reduction of one layer (arXiv:2312.13558)
* ``scale_singular`` - rescale the top singular values (Transformer² SVF, arXiv:2501.06252)
* ``scale``          - multiply a layer's weights by a factor
* ``prune``          - magnitude pruning of one layer
* ``fold_soup``      - pull each fold model toward the fold average (model soups,
                       arXiv:2203.05482). Off by default: it leaks across folds
                       when scored on OOF rows.

Per-layer diagnostics include a heavy-tail exponent in the spirit of
WeightWatcher (arXiv:2002.06716).

Security: the generated solution code (contract ``entry.py``) runs in a
subprocess with the same scrubbed environment as all generated code. The LLM
and its credentials stay in the parent; the two talk over JSON lines.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


SURGERY_DIRNAME = "weight_surgery"

OPS: dict[str, dict[str, tuple[float, float]]] = {
    "low_rank": {"keep_frac": (0.05, 1.0)},
    "scale_singular": {"top_frac": (0.01, 1.0), "factor": (0.5, 1.5)},
    "scale": {"factor": (0.5, 1.5)},
    "prune": {"frac": (0.0, 0.9)},
}
# fold_soup is implemented but NOT offered by default: averaging fold models
# mixes in weights trained on each fold's validation rows, so OOF scores of a
# soup leak and look better than they are (the offline benchmark showed
# select+confirm gains that became test losses). Enable only with a validation
# split no fold trained on.
OPTIONAL_OPS: dict[str, dict[str, tuple[float, float]]] = {"fold_soup": {"alpha": (0.0, 1.0)}}
if os.getenv("WEIGHT_SURGERY_ALLOW_FOLD_SOUP", "false").strip().lower() == "true":
    OPS.update(OPTIONAL_OPS)
LAYER_FREE_OPS = {"fold_soup"}


def is_enabled() -> bool:
    return os.getenv("KAGGLE_AGENTS_WEIGHT_SURGERY", "false").strip().lower() == "true"


@dataclass
class SurgeryConfig:
    rounds: int = field(default_factory=lambda: int(os.getenv("WEIGHT_SURGERY_ROUNDS", "4")))
    proposals_per_round: int = field(
        default_factory=lambda: int(os.getenv("WEIGHT_SURGERY_PROPOSALS", "4"))
    )
    min_delta: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_SURGERY_MIN_DELTA", "1e-5"))
    )
    proposer: str = field(default_factory=lambda: os.getenv("WEIGHT_SURGERY_PROPOSER", "llm"))
    timeout_s: int = field(
        default_factory=lambda: int(os.getenv("WEIGHT_SURGERY_TIMEOUT_S", "900"))
    )
    seed: int = 0


# ==================== Edit operators (torch) ====================


def validate_op(op: Any, layers: list[str]) -> dict[str, Any] | None:
    """Return a clean op dict, or None if the op is unknown or malformed."""
    if not isinstance(op, dict):
        return None
    name = op.get("op")
    if name not in OPS:
        return None
    clean: dict[str, Any] = {"op": name}
    if name not in LAYER_FREE_OPS:
        layer = op.get("layer")
        if layer not in layers:
            return None
        clean["layer"] = layer
    for arg, (lo, hi) in OPS[name].items():
        try:
            value = float(op[arg])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        clean[arg] = min(hi, max(lo, value))
    return clean


def _as_matrix(weight):
    return weight.reshape(weight.shape[0], -1)


def apply_op(models: list, op: dict[str, Any]) -> None:
    """Apply one validated op in place to every fold model."""
    import torch

    with torch.no_grad():
        if op["op"] == "fold_soup":
            if len(models) < 2:
                return
            states = [m.state_dict() for m in models]
            for key, ref in states[0].items():
                if not torch.is_floating_point(ref):
                    continue
                mean = torch.stack([s[key].float() for s in states]).mean(0)
                for s in states:
                    s[key].copy_(((1 - op["alpha"]) * s[key].float() + op["alpha"] * mean).to(s[key].dtype))
            return

        for model in models:
            param = dict(model.named_parameters())[op["layer"]]
            w = param.data
            if op["op"] == "scale":
                w.mul_(op["factor"])
            elif op["op"] == "prune":
                k = int(w.numel() * op["frac"])
                if k > 0:
                    threshold = w.abs().flatten().float().kthvalue(k).values
                    w.masked_fill_(w.abs() <= threshold.to(w.dtype), 0)
            elif op["op"] in ("low_rank", "scale_singular"):
                mat = _as_matrix(w).float()
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
                if op["op"] == "low_rank":
                    keep = max(1, int(round(s.numel() * op["keep_frac"])))
                    s = torch.cat([s[:keep], torch.zeros_like(s[keep:])])
                else:
                    top = max(1, int(round(s.numel() * op["top_frac"])))
                    s = s.clone()
                    s[:top] = s[:top] * op["factor"]
                w.copy_((u @ torch.diag(s) @ vh).reshape(w.shape).to(w.dtype))


def editable_layers(model) -> list[str]:
    return [name for name, p in model.named_parameters() if p.dim() >= 2 and p.numel() >= 16]


def summarize_model(model, max_layers: int = 40) -> list[dict[str, Any]]:
    """Compact per-layer diagnostics the LLM reads to decide where to edit."""
    import torch

    rows = []
    with torch.no_grad():
        for name in editable_layers(model)[:max_layers]:
            w = dict(model.named_parameters())[name].data.float()
            mat = _as_matrix(w)
            s = torch.linalg.svdvals(mat)
            energy = (s**2).cumsum(0) / (s**2).sum().clamp_min(1e-12)
            eff_rank = int((energy < 0.9).sum().item()) + 1
            fro = float(torch.linalg.norm(mat))
            spec = float(s[0]) if s.numel() else 0.0
            rows.append(
                {
                    "layer": name,
                    "shape": list(w.shape),
                    "fro_norm": round(fro, 4),
                    "spectral_norm": round(spec, 4),
                    "stable_rank": round(fro**2 / max(spec**2, 1e-12), 2),
                    "rank_90pct_energy": eff_rank,
                    "full_rank": int(s.numel()),
                    "tail_alpha": _hill_alpha(s),
                    "near_zero_frac": round(float((w.abs() < 1e-3 * w.abs().max().clamp_min(1e-12)).float().mean()), 3),
                }
            )
    return rows


def _hill_alpha(singular_values) -> float | None:
    """Hill estimator of the power-law tail of the eigenvalues (WeightWatcher-like)."""
    eig = sorted((float(x) ** 2 for x in singular_values), reverse=True)
    k = max(2, len(eig) // 2)
    if len(eig) < 4 or eig[k - 1] <= 0:
        return None
    logs = [math.log(e / eig[k - 1]) for e in eig[: k - 1] if e > 0]
    mean = sum(logs) / len(logs) if logs else 0.0
    return round(1.0 + 1.0 / mean, 3) if mean > 0 else None


# ==================== Proposers ====================


class Proposer(Protocol):
    def propose(self, summary: dict[str, Any], history: list[dict[str, Any]], k: int) -> list[dict[str, Any]]: ...


class RandomProposer:
    """Baseline with the same operator space and budget (needed for the ablation)."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def propose(self, summary, history, k):
        layers = [row["layer"] for row in summary["layers"]]
        out = []
        for _ in range(k):
            name = self.rng.choice(list(OPS))
            if name not in LAYER_FREE_OPS and not layers:
                continue
            op: dict[str, Any] = {"op": name}
            if name not in LAYER_FREE_OPS:
                op["layer"] = self.rng.choice(layers)
            for arg, (lo, hi) in OPS[name].items():
                op[arg] = self.rng.uniform(lo, hi)
            out.append(op)
        return out


_PROMPT = """You are optimizing a TRAINED neural network directly in weight space.
You do not retrain it. You propose edits; each is scored on held-out validation rows
and kept only if the metric improves.

Metric: {metric} ({direction} is better). Current validation score: {current}.
Number of fold models (edits apply to all of them): {n_folds}.

Per-layer diagnostics (JSON):
{layers}

Allowed edits (arguments are clipped to these ranges):
- {{"op": "low_rank", "layer": L, "keep_frac": 0.05..1.0}}  keep the top singular directions of L (LASER)
- {{"op": "scale_singular", "layer": L, "top_frac": 0.01..1.0, "factor": 0.5..1.5}}  rescale the top singular values
- {{"op": "scale", "layer": L, "factor": 0.5..1.5}}
- {{"op": "prune", "layer": L, "frac": 0.0..0.9}}  zero the smallest-magnitude weights
{extra_ops}
Edits already tried, in order, with the score each reached (accepted ones are applied):
{history}

Hints: layers whose 90%-energy rank is far below full rank are candidates for low_rank;
very large spectral norms or tail_alpha < 2 suggest over-fitting layers; do not repeat
edits that already failed. Propose {k} DIFFERENT edits that are likely to improve the score.
Reply with JSON only: {{"edits": [ ... ]}}"""


class LLMProposer:
    """The agent's own LLM proposes edits from diagnostics and history."""

    def __init__(self, llm=None, fallback_seed: int = 0):
        self.llm = llm
        self.fallback = RandomProposer(fallback_seed)
        self.parse_failures = 0

    def _llm(self):
        if self.llm is None:
            from ..core.config import get_llm_for_role

            self.llm = get_llm_for_role("developer", temperature=0.7)
        return self.llm

    def propose(self, summary, history, k):
        from langchain_core.messages import HumanMessage

        prompt = _PROMPT.format(
            metric=summary.get("metric", "validation metric"),
            direction="higher" if summary.get("higher_is_better", True) else "lower",
            current=summary.get("current_score"),
            n_folds=summary.get("n_folds", 1),
            layers=json.dumps(summary["layers"], indent=0)[:12000],
            history=json.dumps(history[-30:], indent=0) if history else "none yet",
            k=k,
            extra_ops=(
                '- {"op": "fold_soup", "alpha": 0.0..1.0}  move each fold model toward the fold average\n'
                if "fold_soup" in OPS
                else ""
            ),
        )
        try:
            response = self._llm().invoke([HumanMessage(content=prompt)])
            content = response.content
            if isinstance(content, list):
                content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            edits = parse_edits(str(content))
        except Exception:  # an LLM failure must not end the search
            edits = []
        if not edits:
            self.parse_failures += 1
            return self.fallback.propose(summary, history, k)
        return edits[:k]


def parse_edits(text: str) -> list[dict[str, Any]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    edits = data.get("edits") if isinstance(data, dict) else None
    return [e for e in edits if isinstance(e, dict)] if isinstance(edits, list) else []


# ==================== Search ====================


class Evaluator(Protocol):
    def summary(self) -> dict[str, Any]: ...
    def evaluate(self, ops: list[dict[str, Any]], split: str) -> float | None: ...
    def export(self, ops: list[dict[str, Any]]) -> None: ...


@dataclass
class SurgeryResult:
    accepted_ops: list[dict[str, Any]]
    select_before: float | None
    select_after: float | None
    confirm_before: float | None
    confirm_after: float | None
    applied: bool
    evaluations: int
    history: list[dict[str, Any]]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _better(a: float | None, b: float | None, higher: bool, min_delta: float) -> bool:
    if a is None or not math.isfinite(a):
        return False
    if b is None or not math.isfinite(b):
        return True
    return (a - b > min_delta) if higher else (b - a > min_delta)


def run_surgery(
    evaluator: Evaluator,
    proposer: Proposer,
    cfg: SurgeryConfig,
    higher_is_better: bool,
    metric: str = "",
    export: bool = True,
) -> SurgeryResult:
    summary = evaluator.summary()
    layers = [row["layer"] for row in summary.get("layers", [])]
    base_select = evaluator.evaluate([], "select")
    evaluations = 1
    current, accepted = base_select, []
    history: list[dict[str, Any]] = []
    for round_idx in range(cfg.rounds):
        view = {**summary, "metric": metric, "higher_is_better": higher_is_better,
                "current_score": current}
        proposals = proposer.propose(view, history, cfg.proposals_per_round)
        best_op, best_score = None, current
        for raw in proposals:
            op = validate_op(raw, layers)
            if op is None:
                history.append({"round": round_idx, "edit": raw, "score": None, "accepted": False, "note": "invalid"})
                continue
            score = evaluator.evaluate(accepted + [op], "select")
            evaluations += 1
            history.append({"round": round_idx, "edit": op, "score": score, "accepted": False})
            if _better(score, best_score, higher_is_better, cfg.min_delta):
                best_op, best_score = op, score
        if best_op is not None:
            accepted.append(best_op)
            current = best_score
            for h in reversed(history):
                if h.get("edit") == best_op:
                    h["accepted"] = True
                    break

    result = SurgeryResult(accepted, base_select, current, None, None, False, evaluations, history)
    if not accepted:
        result.reason = "no edit improved the select split"
        return result
    result.confirm_before = evaluator.evaluate([], "confirm")
    result.confirm_after = evaluator.evaluate(accepted, "confirm")
    result.evaluations += 2
    if _better(result.confirm_after, result.confirm_before, higher_is_better, 0.0):
        if export:
            evaluator.export(accepted)
        result.applied = True
        result.reason = "confirmed on held-out half"
    else:
        result.reason = "select gain did not hold on the confirm split"
    return result


# ==================== Contract worker (runs generated code) ====================


CONTRACT_INSTRUCTIONS = """
WEIGHT-SURGERY CONTRACT (required for neural-network models; skip it for GBDT/sklearn):
Implement any neural network in PyTorch (not TensorFlow/Keras), because the weight editor only reads torch modules.
After training, also write the directory {surgery_dir} containing:
1. One state_dict per fold: fold_0.pt, fold_1.pt, ... (torch.save(model.state_dict(), ...)).
2. entry.py (standalone, importable, no training at import time) defining:
   - load_models() -> list[torch.nn.Module]: rebuild the architecture, load each fold_k.pt, .eval(), on CPU or CUDA.
   - evaluate(models, split) -> float: MUST run inference with the given models every call (never return a
     stored or hard-coded score; the harness randomizes the weights and checks that the score changes).
     split is "select" or "confirm". For each fold model, predict ITS OWN
     validation rows; then score only the rows whose position in the full OOF array is even ("select") or
     odd ("confirm") with the competition metric. Return a float. Use the same fold assignment as training.
   - export(models) -> None: recompute and overwrite {oof_path} and {test_path} (same shapes/format as the
     ones your training script saved) using the given models, averaging test predictions over folds.
Keep entry.py deterministic and fast (no augmentation, inference only).
"""


def contract_instructions(component_name: str, working_dir: Path) -> str:
    surgery_dir = Path(working_dir) / SURGERY_DIRNAME / component_name
    models_dir = Path(working_dir) / "models"
    return CONTRACT_INSTRUCTIONS.format(
        surgery_dir=surgery_dir,
        oof_path=models_dir / f"oof_{component_name}.npy",
        test_path=models_dir / f"test_{component_name}.npy",
    )


def _worker_main(entry_path: str) -> None:  # pragma: no cover - exercised via subprocess
    import copy
    import importlib.util

    out = sys.stdout
    sys.stdout = sys.stderr  # keep the protocol channel clean of user prints
    spec = importlib.util.spec_from_file_location("surgery_entry", entry_path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(entry_path).parent))
    spec.loader.exec_module(module)
    models = module.load_models()
    pristine = [copy.deepcopy(m.state_dict()) for m in models]

    def reset_and_apply(ops):
        for m, sd in zip(models, pristine, strict=True):
            m.load_state_dict(sd)
        for op in ops:
            apply_op(models, op)

    for line in sys.stdin:
        try:
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "summary":
                reply = {"ok": True, "layers": summarize_model(models[0]), "n_folds": len(models)}
            elif cmd == "evaluate":
                reset_and_apply(msg.get("ops", []))
                reply = {"ok": True, "score": float(module.evaluate(models, msg["split"]))}
            elif cmd == "probe":
                # Sanity check of the generated evaluate(): wreck every weight and the
                # score must move. An evaluate() that ignores the models (e.g. returns a
                # cached OOF score) would let any edit "pass", so the contract is refused.
                import torch

                scores = []
                for seed, mult in ((0, 3.0), (1, 0.3), (2, 0.05)):
                    reset_and_apply([])
                    torch.manual_seed(seed)
                    with torch.no_grad():
                        for m in models:
                            for prm in m.parameters():
                                if torch.is_floating_point(prm):
                                    scale = float(prm.detach().float().abs().mean().item())
                                    if not math.isfinite(scale) or scale == 0.0:
                                        scale = 1.0
                                    prm.add_(torch.randn_like(prm) * scale * mult)
                    scores.append(float(module.evaluate(models, msg.get("split", "select"))))
                reset_and_apply([])
                reply = {"ok": True, "scores": scores,
                         "has_export": callable(getattr(module, "export", None))}
            elif cmd == "export":
                reset_and_apply(msg.get("ops", []))
                module.export(models)
                reply = {"ok": True}
            elif cmd == "quit":
                break
            else:
                reply = {"ok": False, "error": f"unknown cmd {cmd}"}
        except Exception as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        out.write(json.dumps(reply) + "\n")
        out.flush()


class WorkerEvaluator:
    """Parent side: drives the generated entry.py in a scrubbed subprocess."""

    def __init__(self, entry_path: Path, working_dir: Path, timeout_s: int = 900):
        from ..tools.code_executor.process import build_subprocess_env

        self.timeout_s = timeout_s
        env = build_subprocess_env()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kaggle_agents.optimization.weight_surgery", "worker", str(entry_path)],
            cwd=str(working_dir),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def _call(self, msg: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("weight-surgery worker exited")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "worker error"))
        return reply

    def summary(self):
        reply = self._call({"cmd": "summary"})
        return {"layers": reply["layers"], "n_folds": reply["n_folds"]}

    def evaluate(self, ops, split):
        try:
            return self._call({"cmd": "evaluate", "ops": ops, "split": split})["score"]
        except RuntimeError:
            if self.proc.poll() is not None:
                raise
            return None  # an edit that breaks inference just scores as invalid

    def export(self, ops):
        self._call({"cmd": "export", "ops": ops})

    def probe(self, split: str = "select") -> dict[str, Any]:
        return self._call({"cmd": "probe", "split": split})

    def close(self):
        try:
            self._call({"cmd": "quit"}) if self.proc.poll() is None else None
        except Exception:
            pass
        finally:
            if self.proc.poll() is None:
                self.proc.kill()


def check_contract(evaluator: Any) -> str | None:
    """Return a reason string if the generated entry.py cannot be trusted, else None.

    Catches the failure seen on aptos2019 (Dec 2026): the LLM wrote
    ``def evaluate(models, split): return 0.8447...`` -- a constant -- so every
    edit scored the same and the comparison measured nothing.
    """
    if not hasattr(evaluator, "probe"):
        return None  # in-process evaluators used in tests/benchmarks
    try:
        base_select = evaluator.evaluate([], "select")
        probe = evaluator.probe("select")
    except Exception as exc:  # noqa: BLE001
        return f"invalid contract: {exc}"[:300]
    if base_select is None or not math.isfinite(base_select):
        return "invalid contract: evaluate() did not return a finite score"
    perturbed = [x for x in probe.get("scores", []) if x is not None]
    if perturbed and all(math.isfinite(x) and abs(x - base_select) < 1e-12 for x in perturbed):
        return "invalid contract: evaluate() ignores the model weights (score unchanged after perturbing them)"
    if not probe.get("has_export"):
        return "invalid contract: entry.py has no export(models)"
    return None


def _make_proposer(name: str, seed: int) -> Proposer | None:
    if name == "random":
        return RandomProposer(seed)
    if name == "llm":
        return LLMProposer(fallback_seed=seed)
    return None  # "none": contract only, no edits


def run_for_component(
    component_name: str,
    working_dir: Path,
    higher_is_better: bool,
    metric: str = "",
    proposer: Proposer | None = None,
) -> dict[str, Any] | None:
    """
    Run surgery for one component if its contract exists. Never raises.

    ``WEIGHT_SURGERY_PROPOSER`` may list several proposers, e.g. ``llm,random,none``.
    All of them search the SAME trained checkpoints (a paired comparison); only
    the first one's edits are exported to the component's predictions, the
    others are measured on the held-out confirm half and logged. ``none`` means
    no edits (the baseline).
    """
    entry = Path(working_dir) / SURGERY_DIRNAME / component_name / "entry.py"
    if not entry.is_file():
        return None
    cfg = SurgeryConfig()
    names = [n.strip() for n in cfg.proposer.split(",") if n.strip()] or ["llm"]
    if proposer is not None:
        names = ["custom"]
    reports: list[dict[str, Any]] = []
    evaluator = None
    try:
        evaluator = WorkerEvaluator(entry, Path(working_dir), cfg.timeout_s)
        problem = check_contract(evaluator)
        if problem:
            names = []
            reports.append({"component": component_name, "proposer": "contract",
                            "applied": False, "reason": problem})
        for idx, name in enumerate(names):
            report: dict[str, Any] = {"component": component_name, "proposer": name,
                                      "exported": idx == 0}
            current = proposer if name == "custom" else _make_proposer(name, cfg.seed)
            try:
                if current is None:
                    report.update({"applied": False, "reason": "baseline (no edits)"})
                else:
                    result = run_surgery(
                        evaluator, current, cfg, higher_is_better, metric, export=idx == 0
                    )
                    report.update(result.to_dict())
                    fallbacks = getattr(current, "parse_failures", None)
                    if fallbacks is not None:
                        # rounds where the LLM call failed or gave no edits and the
                        # random fallback proposed instead; non-zero means the
                        # "llm" arm is partly a random arm.
                        report["llm_fallback_rounds"] = fallbacks
                    if idx > 0 and result.applied:
                        report["applied"] = False
                        report["reason"] = "shadow run: confirmed but not exported"
            except Exception as exc:
                report.update({"applied": False, "reason": f"error: {exc}"[:500]})
            reports.append(report)
            if evaluator.proc.poll() is not None:
                break
    except Exception as exc:
        reports.append({"component": component_name, "proposer": names[0],
                        "applied": False, "reason": f"error: {exc}"[:500]})
    finally:
        if evaluator is not None:
            evaluator.close()
    log = Path(working_dir) / SURGERY_DIRNAME / "reports.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        for report in reports:
            fh.write(json.dumps(report, default=str) + "\n")
    for report in reports:
        print(
            f"   🔧 Weight surgery [{component_name}/{report.get('proposer')}]: "
            f"{report.get('reason')} (select {report.get('select_before')} -> "
            f"{report.get('select_after')}, confirm {report.get('confirm_before')} -> "
            f"{report.get('confirm_after')})"
        )
    return reports[0] if reports else None


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        _worker_main(sys.argv[2])
    else:
        print("usage: python -m kaggle_agents.optimization.weight_surgery worker ENTRY.py")
        sys.exit(2)
