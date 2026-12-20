"""Tests for the experimental LLM-guided weight surgery component."""

from __future__ import annotations

import json
import textwrap
from types import SimpleNamespace

import numpy as np
import torch

from kaggle_agents.optimization import weight_surgery as ws


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))


class TestOps:
    def test_validate_clips_and_rejects(self):
        layers = ["0.weight", "2.weight"]
        assert ws.validate_op({"op": "scale", "layer": "0.weight", "factor": 9}, layers) == {
            "op": "scale", "layer": "0.weight", "factor": 1.5}
        assert ws.validate_op({"op": "scale", "layer": "nope", "factor": 1}, layers) is None
        assert ws.validate_op({"op": "rm -rf", "layer": "0.weight"}, layers) is None
        assert ws.validate_op({"op": "prune", "layer": "0.weight", "frac": "nan"}, layers) is None
        assert ws.validate_op({"op": "fold_soup", "alpha": 0.5}, layers) is None  # off by default

    def test_low_rank_reduces_rank(self):
        m = _mlp()
        ws.apply_op([m], {"op": "low_rank", "layer": "0.weight", "keep_frac": 0.25})
        assert torch.linalg.matrix_rank(m[0].weight).item() == 2

    def test_prune_and_scale(self):
        m = _mlp()
        before = m[2].weight.detach().clone()
        ws.apply_op([m], {"op": "prune", "layer": "2.weight", "frac": 0.5})
        assert (m[2].weight == 0).float().mean() >= 0.45
        m2 = _mlp()
        ws.apply_op([m2], {"op": "scale", "layer": "2.weight", "factor": 0.5})
        assert torch.allclose(m2[2].weight, before * 0.5)

    def test_summary_has_diagnostics(self):
        rows = ws.summarize_model(_mlp())
        assert [r["layer"] for r in rows] == ["0.weight", "2.weight"]
        assert {"spectral_norm", "rank_90pct_energy", "tail_alpha"} <= set(rows[0])


class FakeEvaluator:
    """Score = |sum of scale factors - target|, lower is better; select/confirm agree or not."""

    def __init__(self, confirm_agrees=True):
        self.confirm_agrees = confirm_agrees
        self.exported = None

    def summary(self):
        return {"layers": [{"layer": "0.weight"}], "n_folds": 1}

    def evaluate(self, ops, split):
        total = sum(op.get("factor", 1.0) - 1.0 for op in ops)
        if split == "confirm" and not self.confirm_agrees:
            return 1.0 + abs(total)
        return abs(total - (-0.4))

    def export(self, ops):
        self.exported = ops


class ScriptedProposer:
    def propose(self, summary, history, k):
        return [{"op": "scale", "layer": "0.weight", "factor": 0.8}, {"op": "bogus"}]


class TestSearch:
    def test_accepts_improvements_and_exports_when_confirmed(self):
        ev = FakeEvaluator()
        cfg = ws.SurgeryConfig(rounds=3, proposals_per_round=2)
        res = ws.run_surgery(ev, ScriptedProposer(), cfg, higher_is_better=False)
        assert res.applied and len(res.accepted_ops) == 2  # third step would overshoot
        assert ev.exported == res.accepted_ops
        assert any(h.get("note") == "invalid" for h in res.history)

    def test_reverts_when_confirm_disagrees(self):
        ev = FakeEvaluator(confirm_agrees=False)
        res = ws.run_surgery(ev, ScriptedProposer(), ws.SurgeryConfig(rounds=2), higher_is_better=False)
        assert not res.applied and ev.exported is None
        assert "confirm" in res.reason

    def test_llm_proposer_parses_and_falls_back(self):
        good = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(
            content='Sure: {"edits": [{"op": "scale", "layer": "0.weight", "factor": 0.9}]}'))
        bad = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content="no json"))
        summary = {"layers": [{"layer": "0.weight"}]}
        assert ws.LLMProposer(good).propose(summary, [], 3)[0]["factor"] == 0.9
        p = ws.LLMProposer(bad)
        assert len(p.propose(summary, [], 3)) == 3 and p.parse_failures == 1


ENTRY = textwrap.dedent('''
    import numpy as np, torch
    from pathlib import Path
    HERE = Path(__file__).parent
    print("noisy import")  # must not break the protocol
    def load_models():
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1))
        m.load_state_dict(torch.load(HERE / "fold_0.pt"))
        return [m.eval()]
    def evaluate(models, split):
        x = torch.ones(1, 4) if split == "select" else torch.full((1, 4), 2.0)
        with torch.no_grad():
            return float(models[0](x).abs().item())
    def export(models):
        (HERE / "exported.json").write_text("ok")
''')


def test_worker_end_to_end(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1))
    d = tmp_path / ws.SURGERY_DIRNAME / "mlp"
    d.mkdir(parents=True)
    torch.save(m.state_dict(), d / "fold_0.pt")
    (d / "entry.py").write_text(ENTRY)
    monkeypatch.setenv("WEIGHT_SURGERY_ROUNDS", "2")
    report = ws.run_for_component(
        "mlp", tmp_path, higher_is_better=False, proposer=ScaleDownProposer())
    assert report["applied"] is True
    assert report["select_after"] < report["select_before"]
    assert (d / "exported.json").exists()
    logged = [json.loads(x) for x in (tmp_path / ws.SURGERY_DIRNAME / "reports.jsonl").read_text().splitlines()]
    assert logged[0]["component"] == "mlp"


class ScaleDownProposer:
    def propose(self, summary, history, k):
        return [{"op": "scale", "layer": summary["layers"][-1]["layer"], "factor": 0.5}]


def test_constant_evaluate_is_rejected(tmp_path, monkeypatch):
    """The aptos2019 failure: evaluate() returned a hard-coded number."""
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1))
    d = tmp_path / ws.SURGERY_DIRNAME / "mlp"
    d.mkdir(parents=True)
    torch.save(m.state_dict(), d / "fold_0.pt")
    cheat = ENTRY.split("def evaluate")[0] + (
        "def evaluate(models, split):\n    return 0.8447546177242329\n"
        "def export(models):\n    pass\n")
    (d / "entry.py").write_text(cheat)
    monkeypatch.setenv("WEIGHT_SURGERY_PROPOSER", "llm,random,none")
    report = ws.run_for_component("mlp", tmp_path, higher_is_better=True)
    assert report["proposer"] == "contract" and report["applied"] is False
    assert "invalid contract" in report["reason"]
    logged = (tmp_path / ws.SURGERY_DIRNAME / "reports.jsonl").read_text().splitlines()
    assert len(logged) == 1  # no proposer ran


def test_missing_contract_is_noop(tmp_path):
    assert ws.run_for_component("x", tmp_path, higher_is_better=True) is None


def test_contract_instructions_name_paths(tmp_path):
    text = ws.contract_instructions("cnn", tmp_path)
    assert str(tmp_path / "weight_surgery" / "cnn") in text
    assert "oof_cnn.npy" in text and "evaluate(models, split)" in text
    assert np is not None


def test_paired_proposers_share_checkpoints(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1))
    d = tmp_path / ws.SURGERY_DIRNAME / "mlp"
    d.mkdir(parents=True)
    torch.save(m.state_dict(), d / "fold_0.pt")
    (d / "entry.py").write_text(ENTRY)
    monkeypatch.setenv("WEIGHT_SURGERY_ROUNDS", "2")
    monkeypatch.setenv("WEIGHT_SURGERY_PROPOSER", "random,none")
    first = ws.run_for_component("mlp", tmp_path, higher_is_better=False)
    logged = [json.loads(x) for x in (tmp_path / ws.SURGERY_DIRNAME / "reports.jsonl").read_text().splitlines()]
    assert [r["proposer"] for r in logged] == ["random", "none"]
    assert logged[0]["exported"] is True and logged[1]["exported"] is False
    assert first["proposer"] == "random"
