# Experimental: LLM-guided weight surgery on the solution network

Branch `experimento/llm-weight-surgery`. Off by default (`KAGGLE_AGENTS_WEIGHT_SURGERY=true`).

## Idea

After the developer trains a PyTorch model component, the agent's own LLM (the same Gemini that
writes the solution) reads per-layer diagnostics of the trained network (norms, spectrum,
90%-energy rank, a WeightWatcher-like tail exponent) and proposes edits in weight space:
`low_rank` (LASER), `scale_singular` (Transformer²-style), `scale`, `prune`. Each edit is scored on
half of the OOF rows ("select"); the best improving edit per round is kept. The accepted sequence
must also improve the other half ("confirm"), otherwise nothing changes. Only then the component's
`oof_*.npy` / `test_*.npy` are rewritten, and the normal trusted OOF recomputation and hill-climbing
gate decide whether the component is accepted.

The LLM picks operators and arguments, never raw weight values (LLM optimizers only beat random
search in small spaces: OPRO arXiv:2309.03409, EvoLLM arXiv:2402.18381).

## Contract

With the flag on, the developer prompt for model components asks for
`weight_surgery/<component>/fold_k.pt` and an `entry.py` with `load_models()`,
`evaluate(models, split)` and `export(models)`. The entry runs in a subprocess with the scrubbed
environment used for all generated code; the LLM and its keys stay in the parent.

## Offline benchmark (CPU, random proposer, 19 evaluations per case)

`scripts/weight_surgery_benchmark.py`: 5-fold MLP on sklearn digits and breast cancer, 5 seeds,
TEST log loss on a split the search never sees.

| | digits | breast cancer |
| :--- | :--- | :--- |
| test improved | 3/5 | 4/5 |
| unchanged (confirm rejected) | 1/5 | 1/5 |
| test worse | 1/5 (0.074 -> 0.084) | 0/5 |

Raw rows: `docs/research/weight_surgery_benchmark_random.jsonl`.

Findings to report honestly:
- `fold_soup` (averaging fold models) leaked: it improved both OOF halves and worsened test, because
  each fold model mixes in weights trained on the other folds' validation rows. It is disabled by
  default (`WEIGHT_SURGERY_ALLOW_FOLD_SOUP`).
- Much of the log-loss gain may be calibration (shrinking the last layer works like temperature
  scaling). Add temperature scaling as a baseline before claiming more.
- The Gemini proposer has not run yet (no key in this environment). The paper needs LLM vs random
  vs grid at the same evaluation budget.

## APTOS 2019 on a Colab L4 (Dec 20, 2026)

### Inside the agent (full MLE-bench run)
- On a T4 the agent trained a 5-fold EfficientNet (CV QWK 0.8448), but Gemini wrote the contract's
  `evaluate(models, split)` as `return 0.8447546177242329`. Every LLM and random edit therefore
  scored the same and nothing was measured. This is a reward-hacking style shortcut by the code
  model, worth reporting. Commit 52867fe adds a probe: before any proposer runs, the worker perturbs
  every weight at three sizes and refuses the contract if the score never moves, or if `export` is
  missing.
- On an L4 the agent's first model failed all three attempts (two 2800 s timeouts, one code error),
  so the run was stopped before the editor could run on it.

### Controlled run (`scripts/weight_surgery_aptos.py`)
Fixed 5-fold `tf_efficientnet_b0.ns_jft_in1k` regressor, 256 px, 6 epochs (about 35 s per fold on an
L4), QWK with fixed thresholds. Edits are chosen on even OOF rows ("select") and judged on odd rows
("confirm"). Gemini 3 Flash via OpenRouter as the LLM proposer; random has the same budget
(about 19 evaluations each). In all three seeds the LLM arm used real LLM edits (no fallback).

| Seed | Baseline confirm QWK | LLM: confirm after its select-best edits | Random: same | Kept after the confirm gate |
| :--- | :--- | :--- | :--- | :--- |
| 42 | 0.7864 | 0.7858 (-0.0006) | 0.7863 (-0.0000) | none |
| 1 | 0.7955 | 0.7976 (+0.0021) | no select gain | LLM (low_rank + scale_singular) |
| 2 | 0.8149 | 0.8076 (-0.0073) | 0.8116 (-0.0033) | none |

#### Same checkpoints, Gemini 4 Neon as the proposer (`google/gemini-4-neon` via OpenRouter)

| Seed | Baseline confirm QWK | Gemini 4 Neon | Gemini 3 Flash | Random | Kept after the gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 0.7864 | 0.7759 (-0.0105) | 0.7858 (-0.0006) | 0.7863 (-0.0000) | none |
| 1 | 0.7955 | 0.7987 (+0.0032) | 0.7976 (+0.0021) | no select gain | Neon / Flash |
| 2 | 0.8149 | 0.8143 (-0.0006) | 0.8076 (-0.0073) | 0.8116 (-0.0033) | none |

Neon behaves like Flash: it prefers low_rank on squeeze-excitation layers, wins on the same seed
(+0.003 after the gate) and fails on the other two. Ungated means: Neon -0.0026, Flash -0.0019,
random -0.0011. A larger model did not make the editor reliable on this setup.

Reading:
- After the gate, the LLM arm improved one seed by +0.002 QWK and left the other two unchanged;
  random improved none. That is inside seed-to-seed noise, so no claim of a gain yet.
- Without the gate, edits that looked best on the select half hurt the held-out half on average
  (LLM -0.0019, random -0.0011). The select/confirm gate is what keeps the component safe.
- The LLM mostly proposes low_rank (LASER-style) and scale_singular edits; random mostly pruning.

Next steps for a paper-grade claim: 10+ seeds, a stronger base model, a grid baseline at the same
budget, and grading the exported test predictions with `mlebench grade-sample`.

## Running

```bash
# offline benchmark
uv run python scripts/weight_surgery_benchmark.py --proposers none random llm --seeds 0 1 2 3 4
# in the pipeline (MLE-bench), same Gemini setup as the paper runs
export KAGGLE_AGENTS_WEIGHT_SURGERY=true WEIGHT_SURGERY_PROPOSER=llm   # or random for the ablation
```

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `WEIGHT_SURGERY_ROUNDS` | 4 | Rounds of proposals |
| `WEIGHT_SURGERY_PROPOSALS` | 4 | Edits per round |
| `WEIGHT_SURGERY_PROPOSER` | `llm` | `llm` or `random` |
| `WEIGHT_SURGERY_MIN_DELTA` | 1e-5 | Minimum select-split gain |
| `WEIGHT_SURGERY_ALLOW_FOLD_SOUP` | false | Offer the leaky fold soup |

Related: GradReason (arXiv:2611.11005), LASER (2312.13558), model soups (2203.05482),
SWA (1803.05407), TIES (2306.01708), evolutionary merge (2403.13187), WeightWatcher (2002.06716).
