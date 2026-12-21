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

Reading (Gemini Helium, `google/gemini-helium`, commit 616c108, Dec 20-21):
- Helium is the first editor with a gain whose CI excludes zero on all three seeds with fixed
  thresholds (+0.023 to +0.035), and on two of three with refit thresholds. It beats refitting the
  thresholds, random edits, the short fine-tune and Flash on every seed. It answered every turn
  (no empty replies), used 25 turns per seed and 30-33 minutes of model time; seed 42 ended without
  FINAL and was judged on the best weights it checked with score() (OOF 0.876).
- What it did: in all three seeds its main tool was a closed-form ridge refit of the last layers on
  OOF features (with a penalty searched by fold-held-out correlation), plus some BN and conv-head
  statistics, features pooled from earlier blocks (B3-B5, spatial grids, RBF and whitening
  transforms) and fold-ensemble weights.
- The plain closed-form baseline does not explain the gain: refitting each fold model's final
  Linear layer by ridge on its own OOF rows (penalty by inner CV, no LLM; commit 895f650) gives
  -0.017 to -0.010 with fixed thresholds and -0.006 to +0.015 refit; shrinking toward the trained
  head gives -0.003 to +0.006 / -0.005 to +0.010. Helium is above both on every seed.
- What the exported weights show: Helium rewrote whole late blocks (fold 0: blocks.6 on seed 1,
  blocks.4-6 on seed 2, blocks.5 BN and blocks.6 on seed 42; relative change about 1.0), i.e. it
  compiled a new readout into the network's own weights.
- A classic readout on the same kind of inputs (pooled outputs of blocks 3-6 plus the pre-logit
  features, linear or RBF kernel ridge, per fold model on its own OOF rows, penalty by inner CV;
  commit d23f4e2) nearly matches Helium once thresholds are refit for every method: kernel ridge
  +0.020 / +0.004 / +0.022 vs Helium +0.033 / +0.008 / +0.017 (seeds 42 / 1 / 2). Helium is
  ahead on two seeds and behind on one, all within each other's CIs. With fixed thresholds Helium
  is far ahead (+0.023 to +0.035 vs -0.005 to +0.006), because it tuned its output for QWK at the
  fixed cutoffs while the ridge readouts minimise squared error.
- Reading: the LLM found by itself, and wrote into the weights, an edit about as good as a
  standard closed-form readout over intermediate features. We have no evidence yet that it beats
  that readout. Open: a second dataset, more seeds, Helium's refit thresholds are fit on OOF rows
  its edit had seen (biased against it), and model cost (about 30 minutes of Helium per seed).

Reading (earlier runs, before Helium):
- After the gate, the LLM arm improved one seed by +0.002 QWK and left the other two unchanged;
  random improved none. That is inside seed-to-seed noise, so no claim of a gain yet.
- Without the gate, edits that looked best on the select half hurt the held-out half on average
  (LLM -0.0019, random -0.0011). The select/confirm gate is what keeps the component safe.
- The LLM mostly proposes low_rank (LASER-style) and scale_singular edits; random mostly pruning.

Next steps for a paper-grade claim: 10+ seeds, a stronger base model, a grid baseline at the same
budget, and grading the exported test predictions with `mlebench grade-sample`.

### Agentic editor with full access (`scripts/weight_edit_agent.py`, Dec 20, 2026)

Setup, following the weight-space programming papers (arXiv 2611.26841, 2611.21885) with the
controls of 2612.07194: per seed, 25% of the images are held out as a test set (grouped by an
image hash so duplicates stay on one side) and no fold model trains on them. The LLM gets a Python
session with all 5 fold models (every tensor readable and writable), the out-of-fold (OOF) images
and labels, forward passes and activation hooks, with every row passed through a model counted
against a budget of 30 full OOF passes; no gradients, no files, no test data. 25 turns. Every
method sees the same OOF data and is judged on the test set (5-fold ensemble average), with fixed
thresholds and with thresholds refit on OOF; deltas against `none`, paired bootstrap 95% CI.
EfficientNet-B0, 6 epochs, 2471 train / 824 test images per seed.

Test QWK delta against `none`, fixed thresholds [95% CI] / thresholds refit on OOF:

| Method | Seed 42 | Seed 1 | Seed 2 |
| :--- | :--- | :--- | :--- |
| none (test QWK) | 0.8594 | 0.8545 | 0.8633 |
| thresholds refit only | -0.0013 [-0.018, 0.015] | +0.0145 [-0.002, 0.031] | +0.0075 [-0.006, 0.021] |
| random edits, 30 passes | 0.0000 / -0.0035 | +0.0022 / -0.0052 | +0.0031 / +0.0065 |
| short fine-tune (grid of 3, BN frozen) | +0.0040 / +0.0082 | +0.0047 / -0.0027 | +0.0059 / +0.0203 [0.005, 0.036] |
| Gemini 3 Flash, chat history | +0.0053 [-0.001, 0.013] / -0.0037 | +0.0131 [-0.004, 0.030] / +0.0018 | worker crashed |
| Gemini 3 Flash, single-message history | +0.0013 [-0.004, 0.008] / +0.0019 | not run | not run |
| Gemini 4 Neon | no edit delivered (3 attempts) | no edit delivered | not run |
| ridge refit of the head, no LLM (`ridge_head`) | -0.0170 [-0.034, 0.001] / +0.0096 [-0.006, 0.027] | -0.0109 [-0.031, 0.010] / -0.0062 [-0.021, 0.009] | -0.0100 [-0.027, 0.009] / +0.0149 [0.001, 0.029] |
| same, shrunk toward the trained head (`ridge_head_prior`) | -0.0029 [-0.011, 0.006] / +0.0036 [-0.007, 0.015] | +0.0056 [-0.003, 0.016] / -0.0054 [-0.014, 0.002] | -0.0021 [-0.011, 0.008] / +0.0100 [-0.001, 0.022] |
| ridge on pooled block 3-6 + head features, no LLM (`multi_ridge`) | -0.0008 [-0.015, 0.016] / +0.0153 [-0.002, 0.034] | -0.0044 [-0.023, 0.016] / -0.0037 [-0.019, 0.011] | +0.0058 [-0.011, 0.022] / +0.0190 [0.006, 0.032] |
| RBF kernel ridge on the same features, no LLM (`multi_kridge`) | -0.0007 [-0.014, 0.015] / +0.0196 [0.004, 0.038] | -0.0050 [-0.023, 0.016] / +0.0044 [-0.012, 0.020] | +0.0033 [-0.014, 0.019] / +0.0215 [0.009, 0.034] |
| Gemini Helium, single-message history | +0.0350 [0.022, 0.050] / +0.0326 [0.016, 0.048] | +0.0244 [0.007, 0.042] / +0.0079 [-0.008, 0.024] | +0.0231 [0.008, 0.038] / +0.0174 [0.004, 0.032] |

Reading:
- No LLM run beat the simple baselines. Flash's fixed-threshold gains match what refitting the
  thresholds alone gives (seed 1: +0.0131 vs +0.0145), and shrink to +0.002 once thresholds are
  refit, so they are mostly calibration of the output scale, not better features.
- The short gradient fine-tune on the same OOF rows is the only method positive on all three seeds
  with fixed thresholds; its only CI that excludes zero is seed 2 with refit thresholds (+0.020).
- Gemini 4 Neon never delivered an edit. Over OpenRouter it returned empty text in most turns of a
  long multi-turn chat (fixed by sending the session as one message), then analysed for 24 turns
  (113 min) without declaring FINAL; its edit worker also died silently in the last turn. It was
  exploring a ridge refit of the final layer on OOF features. Since commit 616c108 the model is
  warned 3 turns before the end and a session without FINAL is judged on the best weights it
  checked with score(); no Neon run used that version yet.
- Runs stopped when the OpenRouter credit ran out (Neon cost roughly US$5-8 per seed by our
  estimate, as the history grows each turn). Neon on seeds 1, 2 and 42 and Flash on seeds 1 and 2
  with the single-message history remain to run (`/content/run_v3.sh` in the Colab).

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
