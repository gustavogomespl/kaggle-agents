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
