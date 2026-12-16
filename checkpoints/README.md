# Frozen policies

Each training run used the same 16 development starts at step 0 and every
8,192 control steps through step 65,536. Selection kept the checkpoint
with the most successes in each run, breaking ties in favor of the earlier
step. The nine policies were frozen before held-out evaluation.

## Development validation

Both score columns count successes on the 16 development starts. The last
column shows how each run ended, including declines after selection.

| Sampler | Learner seed | Selected step | At selection | At step 65,536 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 31 | 65,536 | 13 | 13 |
| Uniform | 47 | 8,192 | 12 | 6 |
| Uniform | 89 | 24,576 | 12 | 6 |
| Success-rate | 31 | 16,384 | 12 | 7 |
| Success-rate | 47 | 65,536 | 15 | 15 |
| Success-rate | 89 | 8,192 | 12 | 12 |
| Failure-aware | 31 | 8,192 | 15 | 5 |
| Failure-aware | 47 | 24,576 | 16 | 11 |
| Failure-aware | 89 | 40,960 | 15 | 4 |

See the [development records](../evaluation/data/development.csv) for all
validation checkpoints and the [held-out records](../evaluation/data/heldout.csv)
for the separate evaluation of the frozen policies and scripted baseline.

## File integrity

The [index](index.json) preserves the [original selection record](../configs/coin_residual_frozen_checkpoints.json)
with each `path` updated relative to the repository root. The `.pt` files
are byte-for-byte copies. Each contains the actor and critic parameters,
optimizer state, random number generator states and experiment settings.

- `successes` and `final_budget_successes` correspond to the two score columns.
- `sha256` identifies the original checkpoint bytes.
- `deterministic_probe` contains the four normalized actions for a fixed
  78-element input, `np.linspace(-1, 1, 78, dtype="float32")`.
- `reload_probe_matches_validation` records the original reload check.

Run `python -m scripts.checkpoints` from the repository root to verify the
files and repeat the inference check. This command runs no simulation.
