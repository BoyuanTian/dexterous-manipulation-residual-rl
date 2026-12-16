# Evaluation records

Run `python -m evaluation.compare` from the repository root to recompute the results with the Python standard library. The two CSVs contain every evaluation request from the matched study. They exclude training episodes, the pilot and the earlier friction sweep.

## Development

[`development.csv`](development.csv) contains 1,440 requests. Each of the nine training runs evaluated the script once and the learner at nine checkpoints, each time on four conditions with reset seeds 100–103.

- `learner_seed` identifies the training run within each `method`. A row with `panel=scripted` has an empty `training_steps` field. Step zero is the deterministic, untrained residual policy. The script repeats and step-zero outcomes match on all 16 starts.
- `is_selected` marks the earliest checkpoint with the most successes in each run. `is_final` marks step 65,536. Both flags can be true. Only the selected policies went to held-out evaluation.
- Normalized AUC integrates success per request over training steps using the trapezoidal rule, then divides by 65,536. Only the nine learner checkpoints enter the integral. The reported SD is the sample standard deviation across three learners.
- The 90% threshold requires 15 successes in 16 attempts. A dash in the next-score column means the learner never reached the threshold or first reached it at the last checkpoint.

## Held-out evaluation

[`heldout.csv`](heldout.csv) contains 2,000 requests. The script and nine selected learners share 200 starts. Each start combines one of ten conditions with a reset `seed` from 1000 to 1019. The [protocol](../../configs/coin_residual_protocol.json) specifies perturbation bounds for each condition. The [checkpoint index](../../checkpoints/index.json) maps each learner and selected training step to its weights.

- `group` distinguishes four familiar conditions with new seeds, four other single-factor conditions and two reserved friction–pose combinations.
- `start_sha256` identifies the recorded physical start shared by all ten policies. A paired win means only the learner succeeded. A loss means only the script succeeded. Each method makes 600 comparisons by reusing the 200 script results for three learners.
- `request_id` and `record_sha256` identify the original episode and its JSON file. The [four filmed episodes](../../assets/demos/traces/) are included. The full trajectory archive is omitted. These summaries support recounting outcomes and checking pairings. They cannot independently verify the physics at every substep.

## Scoring and provenance

Each row counts toward the denominator. All resets were accepted in both logs. `control_steps` excludes settling. The terminal angle alone cannot determine success.

| Recorded outcome | Meaning |
| --- | --- |
| `success` | Ten consecutive valid hold samples at 20 Hz, including angular error ≤5° |
| `drop` | The coin dropped, even if it had entered the target tolerance |
| `hold_failure` | The target tolerance was reached, but the full hold was never completed |
| `insufficient_rotation` | The coin never entered tolerance. This angular miss can include overshoot or a wrong-direction turn |

No held-out request ended in a reset rejection, runtime error or physical violation. The original logs assigned one outcome per request.

The public development table preserves the values in `validation_requests.csv` and joins the selection flags from `checkpoints.csv` on method, learner seed, panel and training step. The held-out table preserves the corresponding columns of `requests.csv`. The exports omit local record paths, timing and redundant diagnostics. Every held-out record digest was checked against its original episode before export.
