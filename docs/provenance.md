# Experimental record

## Source and scope

This repository contains the tabletop coin study from Boyuan Tian's ECE 496 thesis, *Learning from failure types in simulated in-hand coin reorientation*. The [18-page PDF](../paper/coin_reorientation.pdf), [editable HTML](../paper/coin_reorientation.html) and [original learning curves](../paper/development_curves.png) are unchanged. Download the HTML and PNG together for offline reading.

The final DexCasa snapshot was `c2e63998d2c1d3cec075df92e7ea5d6fa864b1cf`. The original training, scoring audit and checkpoint freeze are identified by `d621950`, `f3083c5` and `97eaf44` in the thesis. These identifiers refer to the research archive. This standalone distribution has its own directory structure.

The original evaluation window was December 4–10, 2026. A scheduling amendment was recorded at 20:53 Chicago time on November 23, before the first held-out request. The evaluation ran from 20:55 to 21:36 that evening. The ten conditions, reset seeds, selected weights and scoring rules stayed fixed. The calendar in the [protocol](../configs/coin_residual_protocol.json) records the original plan.

## Finding the evidence

| Original reference in the thesis | Public counterpart |
| --- | --- |
| Training protocol and checkpoint freeze | [Original JSON files](../configs/) and [portable checkpoint paths](../checkpoints/index.json) |
| Development validation in §4–5 | [1,440 request records](../evaluation/data/development.csv) and [per-seed selections](../checkpoints/README.md) |
| Held-out tables in §6–7 and the appendix | [2,000 request records](../evaluation/data/heldout.csv) and [analysis](../evaluation/compare.py) |
| Individual trajectories | [Four matched examples](../assets/demos/traces/) and [replay notes](demos.md) |
| Historical run commands on page 13 | [Standalone commands](running.md) |

The two public tables retain every request and remove machine-specific record paths. [Column definitions](../evaluation/data/README.md) explain the derived flags. The large archive of per-step simulator measurements, earlier research tasks and private experiment logs are omitted. The original manifest and schedule amendment can be identified by their digests on page 13.

## Implementation changes

- The [PPO implementation](../dexcasa/learning/ppo.py), [condition sampler](../dexcasa/learning/sampling.py), [scripted turn](../dexcasa/policies/scripted_coin_reorient.py), six configuration files and nine selected checkpoints retain their original bytes.
- The task configuration and tracker are importable without the simulator. The residual controller imports the shared geometry helper from this module. The environment uses the same compiled tabletop model interface, with a configurable Wuji asset path.
- The public runners reuse the original training loop and checkpoint validation. They replace the archived calendar, Git checkout checks and parallel job management with local paths and separate output folders. The evaluation runner checks one physical start per matched group.
- The analysis, plots, captioned GIFs and recorded-command check are utilities for this release. Their inputs are the archived study results. A new simulation writes its own records under `outputs/`.

## Verification

| Check | Result during preparation |
| --- | --- |
| Recount and selection | All 1,440 development and 2,000 held-out rows agreed with the source tables. The earliest-maximum rule selected the nine archived checkpoints. All ten policies shared each of 200 starts. |
| Frozen policies | Nine SHA-256 checks, configuration checks and CPU inference probes passed. The largest absolute difference on the normalized probe was 4.47 × 10⁻⁸. |
| Original trajectory archive | All 2,000 raw JSON digests matched the released table. Recomputing hand targets and tracker decisions from saved measurements covered 147,578 control steps. The maximum absolute target error was approximately 7.15 × 10⁻⁹ rad. Hold, validity, success and termination decisions agreed throughout. |
| Included examples | The same check is runnable on all 311 steps of the [four included trajectories](../evaluation/replay.py). The maximum absolute target error was approximately 3.58 × 10⁻⁹ rad. |
| Installation and tests | An editable install and wheel install were checked with existing dependencies. The CPU test run used Python 3.12.4, PyTorch 2.8.0, NumPy 1.26.4 and SciPy 1.13.1. Pytest reported 100 passed and 4 skipped, including one simulator-dependent test module. |

These checks replay saved measurements. MuJoCo, robosuite and the external hand assets were unavailable for the release tests. A fresh dependency installation, live physics rollouts, end-to-end retraining and an independent repeat of the held-out experiment remain unverified. See the [original simulator versions](running.md#set-up-the-simulator) and [third-party notes](../THIRD_PARTY.md).
