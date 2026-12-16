# Reading the paired trials

[Low-friction MP4](../assets/demos/low.mp4) · [High-friction MP4](../assets/demos/high.mp4) · [Four original trajectories](../assets/demos/traces/) · [All held-out outcomes](../evaluation/data/heldout.csv)

Both clips use the failure-aware policy from seed 47, selected at step 24,576 on the development set. Reset seed 1000 fixes the perturbation draw. The two policies in each video share the same settled physical state, verified by the initial state and its SHA-256 digest.

| Condition | Controller | Time | Final error | Outcome |
| --- | --- | ---: | ---: | --- |
| μ = 0.6 | Script | 3.10 s | 19.13° | Drop |
| μ = 0.6 | Failure-aware | 3.15 s | 1.99° | Success |
| μ = 1.4 | Script | 3.30 s | 3.02° | Success |
| μ = 1.4 | Failure-aware | 6.00 s | 7.64° | Angular miss |

Both conditions combine the indicated sliding friction with translation bounds of ±0.5 mm and rotation-vector bounds of ±1° per component. Changing the friction can change the settled state. Matching applies within each pair.

## Why show both cases?

The same learner succeeded on every low-friction start in this group and missed the target angle on every high-friction start. The other two failure-aware learners succeeded on all 20 high-friction starts each. These examples illustrate variation between learners. The comparison across the two reserved conditions includes all three seeds.

| Reserved condition | Script | Uniform | Success-rate | Failure-aware |
| --- | ---: | ---: | ---: | ---: |
| μ = 0.6 plus pose variation | 11/20 | 41/60 | 46/60 | 47/60 |
| μ = 1.4 plus pose variation | 20/20 | 45/60 | 59/60 | 40/60 |

## From a saved state to a frame

The original videos were rendered on December 2 from the November 23 evaluation records. Each view starts with the settled grasp and shows one frame per control step at 20 Hz. Rendering advanced the simulator by zero physics steps. The left view holds its final frame for 0.05 s in the low-friction pair and 2.70 s in the high-friction pair while the right trial finishes.

The GIFs use equal crops of the original paired MP4s. The overlays show elapsed control time, angular error and the current number of consecutive valid hold samples. Ten valid samples complete the task. The GIFs pause an extra 1.5 seconds on the final frame for readability. The MP4s retain the original camera framing and captions.

## Verify the trajectories

With the [learning dependencies](running.md) installed, run `python -m evaluation.replay`. It checks both pairs against the evaluation table and verifies the selected weights. For each of the 311 control steps it reconstructs the script and, for the learned policy, the 78 inputs and the residual action. It compares all 20 finger targets with the next stored controls, allowing an absolute error of 10⁻⁷ rad. The task tracker also checks goal error, physical validity, hold count, success and termination.

This check uses recorded states and contact measurements. It cannot predict what a new physics rollout would do. To regenerate the GIFs from the paired videos and JSON records, install the media dependencies and run `python -m scripts.build_demos`.
