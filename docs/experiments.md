# Learning from different kinds of failure

[Thesis](../paper/coin_reorientation.pdf) · [Frozen protocol](../configs/coin_residual_protocol.json) · [Trial records](../evaluation/data/) · [Recompute the results](running.md)

## Why use failure labels?

In an exploratory sweep, the script scored 10/20 at both friction coefficients 0.6 and 1.8. At 0.6 it dropped the coin eight times. At 1.8 it missed the target angle in eight trials. A sampler that uses success rate alone assigns both conditions the same difficulty.

I tested whether preserving these distinctions helped find a good policy sooner and whether that policy worked on new starts. The sweep helped define the training conditions. Its results appear on pages 2–4 of the thesis and are separate from both evaluations below.

## A successful turn

A right Wuji hand on a simulated UR5e starts palm up. The 8 g coin is 30 mm in diameter and 3 mm thick. Each request gets one initialization attempt. The coin settles for 60 control steps with the index and middle fingers in a prepared pinch. The controller then has up to 120 steps at 20 Hz. Each control step contains 25 MuJoCo steps of 2 ms.

The palm-relative face normal after settling defines the starting orientation. I project the fixed axis hint (−1, 0, −0.3) onto the plane perpendicular to this normal, normalize the projection and rotate the normal by +60° around it. The resulting target stays fixed throughout the trial. Spinning the coin around its face normal earns no credit.

The [task tracker](../dexcasa/envs/coin_task.py) requires ten consecutive endpoints with all of the following properties.

- The current normal is within 5° of the target and the hand supports the coin.
- Linear speed is at most 0.02 m/s and angular speed is at most 0.5 rad/s.
- The coin stays in the workspace, within 40 mm of its settled position, and passes overlap and contact checks.

A physical violation invalidates the episode even if the coin later reaches the target. The tracker checks peak overlap, cross-finger intersections, arm drift, foreign contacts, simulator warnings and finite state values. [Task configuration](../configs/coin_reorient.json)

## Controller and reward

The [script](../dexcasa/policies/scripted_coin_reorient.py) increases the first index joint target by 0.5 rad over 60 steps using a smoothstep ramp, then holds. The actor adjusts only the first two joints on each of the index and middle fingers. In this order, the four limits are ±0.08, ±0.04, ±0.08 and ±0.04 rad. The controller adds the offsets to the scripted position targets and clips the resulting commands to the actuator ranges.

| Actor input | Values |
| --- | ---: |
| Hand positions and velocities | 40 |
| Coin position, current normal and target normal in the palm frame | 9 |
| Finite differences of position and normal | 6 |
| Elapsed time and script phase | 2 |
| Next scripted finger targets | 20 |
| Consecutive hold progress | 1 |

The inputs use native units. The actor samples a diagonal Gaussian during training and applies tanh to bound each action. Evaluation uses the squashed mean. Zero output weights and biases in the last actor layer make the initial deterministic policy reproduce the script.

Separate actor and critic networks have two 64-unit tanh layers each. PPO uses 256-step rollouts, four epochs, minibatches of 64, a learning rate of 0.0003, discount 0.99, GAE parameter 0.95 and clip ratio 0.2.

The [training reward](../dexcasa/learning/residual.py) uses discounted progress toward the directed goal, a strict-success bonus and costs for time, drops, physical violations and squared residual magnitude. The task tracker determines success independently of cumulative reward.

## What changed between runs

Each method trained once at each learner seed (31, 47, 89). The nine runs each used 65,536 control steps, for 589,824 total. Settling and validation were counted separately. Only the sampling rule changed. Each perturbation bound in the table applies independently to each translation or palm-frame rotation-vector component.

| Training condition | Sliding friction μ | Translation bound | Rotation bound |
| --- | ---: | ---: | ---: |
| Nominal | 1.0 | ±0.25 mm | 0° |
| Low friction | 0.6 | ±0.25 mm | 0° |
| High friction | 1.8 | ±0.25 mm | 0° |
| Combined | 0.8 | ±0.50 mm | ±1° |

Each run begins with one shuffled visit to each condition. Uniform sampling continues with equal probabilities. The two adaptive methods maintain a separate 20-episode history per condition. Rejected resets, errors and budget truncations do not enter the histories.

- **Success-rate** gives each condition weight proportional to the fraction of recent episodes that failed.
- **Failure-aware** chooses uniformly among observed failure types, then gives each condition weight proportional to its recent fraction of that type. Labels distinguish physical violations, drops, failed holds and angular misses.

Both adaptive methods make a uniform draw with probability 0.25. If no failures are available they always draw uniformly. The [sampler](../dexcasa/learning/sampling.py) receives training outcomes only. Validation episodes leave its history unchanged.

## Development validation

Each learner faced four training conditions crossed with reset seeds 100–103 at step zero and every 8,192 steps. Each run also evaluated the unmodified script once. These ten panels per run account for 1,440 requests.

![Nine development curves on a shared 16-start panel. The dashed line shows 11 scripted successes and the dotted line marks 15 successes.](../assets/figures/development.png)

| Sampler | Normalized AUC, mean ± sample SD | Reached 15/16 | Selected | Last |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 0.5703 ± 0.1087 | 0/3 | 37/48 | 25/48 |
| Success-rate | 0.5898 ± 0.0423 | 1/3 | 39/48 | 34/48 |
| Failure-aware | 0.6289 ± 0.0117 | 3/3 | 46/48 | 20/48 |

Normalized AUC is the trapezoidal integral of success fraction over training steps divided by 65,536. All three method means were below the constant script reference of 11/16 (0.6875). The 90% target requires 15 successes in 16 attempts.

The failure-aware learners first reached the threshold at 8,192, 24,576 and 40,960 steps. At the next check they scored 14, 8 and 10 out of 16. The only success-rate learner to reach the threshold did so at the last check. I selected the earliest checkpoint with the highest success count in each run and froze [all nine selections](../checkpoints/) before held-out evaluation.

## Held-out evaluation

Ten conditions crossed with reset seeds 1000–1019 give 200 starts per policy. The script and all nine learners share these starts. Every initialization succeeded. The primary rate counts successes per requested trial, so the denominator would include any rejected starts.

![Held-out success rates and individual learner scores.](../assets/figures/heldout.png)

| Method | Successes | Paired wins vs. script | Paired losses vs. script |
| --- | ---: | ---: | ---: |
| Script | 171/200 | — | — |
| Uniform | 494/600 | 44 | 63 |
| Success-rate | 538/600 | 41 | 16 |
| Failure-aware | 514/600 | 56 | 55 |

A win means that the learner succeeded where the script failed on the same start. A loss reverses those outcomes. The three learners per method reuse each script outcome three times. The 600 comparisons per method reflect 200 unique starts. I report the observed differences without a claim of statistical significance.

### Where the ranking changes

![Performance across familiar conditions with new starts, single-factor variations and reserved combinations.](../assets/figures/generalization.png)

Failure-aware sampling had the highest success rate on the four familiar conditions with new seeds (210/240). Success-rate sampling led on the two reserved friction and pose combinations (105/120). The script succeeded on all 80 other single-factor starts.

![Success counts out of 20 for every policy and condition. Failure-aware seed 47 ranges from 20/20 to 0/20 on the two reserved combinations.](../assets/figures/conditions.png)

The single-factor conditions varied friction (0.8 or 1.4), translation (±0.5 mm) or rotation (±3°) relative to nominal. The two reserved combinations used μ = 0.6 or 1.4 together with ±0.5 mm and ±1°. These combinations were excluded from pilot runs, training and checkpoint selection. [Matched example trajectories](demos.md)

### Failure analysis

![Drop, failed-hold and angular-miss rates per requested trial for all four methods.](../assets/figures/failures.png)

| Controller | Drop | Hold failure | Angular miss |
| --- | ---: | ---: | ---: |
| Script | 14 | 3 | 12 |
| Uniform | 33 | 8 | 65 |
| Success-rate | 14 | 17 | 31 |
| Failure-aware | 5 | 27 | 54 |

Each failure gets one label. A drop takes precedence over a timeout. If a timed-out trial entered the target band, it counts as a hold failure. Otherwise it counts as an angular miss. The archived name `insufficient_rotation` also covers wrong-direction turns. No held-out trial had a physical violation or runtime error.

Failure-aware policies dropped the coin in 0.8% of requests, compared with 7.0% for the script. They missed more holds and angles per request. The small net difference in success hides these changes in how the policies failed.

## Limits

The study covers one simulated coin, one prepared pinch, discrete friction settings and small pose changes. It uses simulator state and does not test grasp acquisition, full flips, visual control or hardware transfer. A small validation panel made early peaks influential, and three learner seeds provide limited evidence about variability. Any tuning informed by these held-out results would need a fresh test panel.
