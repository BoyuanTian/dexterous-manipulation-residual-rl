# In-Hand Coin Reorientation with Residual Reinforcement Learning

**Does knowing how a grasp failed help a robot choose what to practice next?**

I used residual PPO to teach a simulated hand to turn a coin 60° and hold it steady. All three failure-aware runs reached at least 15 successes in 16 development trials, then fell below that threshold at the next check. On held-out starts, **success-rate sampling** scored highest at **89.7%**, followed by failure-aware sampling (85.7%), the script (85.5%) and uniform sampling (82.3%).

[Thesis](paper/coin_reorientation.pdf) · [Experiments](docs/experiments.md) · [Run the code](docs/running.md) · [Data](evaluation/data/) · [Tests](tests/)

## Two matched trials

At lower friction, the scripted controller drops the coin. The learned corrections keep it in the hand and bring it within 1.99° of the target.

[![At friction 0.6 the script drops the coin and residual PPO completes the ten-step hold.](assets/demos/low.gif)](assets/demos/low.mp4)

At higher friction, the same learned policy finishes 7.64° from the target, outside the 5° tolerance. The script succeeds.

[![At friction 1.4 the script succeeds and the learned policy times out without reaching the target.](assets/demos/high.gif)](assets/demos/high.mp4)

The two controllers share the same start within each pair. Both conditions include pose variation. I chose opposite outcomes from one frozen policy (seed 47, step 24,576). It missed all 20 turns in the second condition. The other two failure-aware policies each succeeded 20/20 times. [Trial details and original videos](docs/demos.md)

## My contribution

For my ECE 496 undergraduate thesis at the University of Illinois Urbana-Champaign, I built the tabletop simulation, scripted controller and task scorer. In an early sweep, the script succeeded 10/20 times at two friction settings. At one, it usually failed by dropping the coin. At the other, it usually missed the angle. I implemented a residual PPO learner and compared three sampling rules over nine training runs to test whether that distinction helped.

## Robot and controller

A simulated UR5e carries a 20-joint Wuji right hand in MuJoCo and robosuite. A 30 mm coin starts between the index and middle fingers. The task is to rotate its face normal toward a fixed, palm-relative target. The hand must support the coin within 5° of that target for ten consecutive control steps (0.5 s) while meeting speed and contact limits.

![A scripted turn supplies nominal joint targets. The PPO actor adjusts four finger joints using state and script features. An independent scorer measures the hold and sends training outcomes to the sampler.](assets/figures/controller.svg)

The actor and critic each have two 64-unit hidden layers. The actor sees 78 state and script features. It adds bounded offsets to the first two joints of each pinching finger. A zero offset preserves the original command. Friction and failure labels stay outside the policy input.

| Training sampler | How it chooses the next condition |
| --- | --- |
| Uniform | Draw equally from four friction and pose conditions. |
| Success-rate | Give more weight to conditions with higher recent failure rates. |
| Failure-aware | Draw a recent failure type uniformly, then favor conditions where it occurred more often. |

The two curricula keep the last 20 completed outcomes per condition and sample uniformly 25% of the time. All three methods use the same PPO settings, task, reward and budget of 65,536 control steps per seed. [Sampler implementation](dexcasa/learning/sampling.py) · [Residual controller](dexcasa/learning/residual.py) · [PPO](dexcasa/learning/ppo.py)

## Results

**Development validation.** I evaluated each learner on 16 fixed starts every 8,192 steps. Failure-aware sampling reached at least 15/16 successes in three of three runs, success-rate sampling in one, and uniform sampling in none. The three selected failure-aware checkpoints scored 46/48 in total. At the end of training those learners scored 20/48.

**Held-out evaluation.** I froze the earliest checkpoint with the highest development score for each run. The script and nine learned policies each faced the same 200 new starts across ten conditions. Each learned method therefore has 600 evaluations on 200 distinct starts.

![Held-out successes by controller. The script scored 171/200, uniform sampling 494/600, success-rate 538/600 and failure-aware 514/600.](assets/figures/heldout.png)

Failure-aware sampling had the fewest drops (5/600), alongside 27 failed holds and 54 angular misses. Compared with the script, it gained 56 successes and lost 55 on paired trials. Three training seeds and one prepared grasp limit what these results say about other objects, initial grasps or physical robots.

[Learning curves, failure analysis and all conditions](docs/experiments.md) · [Experimental record](docs/provenance.md)

## Check the results

From the repository root, use Python 3.11 or later to recompute the tables from the included trial records. This step uses only the standard library.

```bash
python -m evaluation.compare
```

To verify all nine checkpoints and reconstruct the hand commands in the four filmed trials, run these commands in a fresh virtual environment.

```bash
python -m pip install -e '.[learning]'
python -m scripts.checkpoints
python -m evaluation.replay
```

The replay checks inference and scoring on saved states. [Installation and running instructions](docs/running.md) cover plotting, simulation, training and a new evaluation. [Verification notes](docs/provenance.md#verification) describe the checks completed for this release.

## Acknowledgments and references

I thank Prof. Katie Driggs-Campbell for supervising my thesis and the Human-Centered Autonomy Lab at UIUC for their guidance. [Software and robot model credits](THIRD_PARTY.md)

- Johannink et al., [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201).
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Mehta et al., [Active Domain Randomization](https://proceedings.mlr.press/v100/mehta20a.html).
