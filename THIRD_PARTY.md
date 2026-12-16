# Third-party software and model credits

The coin task runs on a robosuite tabletop in MuJoCo. The simulator, robot
descriptions, meshes, textures and third-party Python packages are installed
separately. This repository includes the task implementation, trained
checkpoints, experimental records and rendered examples from the study.

## Simulation and learning

| Component in the original experiment | Role | Upstream license information |
| --- | --- | --- |
| [robosuite 1.5.2](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c) | Table arena, UR5e arm and controllers | [MIT and MuJoCo notice](https://github.com/ARISE-Initiative/robosuite/blob/master/LICENSE) · Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab |
| [Wuji Technology, wuji-description](https://github.com/wuji-technology/wuji-description/tree/4c1073d0a3ad1daaf6546d219db751d8448d3888) | 20-joint right hand, simplified collision model | [MIT](https://github.com/wuji-technology/wuji-description/blob/main/LICENSE) · Wuji Technology |
| [MuJoCo 3.3.1](https://github.com/google-deepmind/mujoco) | Contact dynamics and rendering | [Apache 2.0](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) |
| [PyTorch 2.7.1](https://github.com/pytorch/pytorch) | PPO training and inference | [BSD-style license and notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |

The [hand adapter](dexcasa/models/wuji_hand.py) reads the upstream
`right_simplified.xml` and builds a local robosuite wrapper. It adds fingertip
sites and translates contact filters into collision groups and exclusions.
The [demonstrations](assets/demos/) replay the recorded states of the
Wuji hand and robosuite UR5e.

The original development environment also included
[RoboCasa](https://github.com/robocasa/robocasa/tree/4f8a2980def75a55dff96b990745b83540425f09)
for separate kitchen tasks. RoboCasa lists [MIT for code and CC BY 4.0 for
assets and datasets](https://github.com/robocasa/robocasa#license). The
coin study used no kitchen scenes or datasets.

The revision links identify the original checkouts. License summaries reflect
the upstream default branches. The historical license files could not be
verified directly. Check the notices accompanying the version and individual
assets you use before redistributing them.

## Thesis

The [original PDF](paper/coin_reorientation.pdf) embeds subsets of Liberation
Sans and Liberation Serif under the [SIL Open Font License 1.1](https://github.com/liberationfonts/liberation-fonts/blob/main/LICENSE).
The font credits belong to Google Corporation and Red Hat, Inc.

These notices describe third-party materials only. They do not assign a
license to the project's code, weights, data, figures, videos or thesis.
