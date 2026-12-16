# Run the coin study

Use the repository root as the working directory. The commands below use a
POSIX shell and Python 3.11. The recorded results, checkpoint checks and
demonstration replay all work without MuJoCo, a GPU or downloaded robot assets.

## Recompute the results

```bash
python3.11 -m evaluation.compare
```

This standard-library command checks the 1,440 development records, repeats
checkpoint selection and summarizes the 2,000 held-out requests. The input
CSVs contain trial outcomes. They support recounting and pairing, while the
full time series needed for physics-level inspection are included only for
the four [filmed trials](demos.md).

## Check the policies and recorded commands

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[learning,dev]'
python -m scripts.checkpoints
python -m evaluation.replay
python -m pytest -q -rs
```

The first check verifies the [frozen policy index](../checkpoints/README.md)
and each file's SHA-256 before loading it on the CPU with
`weights_only=True`. It checks the saved settings and compares four
normalized actions against a recorded probe. The default absolute tolerance
is one float32 machine epsilon (about 1.19 × 10⁻⁷) to accommodate differences
between CPU math libraries. Add `--exact` to require the original exact
comparison. Only load checkpoints from sources you trust.

The replay uses recorded observations to check the hand targets and scores
the saved measurements step by step. It makes no physics calls. The tests
skip simulator-dependent cases when their dependencies are missing.

To rebuild the five experimental plots and both captioned GIFs, run the
following commands. These replace the generated PNGs and GIFs under
`assets/`. They leave the CSVs, MP4s and saved trajectories unchanged.

```bash
python -m pip install -e '.[analysis,media]'
python -m evaluation.figures
python -m scripts.build_demos
```

## Set up the simulator

The original CPU experiments ran on Linux with Python 3.11.16, PyTorch 2.7.1,
NumPy 2.2.5, SciPy 1.15.3, MuJoCo 3.3.1 and a pinned robosuite 1.5.2
revision. Use a separate environment for these versions. Installation needs
Git, network access to the upstream projects and the Wuji hand files. The
tabletop task uses no kitchen assets. See [third-party sources](../THIRD_PARTY.md).

```bash
python3.11 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -e '.[sim,dev]'
mkdir -p third_party
git clone https://github.com/wuji-technology/wuji-description.git third_party/wuji-description
git -C third_party/wuji-description checkout --detach 4c1073d0a3ad1daaf6546d219db751d8448d3888
export WUJI_DESCRIPTION_DIR="$PWD/third_party/wuji-description"
export NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
python -m pytest -q -rs
```

If the pinned Wuji checkout already exists elsewhere, set
`WUJI_DESCRIPTION_DIR` to its root and skip the clone and checkout. The
loader expects `hand/body-with-soft/mjcf/right_simplified.xml` and the
referenced meshes. Training and evaluation disable cameras. On a Linux
host with OSMesa installed, the original headless settings were
`MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. The runners leave the
graphics backend to the host.

## Rerun the matched examples

```bash
python -m scripts.evaluate
python -m scripts.evaluate --high-friction
```

Each command simulates the script and failure-aware learner 47 at reset seed
1000. The default uses the reserved combination at friction 0.6. The second
uses 1.4. Both include position and rotation perturbations. After recording
each attempt the runner checks the physical start against the script, counts
the 60 settling steps separately and retains the full trajectory. Inspect
`outputs/eval-low/` and `outputs/eval-high/` for the manifest, per-request
JSON files and summary. A physical-start mismatch or runtime error stops the
run before it writes a summary.

Repeat the entire panel with the nine archived checkpoints and the script using
`python -m scripts.evaluate --full`. This writes to `outputs/eval-full/`.
Add `--exact` to require exact checkpoint probes. Matching an inference
probe alone cannot establish identical contact dynamics across platforms.

## Train and select new policies

```bash
python -m scripts.train
python -m scripts.train --full --plan
python -m scripts.evaluate --full --plan
```

The first command performs one 256-step PPO update under failure-aware
sampling and checks the script, initial policy and updated policy on one
nominal development start. This smoke test uses a separate training seed and
writes to `outputs/train-smoke/`. The two `--plan` commands print schedules
without starting the simulator or writing results.

For a new nine-run experiment, allow several hours of CPU time and several
GB of free disk space for per-step logs, checkpoints and traces. The runner
processes the jobs sequentially.

```bash
python -m scripts.train --full
python -m scripts.checkpoints --runs outputs/train-full
python -m scripts.evaluate --full --runs outputs/train-full --out outputs/eval-retrained
```

Training uses 65,536 control steps for each method and seed. A separate
environment scores saved policies on 16 development starts at step zero and
every 8,192 steps. After all nine jobs finish, `selection.json` records the
earliest maximum for each run. The last command uses this new selection.
Omitting `--runs` uses the original archived selection.

All simulation and training runs require a fresh destination. Pass `--out`
to change it. Checkpoints support inference reload. They omit the simulator
state needed to resume an interrupted episode. Use a new test panel if you
tune a policy after examining the published held-out outcomes.

## Verification

The original weights loaded on CPU and all nine configuration and probe
checks passed within tolerance. The largest absolute probe difference was
4.47 × 10⁻⁸. The four archived trajectories also passed the recorded-state
checks. A separate fixed-state test double exercised one 256-step PPO
update, checkpoint reload and selection for each sampler. It supplied no
physics or experimental evidence. The simulator and robot assets were
unavailable during packaging, so new training and physics evaluation remain
unverified. See the [verification record](provenance.md#verification).
