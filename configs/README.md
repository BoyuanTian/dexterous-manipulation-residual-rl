# Experiment configuration

The six JSON files match the final source snapshot byte for byte.

- [Study protocol](coin_residual_protocol.json) defines the three samplers, PPO settings, checkpoint selection and evaluation panel. The final evaluation uses reset seeds **1000–1019**, with the same 200 starts for each policy.
- [Training domain](coin_residual_domain.json) specifies the four training cells, development seeds and reserved combinations. Each perturbation bound applies independently to each coordinate.
- [Frozen checkpoints](coin_residual_frozen_checkpoints.json) list the nine validation selections and their hashes. The [public index](../checkpoints/index.json) maps the same selections to the local weight files.
- [Directed task](coin_reorient.json) and [scripted action](coin_reorient_scripted.json) describe the 60° goal and index joint command.
- [Original pinch preset](coin_flip_adjacent.json) supplies the coin geometry, initial joint positions and holding targets shared by the two task definitions. The 180° goal in that earlier preset belongs to a separate development task. The study uses the [60° scorer](../dexcasa/envs/coin_task.py).

The JSON files retain historical paths under `outputs/`, the earlier task's
20–39 seed range and the planned evaluation dates. The evaluation took
place on November 23, 2026, from 20:55 to 21:36 in Chicago. The schedule
change was recorded before the first held-out request. The conditions,
seeds, selected policies and scoring rules stayed fixed. Rerunning the
study from this checkout does not require the historical output tree.
