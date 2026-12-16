"""Shared episode recorder and accounting used for the directed 60° turn."""

from collections import Counter
import json
from pathlib import Path
import time
import traceback

import numpy as np


def jsonable(value):
    """Strict JSON: numpy values become builtin values; unavailable metrics stay null."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(jsonable(payload), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def snapshot(env, phase, step):
    """Enough physical state for exact pose replay; no simulation runs during replay."""
    data = env.sim.data
    return dict(phase=phase, step=step, qpos=np.asarray(data.qpos).tolist(),
                qvel=np.asarray(data.qvel).tolist(), time=float(data.time),
                act=np.asarray(data.act).tolist(), ctrl=np.asarray(data.ctrl).tolist())


def run_episode(env, policy, seed):
    """Do not retry invalid resets or omit exceptions from the attempted denominator."""
    from dexcasa.envs.pick_place import ResetError

    row = dict(seed=seed, reset_valid=False, success=False, dropped=False,
               termination_reason="reset_failure", length=0, final_angle_goal_degrees=None,
               final_face_rotation_degrees=None, max_face_rotation_degrees=None,
               max_supported_face_rotation_degrees=None, max_valid_supported_face_rotation_degrees=None,
               max_hold_count=0,
               trace=[], replay=[], video=None)
    started = time.perf_counter()
    try:
        obs = env.reset(seed=seed)
    except ResetError as exc:
        row.update(reset=jsonable(env.last_reset), error=str(exc), error_type=type(exc).__name__,
                   error_stage="reset", execution_error=False)
        row["dropped"] = bool(env.last_reset.get("dropped", False))
        row["replay"].append(snapshot(env, "reset_failure", 0))
    except Exception as exc:
        row.update(reset=jsonable(env.last_reset), termination_reason="reset_failure",
                   error=f"{type(exc).__name__}: {exc}", error_type=type(exc).__name__,
                   error_stage="reset", execution_error=True, traceback=traceback.format_exc())
    else:
        row.update(reset_valid=True, reset=jsonable(env.last_reset))
        row["replay"].append(snapshot(env, "initial", 0))
        error_stage = "policy"
        try:
            policy.reset(obs, env)
            done = False
            while not done:
                error_stage = "policy"
                action = policy.act(obs)
                phase = policy.phase
                error_stage = "step"
                obs, reward, done, info = env.step(action)
                step = len(row["trace"]) + 1
                row["trace"].append(dict(step=step, phase=phase, action=jsonable(action.to_dict()),
                                         reward=float(reward), done=bool(done), info=jsonable(info)))
                row["replay"].append(snapshot(env, phase, step))
            row.update(success=bool(info["success"]), termination_reason=info["termination_reason"],
                       final_angle_goal_degrees=float(np.degrees(info["angle_goal"])),
                       final_face_rotation_degrees=float(np.degrees(info["face_rotation"])))
        except Exception as exc:
            fail = getattr(env, "fail", None)
            if callable(fail):
                fail(exc, stage="runtime")
            row.update(termination_reason="runtime_error", error=f"{type(exc).__name__}: {exc}",
                       error_type=type(exc).__name__, error_stage=error_stage, execution_error=True,
                       traceback=traceback.format_exc())
        if row["trace"]:
            infos = [step["info"] for step in row["trace"]]
            supported = [item["face_rotation"] for item in infos if item["supported"]]
            valid_supported = [item["face_rotation"] for item in infos
                               if item["supported"] and item["physical_valid"]]
            row.update(length=len(infos), dropped=any(item["dropped"] for item in infos),
                       max_face_rotation_degrees=float(np.degrees(max(item["face_rotation"] for item in infos))),
                       max_supported_face_rotation_degrees=float(np.degrees(max(supported))) if supported else None,
                       max_valid_supported_face_rotation_degrees=(float(np.degrees(max(valid_supported)))
                                                                   if valid_supported else None),
                       max_hold_count=max(item["max_hold_count"] for item in infos),
                       max_object_penetration=max(item["episode_peak_penetration"] for item in infos),
                       max_excluded_cross_digit_intersection=max(
                           item["episode_peak_excluded_cross_digit_intersection"] for item in infos),
                       final_info=infos[-1], phase_at_end=policy.phase,
                       last_measured_angle_goal_degrees=float(np.degrees(infos[-1]["angle_goal"])),
                       last_measured_face_rotation_degrees=float(np.degrees(infos[-1]["face_rotation"])),
                       physical_valid=bool(infos[-1]["physical_valid"]))
    row["wall_seconds"] = time.perf_counter() - started
    return row


def summarize(rows):
    n = len(rows)
    values = lambda key: [row[key] for row in rows if row.get(key) is not None]
    mean = lambda key: float(np.mean(values(key))) if values(key) else None
    maximum = lambda key: max(values(key), default=None)
    return dict(attempted=n, reset_passes=sum(row["reset_valid"] for row in rows),
                reset_failures=sum(not row["reset_valid"] for row in rows),
                successes=sum(row["success"] for row in rows),
                success_rate=sum(row["success"] for row in rows) / n if n else None,
                drops=sum(row["dropped"] for row in rows),
                runtime_errors=sum(row["termination_reason"] == "runtime_error" for row in rows),
                execution_errors=sum(row.get("execution_error", False) for row in rows),
                termination_reasons=dict(Counter(row["termination_reason"] for row in rows)),
                mean_final_angle_goal_degrees=mean("final_angle_goal_degrees"),
                max_face_rotation_degrees=maximum("max_face_rotation_degrees"),
                max_supported_face_rotation_degrees=maximum("max_supported_face_rotation_degrees"),
                max_valid_supported_face_rotation_degrees=maximum("max_valid_supported_face_rotation_degrees"),
                max_hold_count=maximum("max_hold_count"),
                max_object_penetration_m=maximum("max_object_penetration"),
                max_excluded_cross_digit_intersection_m=maximum("max_excluded_cross_digit_intersection"),
                reset_failure_seeds=[row["seed"] for row in rows if not row["reset_valid"]],
                physically_invalid_episodes=sum(row.get("physical_valid") is False for row in rows),
                invalid_reason_counts=dict(Counter(reason for row in rows
                                                   for reason in row.get("final_info", {}).get("invalid_reasons", []))),
                success_seeds=[row["seed"] for row in rows if row["success"]],
                video_count=sum(row.get("video") is not None for row in rows))
