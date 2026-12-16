"""Training and evaluation conditions, ordered failure labels and per-cell metrics."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .eval_coin_flip import jsonable


def conditions():
    def cell(name, friction=1., translation_mm=.25, tilt_deg=0.):
        return dict(name=name, friction=friction, translation_mm=translation_mm, tilt_deg=tilt_deg)
    return [cell("nominal")] + [cell(f"friction_{mu:g}", friction=mu) for mu in (.4, .6, .8, 1.2, 1.4, 1.8, 2.)] + [
        cell(f"translation_{mm:g}mm", translation_mm=mm) for mm in (.5, 1., 2.)] + [
        cell(f"tilt_{deg:g}deg", tilt_deg=deg) for deg in (1., 3., 5.)] + [
        cell("combined_0.8", .8, .5, 1.), cell("combined_1.2", 1.2, .5, 1.)]


RESERVED_COMBINATIONS = [dict(friction=mu, translation_mm=.5, tilt_deg=1.) for mu in (.6, 1.4)]


def config_for_condition(condition):
    from dexcasa.envs.coin_task import CoinReorientConfig
    base = CoinReorientConfig()
    return replace(base, max_reset_attempts=1,
                   coin=replace(base.coin, friction=(condition["friction"], *base.coin.friction[1:])),
                   jitter=condition["translation_mm"] / 1000.,
                   rotation_jitter=float(np.radians(condition["tilt_deg"])))


def execution_outcome(success, physical_valid, dropped, entered_tolerance):
    """The frozen label priority for a completed valid-start episode."""
    if success:
        return "success"
    if not physical_valid:
        return "physical_violation"
    if dropped:
        return "drop"
    return "hold_failure" if entered_tolerance else "insufficient_rotation"


def classify(row):
    if row.get("execution_error"):
        return "runtime_error"
    if not row["reset_valid"]:
        return "reset_rejection"
    entered = any(s["info"]["angle_goal"] <= np.radians(5.) for s in row["trace"])
    return execution_outcome(row["success"], row.get("physical_valid") is not False,
                             row["dropped"], entered)


def augment(row, condition, settled_normal=None):
    row["condition"] = condition
    row["outcome"] = classify(row)
    row["entered_tolerance"] = any(s["info"]["angle_goal"] <= np.radians(5.) for s in row["trace"])
    row["requested_translation_m"] = row["reset"].get("perturbation")
    row["requested_rotvec_rad"] = row["reset"].get("rotation_perturbation")
    row["settled_position_palm_m"] = row["reset"].get("object_palm_pos")
    row["settled_quaternion_world_xyzw"] = row["reset"].get("object_quat")
    row["settled_face_normal_palm"] = jsonable(settled_normal)
    contacts = row["reset"].get("effective_contacts", {})
    pairs = {name: value["friction"] for name, value in contacts.items()
             if "finger2_" in name or "finger3_" in name}
    row["measured_pinch_contact_friction"] = pairs
    row["friction_matches_request"] = bool(pairs) and all(
        np.allclose(value[:2], condition["friction"], atol=1e-12, rtol=0.) for value in pairs.values())
    row["reset_attempt_count"] = len(row["reset"].get("attempts", []))
    return row


def summarize(rows):
    result = {}
    for name in dict.fromkeys(row["condition"]["name"] for row in rows):
        subset = [row for row in rows if row["condition"]["name"] == name]
        valid = [row for row in subset if row["reset_valid"]]
        success = sum(row["success"] for row in subset)
        result[name] = dict(condition=subset[0]["condition"], requested=len(subset), accepted=len(valid),
                            successes=success, reset_acceptance=len(valid)/len(subset),
                            valid_start_success=success/len(valid) if valid else None,
                            all_request_success=success/len(subset),
                            outcome_counts=dict(Counter(row["outcome"] for row in subset)),
                            reset_problem_counts=dict(Counter(p for row in subset for p in row["reset"].get("problems", []))),
                            entered_tolerance=sum(row["entered_tolerance"] for row in valid),
                            physical_violation_flags=sum(row.get("physical_valid") is False for row in valid),
                            execution_drop_flags=sum(row["dropped"] for row in valid),
                            reset_drop_flags=sum(row["reset"].get("dropped", False) for row in subset),
                            friction_matches=sum(row["friction_matches_request"] for row in subset),
                            steps=sum(row["length"] for row in subset),
                            wall_seconds=sum(row["wall_seconds"] for row in subset),
                            final_angle_degrees=[row["final_angle_goal_degrees"] for row in valid],
                            failure_seeds=[row["seed"] for row in subset if not row["success"]])
    return result
