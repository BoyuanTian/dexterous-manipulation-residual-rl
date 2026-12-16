"""The examples must retrace the measured controls and the ten-step hold."""
import csv

import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
from evaluation import replay


def test_demo_pairs_with_frozen_actor(capsys):
    replay.main()
    output = capsys.readouterr().out
    assert output.count("max target error") == 4
    assert "drop" in output and "insufficient_rotation" in output
    assert output.count("success") == 2


def test_changed_control_and_hold_are_detected():
    with (replay.ROOT / "evaluation/data/heldout.csv").open(newline="") as f:
        rows = {r["request_id"]: r for r in csv.DictReader(f)}
    script, _ = replay.load_pair("reserved_combined_1.4", rows)
    script["replay"][1]["ctrl"][10] += 0.01
    with pytest.raises(ValueError, match="hand target"):
        replay.check_episode(script)
    script["replay"][1]["ctrl"][10] -= 0.01
    script["trace"][-1]["info"]["hold_count"] = 9
    with pytest.raises(ValueError, match="scoring mismatch"):
        replay.check_episode(script)
