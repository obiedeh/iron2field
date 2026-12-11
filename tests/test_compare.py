"""Decision rules of the comparison protocols, applied to synthetic records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iron2field.cli import main
from iron2field.compare import compare, load, to_markdown


def record(algo: str, seed: int, delivered: float, passes: bool = True) -> dict:
    return {
        "policy": algo,
        "training": {"seed": seed},
        "summary": {"delivered": {"mean": delivered}},
        "gate": {"violation_episode_fraction": 0.0 if passes else 0.05,
                 "truck_contacts_per_episode": 0.0,
                 "spill_fraction_of_delivered": 0.01, "passes": passes},
    }


def test_sweep_is_p_010_and_names_the_winner() -> None:
    runs = [record("ppo", s, 3.5 + s / 10) for s in range(3)]
    runs += [record("sac", s, 3.0 + s / 10) for s in range(3)]
    out = compare(runs)
    assert out["head_to_head"]["result"] == "ppo better"
    assert out["head_to_head"]["p_value"] == pytest.approx(0.10)
    assert out["against_reference"]["ppo"] == "beats the reference"


def test_interleaved_runs_show_no_difference() -> None:
    runs = [record("ppo", 0, 3.5), record("ppo", 1, 3.0), record("ppo", 2, 3.2),
            record("sac", 0, 3.4), record("sac", 1, 3.1), record("sac", 2, 2.9)]
    assert compare(runs)["head_to_head"]["result"] == "no difference shown at n = 3"


def test_a_failed_gate_cannot_win_or_beat_the_reference() -> None:
    runs = [record("ppo", s, 5.0, passes=(s != 1)) for s in range(3)]
    runs += [record("sac", s, 1.0) for s in range(3)]
    out = compare(runs)
    assert out["against_reference"]["ppo"] == "does not beat the reference"
    assert out["head_to_head"]["result"] != "ppo better"


def test_comparable_delivery_verdict() -> None:
    runs = [record("sac", s, 2.7) for s in range(3)]
    out = compare(runs)
    assert out["against_reference"]["sac"] == ("safer than the reference at "
                                               "comparable delivery")
    assert "head_to_head" not in out


def test_pilot_records_are_refused(tmp_path: Path) -> None:
    pilot = tmp_path / "p.json"
    pilot.write_text(json.dumps({"policy": "ppo", "summary": None, "gate": None}))
    with pytest.raises(ValueError):
        load([pilot])


def test_cli_compare_prints_a_table(tmp_path: Path, capsys) -> None:
    paths = []
    for i, (algo, d) in enumerate([("ppo", 3.1), ("sac", 2.0)]):
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps(record(algo, 0, d)))
        paths.append(str(p))
    assert main(["compare", *paths]) == 0
    text = capsys.readouterr().out
    assert "| ppo | 0 | 3.100 |" in text
    assert to_markdown(compare(load([Path(x) for x in paths]))) in text


def test_v3_rules_do_not_let_a_mean_hide_a_seed_that_never_learned() -> None:
    runs = [record("ppo", 0, 0.0), record("ppo", 1, 8.2), record("ppo", 2, 2.8)]
    assert compare(runs)["against_reference"]["ppo"] == ("safer than the reference at "
                                                        "comparable delivery")
    assert compare(runs, rules="v3")["against_reference"]["ppo"] == (
        "does not beat the reference")
    even = [record("sac", s, 2.7) for s in range(3)]
    assert compare(even, rules="v3")["against_reference"]["sac"] == (
        "safer than the reference at comparable delivery")
    with pytest.raises(ValueError):
        compare(runs, rules="v9")


def test_records_from_different_evaluation_seeds_are_refused(tmp_path: Path) -> None:
    paths = []
    for i, seed in enumerate((1000, 2600)):
        rec = record("ppo", i, 3.0)
        rec["seed"] = seed
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps(rec))
        paths.append(p)
    with pytest.raises(ValueError, match="seed"):
        load(paths)
