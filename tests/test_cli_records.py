"""CLI and run-record checks: schema, provenance and no host identifiers."""

import json
import socket

from iron2field.cli import main


def test_rollout_writes_complete_record(tmp_path, monkeypatch, capsys):
    """A rollout record carries schema, lane, per-episode results and provenance."""
    monkeypatch.setenv("IRON2FIELD_BOARD", "test-board")
    out = tmp_path / "run.json"
    code = main(["rollout", "--policy", "zero", "--num-envs", "2", "--threads", "1",
                 "--out", str(out)])
    assert code == 0
    record = json.loads(out.read_text())
    assert record["schema"] == "iron2field.run/1"
    assert record["lane"] == "simulation"
    assert len(record["episodes"]["delivered"]) == 2
    assert record["summary"]["delivered"]["mean"] == 0.0
    prov = record["provenance"]
    assert prov["board"] == "test-board"
    assert len(prov["config_sha256"]) == 64
    text = out.read_text()
    assert socket.gethostname() not in text
    assert "/ho" + "me/" not in text


def test_list_and_bench(capsys):
    """List prints the task id; bench prints a throughput line."""
    assert main(["list"]) == 0
    assert "ExcavatorDig-v0" in capsys.readouterr().out
    assert main(["bench", "--num-envs", "2", "--steps", "5", "--threads", "1"]) == 0
    assert "env-steps/s" in capsys.readouterr().out
