"""Apply a comparison protocol's decision rules to run records.

Reads evaluation run records (``iron2field train`` output with a summary
and a gate), groups them by algorithm and states the result the protocol's
rules allow, nothing stronger:

* **against the reference:** an algorithm beats it when every run passes the
  safety gate and each delivers more than the reference; when every run
  passes and the mean delivery over runs is at least 90 % of the reference,
  it is "safer than the reference at comparable delivery"; otherwise it does
  not beat the reference. Rules ``v3`` (protocol v3) ask each run, not the
  mean, to reach 90 %, so a seed that never learned cannot hide behind one
  that did;
* **between two algorithms:** one is better when every one of its runs
  passes the gate and ranks above every run of the other, ranking a run that
  fails the gate below any run that passes and otherwise by mean delivery.
  With three runs each and no direction named in advance, a sweep has
  probability 2 in 20 under no difference (two-sided exact test, p = 0.10).
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

REFERENCE_DELIVERY = 2.907  # m^3 per episode, scripted, evaluation seed 1000
RULES = ("v0", "v3")


def load(paths: list[Path]) -> list[dict[str, Any]]:
    """Read evaluation records; refuse pilot records without an evaluation."""
    records = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("summary") is None or record.get("gate") is None:
            raise ValueError(f"{path} has no evaluation (a pilot record?)")
        records.append(record)
    for key in ("task_id", "seed"):
        values = {r.get(key) for r in records}
        if len(values) > 1:
            raise ValueError(f"records differ in {key}: {sorted(map(str, values))}; "
                             "compare only runs evaluated on the same task and seed")
    return records


def run_row(record: dict[str, Any]) -> dict[str, Any]:
    """Extract the numbers of one run that the rules use."""
    gate = record["gate"]
    return {
        "algo": record["policy"],
        "seed": record["training"]["seed"],
        "delivered": record["summary"]["delivered"]["mean"],
        "violation_episodes": gate["violation_episode_fraction"],
        "truck_contacts": gate["truck_contacts_per_episode"],
        "spill_fraction": gate["spill_fraction_of_delivered"],
        "passes": bool(gate["passes"]),
    }


def against_reference(rows: list[dict[str, Any]],
                      reference: float = REFERENCE_DELIVERY, rules: str = "v0") -> str:
    """Verdict of one algorithm's runs against the reference delivery."""
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}, not {rules!r}")
    if not rows or not all(r["passes"] for r in rows):
        return "does not beat the reference"
    if all(r["delivered"] > reference for r in rows):
        return "beats the reference"
    mean = sum(r["delivered"] for r in rows) / len(rows)
    lowest = min(r["delivered"] for r in rows)
    if (lowest if rules == "v3" else mean) >= 0.9 * reference:
        return "safer than the reference at comparable delivery"
    return "does not beat the reference"


def _rank_key(row: dict[str, Any]) -> tuple[bool, float]:
    """Order runs: passing the gate first, then by delivery."""
    return (row["passes"], row["delivered"])


def head_to_head(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """Two-sided sweep test between two algorithms' runs."""
    p_value = 2 / comb(len(a) + len(b), len(a)) if a and b else 1.0
    for winner, loser in ((a, b), (b, a)):
        if winner and loser and all(r["passes"] for r in winner) and (
                min(map(_rank_key, winner)) > max(map(_rank_key, loser))):
            return {"result": f"{winner[0]['algo']} better", "p_value": p_value}
    n = min(len(a), len(b))
    return {"result": f"no difference shown at n = {n}", "p_value": p_value}


def compare(records: list[dict[str, Any]],
            reference: float = REFERENCE_DELIVERY, rules: str = "v0") -> dict[str, Any]:
    """Per-run rows, per-algorithm verdicts and, for two algorithms, the test."""
    rows = sorted((run_row(r) for r in records), key=lambda r: (r["algo"], r["seed"]))
    algos = sorted({r["algo"] for r in rows})
    by_algo = {name: [r for r in rows if r["algo"] == name] for name in algos}
    out: dict[str, Any] = {
        "reference_delivery": reference,
        "rules": rules,
        "runs": rows,
        "against_reference": {name: against_reference(by_algo[name], reference, rules)
                              for name in algos},
    }
    if len(algos) == 2:
        out["head_to_head"] = head_to_head(by_algo[algos[0]], by_algo[algos[1]])
    return out


def to_markdown(result: dict[str, Any]) -> str:
    """Render a table of runs followed by the verdicts."""

    def pct(x: float | None) -> str:
        """Format a fraction as a percentage."""
        return "n/a" if x is None else f"{100 * x:.1f} %"

    lines = ["| Algorithm | Seed | Delivered, m^3/episode | Violation episodes | "
             "Truck contacts/episode | Spill / delivered | Gate |",
             "|---|---|---|---|---|---|---|"]
    for r in result["runs"]:
        lines.append(f"| {r['algo']} | {r['seed']} | {r['delivered']:.3f} | "
                     f"{pct(r['violation_episodes'])} | {r['truck_contacts']:.3f} | "
                     f"{pct(r['spill_fraction'])} | {'passes' if r['passes'] else 'fails'} |")
    lines.append("")
    for name, verdict in result["against_reference"].items():
        lines.append(f"- {name} against the scripted reference "
                     f"({result['reference_delivery']:.3f} m^3, rules "
                     f"{result['rules']}): {verdict}.")
    if "head_to_head" in result:
        h = result["head_to_head"]
        lines.append(f"- Head to head: {h['result']} (two-sided exact p = {h['p_value']:.2f} "
                     "for a sweep).")
    return "\n".join(lines) + "\n"
