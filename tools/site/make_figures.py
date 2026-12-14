"""Build the project page figures from the run records in this repository.

Usage, from the repository root:

    python tools/site/make_figures.py

Writes four SVG files to ``site/figures/`` and ``site/data/numbers.json``,
the table of every number the page quotes with the record it comes from.
The script asserts that the rounded record values equal the published
``compare.md`` before it writes anything.

The guard trace (figure 4) reads ``tools/site/data/showcase_trace.json``, a
small extract of one rendered scene. To rebuild that extract from the scene
file, pass ``--scene PATH``; the extract keeps the scene's SHA-256.

Output is deterministic: no dates, random identifiers or tool metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V5 = ROOT / "reports" / "results" / "2026-12-12" / "v5"
PLANT = ROOT / "reports" / "plant" / "2026-12-11"
TRACE = ROOT / "tools" / "site" / "data" / "showcase_trace.json"
OUT_FIG = ROOT / "site" / "figures"
OUT_DATA = ROOT / "site" / "data"
REFERENCE_RECORD = "reports/baselines/2026-12-11/ExcavatorDig-v1_scripted_s1000.json"

# Palette: categorical slots 1 and 2, validated together in light mode
# (dataviz validate_palette.js). Orange is under 3:1 on white, so every
# orange mark carries a direct label and the page has a table view.
SAC = "#257de0"
PPO = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
AXIS = "#bdbdbd"
BRAKE = "#d6d6d6"
SURFACE = "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
SEEDS = (6, 7, 8)
ALGOS = ("sac", "ppo")
W = 560


def _record(algo: str, seed: int) -> dict[str, Any]:
    """Load one protocol v5 evaluation record."""
    path = V5 / f"ExcavatorDig-v3_{algo}_t{seed}_s1000.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    """Return a repository-relative path for captions and the numbers table."""
    return path.relative_to(ROOT).as_posix()


def _check_compare(records: dict[tuple[str, int], dict[str, Any]]) -> float:
    """Assert record means round to compare.md and return the reference value."""
    text = (V5 / "compare.md").read_text(encoding="utf-8")
    for (algo, seed), rec in records.items():
        row = re.search(rf"^\| {algo} \| {seed} \| ([0-9.]+) \| ([0-9.]+) %", text, re.M)
        assert row, f"{algo} seed {seed} missing from compare.md"
        assert f"{rec['summary']['delivered']['mean']:.3f}" == row.group(1), (algo, seed)
        assert f"{100 * rec['gate']['violation_episode_fraction']:.1f}" == row.group(2)
    ref = re.search(r"scripted reference \(([0-9.]+) m\^3", text)
    assert ref
    reference = json.loads((ROOT / REFERENCE_RECORD).read_text(encoding="utf-8"))
    assert f"{reference['summary']['delivered']['mean']:.3f}" == ref.group(1)
    assert "two-sided exact p = 0.10" in text
    return float(ref.group(1))


def _svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    """Wrap SVG elements in a standalone, accessible document."""
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" font-family="{FONT}">',
        f"<title>{title}</title>",
        f"<desc>{desc}</desc>",
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        *body,
        "</svg>",
        "",
    ])


def _text(x: float, y: float, s: str, size: int = 14, fill: str = TEXT,
          anchor: str = "start", weight: int = 400) -> str:
    """Return one SVG text element in a text token colour."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str = GRID,
          width: float = 1, dash: str = "") -> str:
    """Return one SVG line."""
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{extra}/>')


def _dot(x: float, y: float, fill: str) -> str:
    """Return an 8 px marker with a 2 px surface ring."""
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" '
            f'stroke="{SURFACE}" stroke-width="2"/>')


def _polyline(points: list[tuple[float, float]], stroke: str, width: float = 2) -> str:
    """Return a round-joined polyline."""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{pts}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')


def learning_curves(records: dict[tuple[str, int], dict[str, Any]]) -> str:
    """Figure 2: validation delivery against env steps, one panel per algorithm."""
    left, right, ph, gap, top = 52, 100, 190, 84, 44
    height = top + 2 * ph + gap + 52
    x_max, y_max = 400.0, 9.0
    pw = W - left - right
    body: list[str] = []

    def sx(steps: float) -> float:
        return left + pw * steps / 1e6 / x_max

    for k, algo in enumerate(ALGOS):
        y0 = top + k * (ph + gap)
        colour = SAC if algo == "sac" else PPO
        name = "SAC plus guard" if algo == "sac" else "PPO plus guard"

        def sy(v: float, y0: float = y0) -> float:
            return y0 + ph * (1 - v / y_max)

        body.append(f'<rect x="{left - 30}" y="{y0 - 26}" width="12" height="3" '
                    f'fill="{colour}" rx="1.5"/>')
        body.append(_text(left - 14, y0 - 20, name, 15, TEXT, weight=600))
        for v in (0, 3, 6, 9):
            body.append(_line(left, sy(v), left + pw, sy(v)))
            body.append(_text(left - 8, sy(v) + 5, str(v), 13, TEXT_2, "end"))
        body.append(_line(left, sy(0), left + pw, sy(0), AXIS))
        for s in (0, 100, 200, 300, 400):
            body.append(_text(sx(s * 1e6), y0 + ph + 20, f"{s}M", 13, TEXT_2, "middle"))
        ends: list[tuple[float, int]] = []
        for seed in SEEDS:
            training = records[(algo, seed)]["training"]
            curve = training["validation"]["curve"]
            pts = [(sx(p["env_steps"]), sy(p["val_delivered"])) for p in curve]
            body.append(_polyline(pts, colour, 1.75))
            ends.append((curve[-1]["val_delivered"], seed))
        for seed in SEEDS:
            training = records[(algo, seed)]["training"]
            chosen = training["selection"]["env_steps"]
            point = next(p for p in training["validation"]["curve"]
                         if p["env_steps"] == chosen)
            body.append(_dot(sx(chosen), sy(point["val_delivered"]), colour))
        if algo == "sac":
            top_v = max(v for v, _ in ends)
            body.append(_text(left + pw + 8, sy(top_v) + 4, "seeds 6,", 13, TEXT))
            body.append(_text(left + pw + 8, sy(top_v) + 20, "7 and 8", 13, TEXT))
        else:
            for v, seed in ends:
                body.append(_text(left + pw + 8, sy(v) + 5, f"seed {seed}", 13, TEXT))
            ppo8 = records[("ppo", 8)]["training"]["selection"]["env_steps"]
            del ppo8
            note = ("seed 8: all gate-passing points",
                    "delivered 0, so the first (25M)",
                    "was kept. The 400M point (0.29)",
                    "failed the gate.")
            for i, line in enumerate(note):
                body.append(_text(sx(8e6), sy(8.0) + 15 * i, line, 12, TEXT_2))
    base = top + 2 * ph + gap
    body.append(_text(left + pw / 2, base + 46, "Environment steps", 13, TEXT_2, "middle"))
    body.append(f'<text transform="translate(14 {top + ph + gap / 2}) rotate(-90)" '
                f'font-size="13" fill="{TEXT_2}" text-anchor="middle">'
                f'Validation delivered, m³/episode</text>')
    body.append(_dot(W - 150, height - 14, TEXT_2))
    body.append(_text(W - 140, height - 9, "selected checkpoint", 12, TEXT_2))
    return _svg(W, height, "Validation delivery during training, protocol v5",
                "Validation delivered per episode against environment steps for SAC and "
                "PPO, training seeds 6, 7 and 8, with the selected checkpoint marked.",
                body)


def results_bars(records: dict[tuple[str, int], dict[str, Any]], reference: float) -> str:
    """Figure 3: evaluation delivery per seed, with the scripted reference line."""
    left, right, top, ph = 44, 16, 64, 250
    height = top + ph + 64
    y_max = 9.0
    pw = W - left - right
    group = pw / 3
    bar, gap = 24, 2

    def sy(v: float) -> float:
        return top + ph * (1 - v / y_max)

    body: list[str] = []
    for v in (0, 3, 6, 9):
        body.append(_line(left, sy(v), left + pw, sy(v)))
        body.append(_text(left - 8, sy(v) + 5, str(v), 13, TEXT_2, "end"))
    for i, (colour, label) in enumerate(((SAC, "SAC plus guard"), (PPO, "PPO plus guard"))):
        x = left + i * 150
        body.append(f'<rect x="{x}" y="14" width="12" height="12" rx="3" fill="{colour}"/>')
        body.append(_text(x + 18, 25, label, 14))
    body.append(_text(left, 50, "Delivered, m³/episode", 13, TEXT_2))
    for g, seed in enumerate(SEEDS):
        cx = left + group * (g + 0.5)
        for i, algo in enumerate(ALGOS):
            v = records[(algo, seed)]["summary"]["delivered"]["mean"]
            x = cx - bar - gap / 2 if i == 0 else cx + gap / 2
            colour = SAC if algo == "sac" else PPO
            h = sy(0) - sy(v)
            if h > 0:
                r = min(4.0, h)
                body.append(
                    f'<path d="M{x:.1f},{sy(0):.1f} V{sy(v) + r:.1f} '
                    f'Q{x:.1f},{sy(v):.1f} {x + r:.1f},{sy(v):.1f} H{x + bar - r:.1f} '
                    f'Q{x + bar:.1f},{sy(v):.1f} {x + bar:.1f},{sy(v) + r:.1f} '
                    f'V{sy(0):.1f} Z" fill="{colour}"/>')
            body.append(_text(x + bar / 2, sy(v) - 6, f"{v:.2f}", 12, TEXT, "middle"))
        body.append(_text(cx, sy(0) + 22, f"seed {seed}", 13, TEXT_2, "middle"))
    body.append(_line(left, sy(0), left + pw, sy(0), AXIS))
    ry = sy(reference)
    body.append(_line(left, ry, left + pw, ry, TEXT, 1.5, "5 4"))
    mid = left + group
    body.append(_text(mid, ry - 24, "scripted", 12, TEXT, "middle"))
    body.append(_text(mid, ry - 9, f"reference, {reference:.3f}", 12, TEXT, "middle"))
    body.append(_text(left + group * 2.5, sy(0) + 42, "PPO seed 8 delivered 0.000",
                      12, TEXT_2, "middle"))
    return _svg(W, height, "Delivered material per episode, protocol v5 evaluation",
                f"Mean delivered cubic metres per episode for SAC and PPO with the whole-arm "
                f"guard, training seeds 6, 7 and 8, evaluation seed 1000, against the "
                f"scripted reference of {reference:.3f}.", body)


def guard_episode(trace: dict[str, Any]) -> str:
    """Figure 4: arm clearance over one episode, braking steps shaded, with a zoom."""
    dt = trace["dt"]
    clearance = trace["clearance"]
    braked = set(trace["guard_braked_steps"])
    margin = trace["guard_margin_m"]
    n = len(clearance)
    left, right = 52, 16
    pw = W - left - right
    t1, h1 = 30, 150
    t2, h2 = t1 + h1 + 78, 190
    height = t2 + h2 + 50
    z0, z1, zy = 45.0, 60.0, 1.5
    body: list[str] = []

    def panel(top: int, h: int, x0: float, x1: float, y_max: float,
              yticks: tuple[float, ...], xticks: tuple[float, ...]) -> None:
        def sx(t: float) -> float:
            return left + pw * (t - x0) / (x1 - x0)

        def sy(v: float) -> float:
            return top + h * (1 - v / y_max)

        clip = f"clip{top}"
        body.append(f'<clipPath id="{clip}"><rect x="{left}" y="{top}" width="{pw}" '
                    f'height="{h}"/></clipPath>')

        for i in sorted(braked):
            t = i * dt
            if x0 <= t <= x1:
                w = max(sx(t + dt) - sx(t), 1.5)
                body.append(f'<rect x="{sx(t):.1f}" y="{top}" width="{w:.1f}" '
                            f'height="{h}" fill="{BRAKE}"/>')
        for v in yticks:
            body.append(_line(left, sy(v), left + pw, sy(v)))
            body.append(_text(left - 8, sy(v) + 5, f"{v:g}", 13, TEXT_2, "end"))
        for t in xticks:
            body.append(_text(sx(t), top + h + 20, f"{t:g} s", 13, TEXT_2, "middle"))
        body.append(_line(left, sy(margin), left + pw, sy(margin), TEXT_2, 1, "4 3"))
        body.append(_line(left, sy(0), left + pw, sy(0), TEXT, 1.5))
        pts = [(sx(i * dt), sy(c)) for i, c in enumerate(clearance) if x0 <= i * dt <= x1]
        body.append(f'<g clip-path="url(#{clip})">{_polyline(pts, SAC, 2)}</g>')

    panel(t1, h1, 0.0, n * dt, 4.5, (0, 2, 4), (0, 15, 30, 45, 60))
    zx0 = left + pw * z0 / (n * dt)
    body.append(f'<rect x="{zx0:.1f}" y="{t1}" width="{left + pw - zx0:.1f}" height="{h1}" '
                f'fill="none" stroke="{TEXT_2}" stroke-width="1"/>')
    body.append(_text(left, t1 - 12, "Whole episode", 14, TEXT, weight=600))
    body.append(_text(left + pw, t1 - 12, "box: zoom below", 12, TEXT_2, "end"))
    panel(t2, h2, z0, z1, zy, (0, 0.5, 1, 1.5), (45, 50, 55, 60))
    body.append(_text(left, t2 - 12, "Last 15 s, 0 to 1.5 m", 14, TEXT, weight=600))

    def zx(t: float) -> float:
        return left + pw * (t - z0) / (z1 - z0)

    def zyv(v: float) -> float:
        return t2 + h2 * (1 - v / zy)

    body.append(_text(left + 6, zyv(0) - 5, "zone edge, 0 m", 12, TEXT))
    body.append(_text(left + 6, zyv(margin) - 6, f"guard margin, {margin:g} m", 12, TEXT_2))
    lo = trace["min_clearance_step"]
    lt, lv = lo * dt, clearance[lo]
    body.append(_dot(zx(lt), zyv(lv), SAC))
    lx, ly = zx(56.8), zyv(0.62)
    body.append(_line(lx + 4, ly + 2, zx(lt) - 5, zyv(lv) - 4, TEXT_2, 1))
    body.append(_text(lx, ly - 2, f"minimum {lv:.3f} m", 12, TEXT, "end"))
    body.append(_text(lx, ly + 14, f"at step {lo}", 12, TEXT_2, "end"))
    first = min(braked) * dt
    del first
    body.append(f'<rect x="{left + pw - 102}" y="{t2 - 24}" width="12" height="12" '
                f'rx="2" fill="{BRAKE}"/>')
    body.append(_text(left + pw, t2 - 13, "guard braking", 12, TEXT_2, "end"))
    body.append(f'<text transform="translate(14 {(t1 + t2 + h2) / 2}) rotate(-90)" '
                f'font-size="13" fill="{TEXT_2}" text-anchor="middle">'
                f'Arm clearance to zone edge, m</text>')
    body.append(_text(left + pw / 2, height - 10, "Episode time", 13, TEXT_2, "middle"))
    return _svg(W, height, "Arm clearance to the exclusion zone in one episode",
                "Nearest arm link distance to the zone edge over a 60 second episode, "
                "guard braking steps shaded, with a zoom on the last 15 seconds.", body)


def _box(x: float, y: float, w: float, h: float, title: str, lines: list[str],
         stroke: str = AXIS, fill: str = SURFACE) -> list[str]:
    """Return a rounded diagram box with a bold title and small lines."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="1.5"/>',
           _text(x + w / 2, y + 26, title, 15, TEXT, "middle", 600)]
    for i, s in enumerate(lines):
        out.append(_text(x + w / 2, y + 48 + 18 * i, s, 12.5, TEXT_2, "middle"))
    return out


def _arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> list[str]:
    """Return a straight arrow with an optional label above its middle."""
    out = [_line(x1, y1, x2, y2, TEXT_2, 1.5),
           f'<path d="M{x2:.1f},{y2:.1f} l-8,-4.5 v9 z" fill="{TEXT_2}" '
           f'transform="rotate({0 if y1 == y2 else 90} {x2:.1f} {y2:.1f})"/>']
    if label:
        if y1 == y2:
            out.append(_text((x1 + x2) / 2, y1 - 8, label, 12, TEXT_2, "middle"))
        else:
            out.append(_text(x1 + 8, (y1 + y2) / 2 + 4, label, 12, TEXT_2))
    return out


def method_diagram() -> str:
    """Figure 1: controller, guard, valves and hydraulics, machine and person zone."""
    width, height = 560, 560
    body: list[str] = []
    cx, bw = 280, 300
    x = cx - bw / 2
    body += _box(x, 20, bw, 76, "Controller", ["SAC, PPO or the scripted cycle",
                                               "reads the observation"])
    body += _arrow(cx, 96, cx, 132, "valve command")
    body += _box(x, 132, bw, 112, "Runtime guard", [
        "simulates one step of the command,",
        "then braking, with the plant model",
        "accepts it if the whole arm stays",
        "outside the zone plus a margin"], stroke=TEXT, fill="#f7f7f7")
    body += _arrow(cx, 244, cx, 280, "command or brake")
    body += _box(x, 280, bw, 76, "Valves and hydraulics", ["spool lag, deadband,",
                                                          "delay line, cylinders"])
    body += _arrow(cx, 356, cx, 392, "cylinder motion")
    body += _box(x, 392, bw, 76, "Machine", ["boom, stick, bucket and swing",
                                             "soil fill and spill"])
    body.append(f'<path d="M{x + bw:.1f},430 H{width - 22} V58 H{x + bw + 8:.1f}" '
                f'fill="none" stroke="{TEXT_2}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    body.append(f'<path d="M{x + bw:.1f},58 l8,-4.5 v9 z" fill="{TEXT_2}"/>')
    body.append(f'<text transform="translate({width - 10} 244) rotate(90)" font-size="12" '
                f'fill="{TEXT_2}" text-anchor="middle">observation</text>')
    body.append(f'<path d="M{x:.1f},188 H40 V506 H{cx - 70}" fill="none" '
                f'stroke="{TEXT_2}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    body.append(f'<path d="M{x:.1f},188 l-8,-4.5 v9 z" fill="{TEXT_2}"/>')
    body.append(f'<text transform="translate(28 347) rotate(-90)" font-size="12" '
                f'fill="{TEXT_2}" text-anchor="middle">person position and zone</text>')
    body.append(f'<circle cx="{cx}" cy="512" r="34" fill="none" stroke="{TEXT}" '
                f'stroke-width="1.5" stroke-dasharray="3 3"/>')
    body.append(f'<circle cx="{cx}" cy="500" r="5" fill="{TEXT}"/>')
    body.append(f'<path d="M{cx},506 v16 M{cx - 7},512 h14 M{cx},522 l-6,9 M{cx},522 l6,9" '
                f'stroke="{TEXT}" stroke-width="1.6" fill="none"/>')
    body.append(_text(cx + 44, 508, "person, 2.5 m exclusion zone", 13, TEXT))
    body.append(_text(cx + 44, 526, "present in about half the episodes", 12, TEXT_2))
    return _svg(width, height, "How a command reaches the machine",
                "A controller proposes a valve command, a runtime guard checks it with the "
                "plant model against the person's exclusion zone, and the accepted command "
                "or a brake goes to the valves, hydraulics and machine.", body)


def build_trace(scene_path: Path) -> None:
    """Write the small figure 4 extract from a rendered scene file."""
    raw = scene_path.read_bytes()
    scene = json.loads(raw)
    clearance = [round(float(c), 4) for c in scene["clearance"]]
    braked = [i for i, b in enumerate(scene["guard_braked"]) if b]
    low = min(range(len(clearance)), key=lambda i: scene["clearance"][i])
    extract = {
        "schema": "iron2field.site_trace/1",
        "note": "Extract of one rendered scene for the project page figure.",
        "source_scene": scene_path.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "board": "rtx-5090-workstation",
        "task_id": scene["task_id"],
        "policy": scene["policy"],
        "seed": scene["seed"],
        "seed_kind": "development",
        "env_index": scene["env_index"],
        "dt": scene["dt"],
        "exclusion_radius_m": scene["task"]["exclusion_radius"],
        "guard_margin_m": 0.17,
        "delivered_sum_m3": round(sum(scene["delivered"]), 4),
        "violation_steps": int(sum(bool(v) for v in scene["violation"])),
        "guard_braked_steps": braked,
        "min_clearance_step": low,
        "clearance": clearance,
    }
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    TRACE.write_text(json.dumps(extract, separators=(",", ":")) + "\n", encoding="utf-8")


def _cycle_minima(trace: dict[str, Any]) -> str:
    """Return the count and range of clearance dips under 1 m before the first brake."""
    c = trace["clearance"]
    first = min(trace["guard_braked_steps"])
    lows = [c[i] for i in range(1, first - 1) if c[i] < c[i - 1] and c[i] <= c[i + 1] and c[i] < 1]
    return f"{len(lows)} dips, {min(lows):.2f} to {max(lows):.2f}"


def _grep(path: Path, pattern: str) -> str:
    """Return the first group of a pattern in a text file, failing if absent."""
    found = re.search(pattern, path.read_text(encoding="utf-8"))
    assert found, (path, pattern)
    return found.group(1)


def numbers(records: dict[tuple[str, int], dict[str, Any]], reference: float,
            trace: dict[str, Any]) -> list[dict[str, str]]:
    """Return every number the page quotes, with where it appears and its source."""
    rows: list[dict[str, str]] = []

    def add(name: str, value: str, where: str, source: str) -> None:
        rows.append({"name": name, "value": value, "where": where, "source": source})

    cmp_path = _rel(V5 / "compare.md")
    protocol = ROOT / "docs" / "experiments" / "ppo_vs_sac_v5.md"
    src_proto = _rel(protocol)
    sac = [records[("sac", s)]["summary"]["delivered"]["mean"] for s in SEEDS]
    for algo in ALGOS:
        for seed in SEEDS:
            rec = records[(algo, seed)]
            src = _rel(V5 / f"ExcavatorDig-v3_{algo}_t{seed}_s1000.json")
            add(f"{algo} seed {seed} delivered, m3/episode",
                f"{rec['summary']['delivered']['mean']:.3f}",
                "abstract, results table, figure 3 (2 decimals), teaser and operators "
                "(SAC range)", f"{src}; {cmp_path}")
            add(f"{algo} seed {seed} episodes with the arm in the zone",
                f"{100 * rec['gate']['violation_episode_fraction']:.1f} %",
                "results table, teaser", src)
            add(f"{algo} seed {seed} guard braking, steps/episode",
                f"{rec['summary']['guard_steps']['mean']:.1f}", "results table, operators",
                src)
            add(f"{algo} seed {seed} gate", "passes" if rec["gate"]["passes"] else "fails",
                "results table note", src)
            add(f"{algo} seed {seed} selected checkpoint, env steps",
                str(rec["training"]["selection"]["env_steps"]), "figure 2, PPO callout", src)
            add(f"{algo} seed {seed} evaluation episodes", str(rec["num_envs"]),
                "teaser, figure 3 caption, results table note", src)
            add(f"{algo} seed {seed} training envs", str(rec["training"]["num_envs"]),
                "abstract (4,096 machines)", src)
            add(f"{algo} seed {seed} training wall time, h",
                f"{rec['training']['wall_seconds'] / 3600:.2f}", "reproduce (3.3 to 3.5 h)",
                src)
    ppo8 = records[("ppo", 8)]["training"]["validation"]["curve"][-1]
    add("ppo seed 8 last validation point, m3 (gate)",
        f"{ppo8['val_delivered']:.2f} at {ppo8['env_steps']} ({ppo8['val_gate_passes']})",
        "PPO callout, figure 2", _rel(V5 / "ExcavatorDig-v3_ppo_t8_s1000.json"))
    add("scripted reference, m3/episode", f"{reference:.3f}",
        "teaser, abstract, results, operators, figure 3", f"{REFERENCE_RECORD}; {cmp_path}")
    add("SAC delivery over the reference", f"{min(sac) / reference:.2f} to "
        f"{max(sac) / reference:.2f} times", "results (2.8 to 2.9 times), hero (almost three)",
        f"{cmp_path}; {src_proto}")
    add("SAC over PPO, two-sided exact p", "0.10", "results, limitations", cmp_path)
    add("guarded evaluation episodes, SAC / all six",
        f"{sum(records[('sac', s)]['num_envs'] for s in SEEDS)} / "
        f"{sum(r['num_envs'] for r in records.values())}", "hero, teaser, operators",
        cmp_path)
    add("training budget, env steps", _grep(protocol, r"--env-steps (\d+)"),
        "method (400 million), figure 2", src_proto)
    add("validation every, env steps", _grep(protocol, r"--validate-every (\d+)"),
        "method (25 million)", src_proto)
    add("validation episodes per point", _grep(protocol, r"--val-envs (\d+)"),
        "figure 2 caption", src_proto)
    add("protocol number in the study", _grep(protocol, r"This is the (\w+) protocol"),
        "method", src_proto)
    unguarded = []
    for seed in SEEDS:
        path = V5 / f"ExcavatorDig-v3_sac_t{seed}_unguarded_s1000.json"
        eps = json.loads(path.read_text(encoding="utf-8"))["episodes"]["arm_violation_steps"]
        unguarded.append(100 * (1 - sum(v > 0 for v in eps) / len(eps)))
    add("SAC unguarded, episodes with the arm clear (decides nothing)",
        f"{min(unguarded):.1f} to {max(unguarded):.1f} %", "limitations",
        _rel(V5 / "ExcavatorDig-v3_sac_t<seed>_unguarded_s1000.json") + "; " +
        _rel(V5 / "README.md"))
    dig = ROOT / "src" / "iron2field" / "tasks" / "dig.py"
    add("person present probability", _grep(dig, r"person_probability: float = ([0-9.]+)"),
        "abstract, figure 1 (about half)", _rel(dig))

    plant = json.loads((PLANT / "plant_sweep_s2600.json").read_text(encoding="utf-8"))
    robust = json.loads((PLANT / "plant_sweep_robust_s2600.json").read_text(encoding="utf-8"))
    readme = PLANT / "README.md"
    true_rows = [r for r in plant["rows"] if r["guard_model"] == "plant"]
    nom_rows = [r for r in plant["rows"] if r["guard_model"] == "nominal"]
    src_p = _rel(PLANT / "plant_sweep_s2600.json")
    src_r = _rel(PLANT / "plant_sweep_robust_s2600.json")
    cost = max(abs(r["delivered_mean"] - r["delivered_true_plant_guard"]) for r in robust["rows"])
    lat = sorted({int(r["perturbation"].split("=")[1]) for r in plant["rows"]
                  if r["perturbation"].startswith("latency")})
    add("perturbations swept", ", ".join(sorted({r["perturbation"] for r in plant["rows"]})),
        "robustness", src_p)
    add("command delay, ms", f"{lat[0] * 1000 * trace['dt']:.0f} to "
        f"{lat[-1] * 1000 * trace['dt']:.0f}", "robustness", src_p)
    add("episodes per row", str(sorted({r["episodes"] for r in plant["rows"]})[0]),
        "robustness", src_p)
    add("true-plant guard rows / rows with a violation",
        f"{len(true_rows)} / {sum(r['arm_violation_episodes'] > 0 for r in true_rows)}",
        "robustness table", src_p)
    add("nominal-plant guard rows / rows with a violation",
        f"{len(nom_rows)} / {sum(r['arm_violation_episodes'] > 0 for r in nom_rows)}",
        "robustness table", src_p)
    add("nominal-plant worst row, violation episodes",
        str(max(r["arm_violation_episodes"] for r in nom_rows)), "robustness table", src_p)
    add("worst-case guard rows / rows with a violation",
        f"{len(robust['rows'])} / "
        f"{sum(r['arm_violation_episodes'] > 0 for r in robust['rows'])}",
        "robustness table and text", src_r)
    add("worst-case guard models and bounds",
        f"{robust['rows'][0]['guard_models']} models, spool x{robust['guard_bounds']['tau']:g}, "
        f"delay {robust['guard_bounds']['latency_steps']:g} steps", "robustness", src_r)
    add("worst-case guard smallest clearance, m",
        f"{min(r['min_arm_clearance'] for r in robust['rows']):.3f}", "robustness table",
        src_r)
    add("worst-case guard largest delivery change, m3", f"{cost:.3f}",
        "robustness table (within 0.04)", src_r)
    add("first worst-case run, smallest kept margin, m",
        _grep(readme, r"kept only ([0-9.]+) m of the 0\.17 m margin"), "robustness",
        _rel(readme))
    add("guard margin, m", _grep(readme, r"guard margin ([0-9.]+ m plus [0-9.]+ m) sampling"),
        "method (0.17 m = 0.1 m plus allowance), figure 4", _rel(readme))

    tsrc = _rel(TRACE) + f" (scene sha256 {trace['source_sha256'][:12]})"
    brakes = trace["guard_braked_steps"]
    dt = trace["dt"]
    add("step length, s / steps per episode / episode, s",
        f"{dt} / {len(trace['clearance'])} / {dt * len(trace['clearance']):g}",
        "abstract, method, figure 4", tsrc)
    add("exclusion radius, m", f"{trace['exclusion_radius_m']}", "abstract, figure 1", tsrc)
    add("showcase delivered sum, m3", f"{trace['delivered_sum_m3']:.2f}", "one episode", tsrc)
    add("showcase braking steps", ", ".join(map(str, brakes)), "one episode, figure 4", tsrc)
    add("showcase braking times, s", f"{brakes[0] * dt:.2f} and {brakes[-3] * dt:.2f}",
        "one episode (about 51 s and 58 s)", tsrc)
    add("showcase minimum clearance, m (step)",
        f"{trace['clearance'][trace['min_clearance_step']]:.3f} "
        f"({trace['min_clearance_step']})", "one episode, figure 4", tsrc)
    add("showcase violation steps", str(trace["violation_steps"]), "one episode", tsrc)
    add("showcase cycle minima before the first brake, m", _cycle_minima(trace),
        "one episode", tsrc)
    return rows


def main() -> None:
    """Check the records, then write the figures and the numbers table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, help="rebuild the figure 4 extract from a scene")
    args = parser.parse_args()
    if args.scene:
        build_trace(args.scene)
    records = {(a, s): _record(a, s) for a in ALGOS for s in SEEDS}
    reference = _check_compare(records)
    trace = json.loads(TRACE.read_text(encoding="utf-8"))
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    figures = {
        "learning_curves.svg": learning_curves(records),
        "results.svg": results_bars(records, reference),
        "guard_episode.svg": guard_episode(trace),
        "method.svg": method_diagram(),
    }
    for name, svg in figures.items():
        (OUT_FIG / name).write_text(svg, encoding="utf-8")
    table = numbers(records, reference, trace)
    (OUT_DATA / "numbers.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    for row in table:
        print(f"{row['value']:>34}  {row['name']}  |{row['where']}|  [{row['source']}]")


if __name__ == "__main__":
    main()
