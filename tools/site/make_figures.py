"""Build the project page figures from the run records in this repository.

Usage, from the repository root:

    python tools/site/make_figures.py

Writes four figures to ``site/figures/`` and ``site/data/numbers.json``, the
table of every number the page quotes with the record it comes from. The
script asserts that the rounded record values equal the published
``compare.md`` before it writes anything.

Each figure is written in four static-colour variants, so it renders the same
in a browser, on github.com and in print:

* ``NAME.svg``: light theme, wide (720 units). The README uses these.
* ``NAME-dark.svg``: dark theme, wide.
* ``NAME-m.svg`` and ``NAME-m-dark.svg``: narrow (340 units) for phones,
  with text at 13 units or more so it reads at 11 px or more on a 390 px
  screen.

The colours are the owner's site theme. Series slots 1 and 2 (SAC, PPO) were
checked with the dataviz palette validator: the light pair as the theme has
it, the dark pair stepped down into the dark lightness band.

The guard trace (figure 4) reads ``tools/site/data/showcase_trace.json``, a
small extract of one rendered scene. To rebuild that extract from the scene
file, pass ``--scene PATH``; the extract keeps the scene's SHA-256. Figure 4
also marks the five replay stills shown on the page (``STILLS``).

Output is deterministic: no dates, random identifiers or tool metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V5 = ROOT / "reports" / "results" / "2026-12-12" / "v5"
PLANT = ROOT / "reports" / "plant" / "2026-12-11"
TRACE = ROOT / "tools" / "site" / "data" / "showcase_trace.json"
OUT_FIG = ROOT / "site" / "figures"
OUT_DATA = ROOT / "site" / "data"
REFERENCE_RECORD = "reports/baselines/2026-12-11/ExcavatorDig-v1_scripted_s1000.json"

SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace"
SEEDS = (6, 7, 8)
ALGOS = ("sac", "ppo")
WIDE, NARROW = 720, 340
MIN_FONT = 13

# Replay stills of the showcase episode, numbered on the page and in figure 4.
STILLS = (
    (100, "dumping into the truck"),
    (300, "the bucket digs in the trench"),
    (600, "swinging between the trench and the truck"),
    (1015, "the guard brakes, zone ring red"),
    (1157, "the second brake"),
)


@dataclass(frozen=True)
class Theme:
    """Static colours of one site theme, copied from its CSS tokens."""

    suffix: str
    sac: str
    ppo: str
    text: str
    text_2: str
    grid: str
    axis: str
    brake: str
    surface: str
    panel: str
    guard: str


LIGHT = Theme("", sac="#1f6fd1", ppo="#c2560c", text="#1a1c1e", text_2="#5d6459",
              grid="#e6e8e2", axis="#b4b9ad", brake="#f4cfcb", surface="#ffffff",
              panel="#f6f7f3", guard="#4d7c0f")
DARK = Theme("-dark", sac="#4a9be6", ppo="#e47b38", text="#eef1e8", text_2="#a3aa9c",
             grid="#2c2f31", axis="#555b5d", brake="#4f2624", surface="#181b1d",
             panel="#202224", guard="#b7f34a")


class Fig:
    """Collects SVG elements for one theme and width."""

    def __init__(self, th: Theme, width: int) -> None:
        """Start an empty figure of one theme and width."""
        self.th = th
        self.w = width
        self.wide = width == WIDE
        self.body: list[str] = []

    def add(self, *items: str) -> None:
        """Append raw SVG elements."""
        self.body.extend(items)

    def text(self, x: float, y: float, s: str, size: float = 14, fill: str = "",
             anchor: str = "start", weight: int = 400, mono: bool = False) -> None:
        """One text element in a text token colour, never under MIN_FONT."""
        assert size >= MIN_FONT, (s, size)
        family = f' font-family="{MONO}"' if mono else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" '
                 f'fill="{fill or self.th.text}" text-anchor="{anchor}" '
                 f'font-weight="{weight}"{family}>{s}</text>')

    def vtext(self, x: float, y: float, s: str, angle: int = -90, size: float = 13) -> None:
        """One rotated axis label."""
        self.add(f'<text transform="translate({x:.1f} {y:.1f}) rotate({angle})" '
                 f'font-size="{size:g}" fill="{self.th.text_2}" '
                 f'text-anchor="middle">{s}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = "",
             width: float = 1, dash: str = "") -> None:
        """Append one straight line."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke or self.th.grid}" stroke-width="{width}"{extra}/>')

    def dot(self, x: float, y: float, fill: str) -> None:
        """Append a 9 px marker with a 2 px surface ring."""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" '
                 f'stroke="{self.th.surface}" stroke-width="2"/>')

    def polyline(self, points: list[tuple[float, float]], stroke: str,
                 width: float = 2) -> str:
        """Return a round-joined polyline."""
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        return (f'<polyline points="{pts}" fill="none" stroke="{stroke}" '
                f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def badge(self, x: float, y: float, n: int) -> None:
        """Append a numbered still marker, as on the page's filmstrip."""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{self.th.text}"/>')
        self.add(f'<text x="{x:.1f}" y="{y + 4.5:.1f}" font-size="13" fill="{self.th.surface}" '
                 f'text-anchor="middle" font-weight="700" font-family="{MONO}">{n}</text>')

    def svg(self, height: float, title: str, desc: str) -> str:
        """Wrap the elements in a standalone, accessible document."""
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {height:g}" '
            f'width="{self.w}" height="{height:g}" role="img" font-family="{SANS}">',
            f"<title>{title}</title>",
            f"<desc>{desc}</desc>",
            f'<rect width="{self.w}" height="{height:g}" fill="{self.th.surface}"/>',
            *self.body,
            "</svg>",
            "",
        ])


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


def learning_curves(records: dict[tuple[str, int], dict[str, Any]], f: Fig) -> str:
    """Figure 2: validation delivery against env steps, one panel per algorithm."""
    th = f.th
    left, right = 54, (104 if f.wide else 70)
    ph, gap, top = (210 if f.wide else 180), 92, 48
    height = top + 2 * ph + gap + (58 if f.wide else 160)
    x_max, y_max = 400.0, 9.0
    pw = f.w - left - right

    def sx(steps: float) -> float:
        return left + pw * steps / 1e6 / x_max

    for k, algo in enumerate(ALGOS):
        y0 = top + k * (ph + gap)
        colour = th.sac if algo == "sac" else th.ppo
        name = "SAC plus guard" if algo == "sac" else "PPO plus guard"

        def sy(v: float, y0: float = y0) -> float:
            return y0 + ph * (1 - v / y_max)

        f.add(f'<rect x="{left - 38}" y="{y0 - 27}" width="14" height="4" '
              f'fill="{colour}" rx="2"/>')
        f.text(left - 18, y0 - 20, name, 16, weight=600)
        for v in (0, 3, 6, 9):
            f.line(left, sy(v), left + pw, sy(v))
            f.text(left - 8, sy(v) + 5, str(v), 13, th.text_2, "end", mono=True)
        f.line(left, sy(0), left + pw, sy(0), th.axis)
        for s in (0, 100, 200, 300, 400):
            f.text(sx(s * 1e6), y0 + ph + 21, f"{s}M", 13, th.text_2, "middle", mono=True)
        ends: list[tuple[float, int]] = []
        for seed in SEEDS:
            curve = records[(algo, seed)]["training"]["validation"]["curve"]
            pts = [(sx(p["env_steps"]), sy(p["val_delivered"])) for p in curve]
            f.add(f.polyline(pts, colour, 2))
            ends.append((curve[-1]["val_delivered"], seed))
        for seed in SEEDS:
            training = records[(algo, seed)]["training"]
            chosen = training["selection"]["env_steps"]
            point = next(p for p in training["validation"]["curve"]
                         if p["env_steps"] == chosen)
            f.dot(sx(chosen), sy(point["val_delivered"]), colour)
        if algo == "sac":
            top_v = max(v for v, _ in ends)
            f.text(left + pw + 10, sy(top_v) + 2, "seeds 6,", 13)
            f.text(left + pw + 10, sy(top_v) + 19, "7 and 8", 13)
        else:
            for v, seed in ends:
                f.text(left + pw + 10, sy(v) + 5, f"seed {seed}", 13)
            if f.wide:
                note = ("seed 8: all gate-passing points delivered 0,",
                        "so the first (25M) was kept. The 400M",
                        "point (0.29) failed the gate.")
                nx, ny = sx(8e6), sy(8.4)
            else:
                note = ("PPO seed 8: every gate-passing point",
                        "delivered 0, so the first (25M) was",
                        "kept. The 400M point (0.29) failed",
                        "the gate.")
                nx, ny = 16, y0 + ph + 76
            for i, row in enumerate(note):
                f.text(nx, ny + 17 * i, row, 13, th.text_2)
    base = top + 2 * ph + gap
    f.text(left + pw / 2, base + 46, "Environment steps", 13, th.text_2, "middle")
    f.vtext(15, top + ph + gap / 2, "Validation delivered, m³/episode")
    kx = f.w - 172 if f.wide else 20
    f.dot(kx, height - 15, th.text_2)
    f.text(kx + 10, height - 10, "selected checkpoint", 13, th.text_2)
    return f.svg(height, "Validation delivery during training, protocol v5",
                 "Validation delivered per episode against environment steps for SAC and "
                 "PPO, training seeds 6, 7 and 8, with the selected checkpoint marked.")


def results_bars(records: dict[tuple[str, int], dict[str, Any]], reference: float,
                 f: Fig) -> str:
    """Figure 3: evaluation delivery per seed, with the scripted reference line."""
    th = f.th
    left, right = 46, 16
    top = 92 if f.wide else 116
    ph = 280 if f.wide else 250
    height = top + ph + 72
    y_max = 9.0
    pw = f.w - left - right
    group = pw / 3
    bar, gap = (40, 6) if f.wide else (26, 10)

    def sy(v: float) -> float:
        return top + ph * (1 - v / y_max)

    for v in (0, 3, 6, 9):
        f.line(left, sy(v), left + pw, sy(v))
        f.text(left - 8, sy(v) + 5, str(v), 13, th.text_2, "end", mono=True)
    keys = ((th.sac, "SAC plus guard"), (th.ppo, "PPO plus guard"))
    for i, (colour, label) in enumerate(keys):
        x = left + i * (170 if f.wide else 140)
        f.add(f'<rect x="{x}" y="14" width="13" height="13" rx="3" fill="{colour}"/>')
        f.text(x + 20, 26, label, 14)
    rx, ry_key = (left + 340, 20.5) if f.wide else (left, 50.5)
    f.line(rx, ry_key, rx + 26, ry_key, th.text, 2, "5 4")
    f.text(rx + 34, ry_key + 5.5, f"scripted reference, {reference:.3f}", 14)
    f.text(left - 40, top - 22, "Delivered, m³/episode", 13, th.text_2)
    for g, seed in enumerate(SEEDS):
        cx = left + group * (g + 0.5)
        for i, algo in enumerate(ALGOS):
            v = records[(algo, seed)]["summary"]["delivered"]["mean"]
            x = cx - bar - gap / 2 if i == 0 else cx + gap / 2
            colour = th.sac if algo == "sac" else th.ppo
            h = sy(0) - sy(v)
            if h > 0:
                r = min(4.0, h)
                f.add(f'<path d="M{x:.1f},{sy(0):.1f} V{sy(v) + r:.1f} '
                      f'Q{x:.1f},{sy(v):.1f} {x + r:.1f},{sy(v):.1f} H{x + bar - r:.1f} '
                      f'Q{x + bar:.1f},{sy(v):.1f} {x + bar:.1f},{sy(v) + r:.1f} '
                      f'V{sy(0):.1f} Z" fill="{colour}"/>')
            f.text(x + bar / 2, sy(v) - 7, f"{v:.2f}", 13, anchor="middle", mono=True)
        f.text(cx, sy(0) + 23, f"seed {seed}", 13, th.text_2, "middle")
    f.line(left, sy(0), left + pw, sy(0), th.axis)
    ry = sy(reference)
    f.line(left, ry, left + pw, ry, th.text, 2, "5 4")
    cx3 = left + group * 2.5
    if f.wide:
        f.text(cx3, sy(0) + 46, "PPO seed 8 delivered 0.000", 13, th.text_2, "middle")
    else:
        f.text(cx3, sy(0) + 44, "PPO seed 8", 13, th.text_2, "middle")
        f.text(cx3, sy(0) + 61, "delivered 0.000", 13, th.text_2, "middle")
    return f.svg(height, "Delivered material per episode, protocol v5 evaluation",
                 f"Mean delivered cubic metres per episode for SAC and PPO with the whole-arm "
                 f"guard, training seeds 6, 7 and 8, evaluation seed 1000, against the "
                 f"scripted reference of {reference:.3f}.")


def guard_episode(trace: dict[str, Any], f: Fig) -> str:
    """Figure 4: arm clearance over one episode, braking shaded, stills marked, zoomed."""
    th = f.th
    dt = trace["dt"]
    clearance = trace["clearance"]
    braked = set(trace["guard_braked_steps"])
    margin = trace["guard_margin_m"]
    n = len(clearance)
    left, right = 54, 18
    pw = f.w - left - right
    t1, h1 = 66, (170 if f.wide else 150)
    t2, h2 = t1 + h1 + 104, (220 if f.wide else 200)
    height = t2 + h2 + (56 if f.wide else 82)
    z0, z1, zy = 45.0, 60.0, 1.5

    def panel(top: int, h: int, x0: float, x1: float, y_max: float,
              yticks: tuple[float, ...], xticks: tuple[float, ...]) -> None:
        def sx(t: float) -> float:
            return left + pw * (t - x0) / (x1 - x0)

        def sy(v: float) -> float:
            return top + h * (1 - v / y_max)

        clip = f"clip{top}"
        f.add(f'<clipPath id="{clip}"><rect x="{left}" y="{top}" width="{pw}" '
              f'height="{h}"/></clipPath>')
        for i in sorted(braked):
            t = i * dt
            if x0 <= t <= x1:
                w = max(sx(t + dt) - sx(t), 2.0)
                f.add(f'<rect x="{sx(t):.1f}" y="{top}" width="{w:.1f}" '
                      f'height="{h}" fill="{th.brake}"/>')
        for v in yticks:
            f.line(left, sy(v), left + pw, sy(v))
            f.text(left - 8, sy(v) + 5, f"{v:g}", 13, th.text_2, "end", mono=True)
        for t in xticks:
            f.text(sx(t), top + h + 21, f"{t:g} s", 13, th.text_2, "middle", mono=True)
        for k, (step, _) in enumerate(STILLS, start=1):
            t = step * dt
            if x0 <= t <= x1:
                f.line(sx(t), top - 12, sx(t), top + h, th.text_2, 1, "2 3")
                f.badge(sx(t), top - 22, k)
        f.line(left, sy(margin), left + pw, sy(margin), th.text_2, 1, "4 3")
        f.line(left, sy(0), left + pw, sy(0), th.text, 1.5)
        pts = [(sx(i * dt), sy(c)) for i, c in enumerate(clearance) if x0 <= i * dt <= x1]
        f.add(f'<g clip-path="url(#{clip})">{f.polyline(pts, th.sac, 2)}</g>')

    panel(t1, h1, 0.0, n * dt, 4.5, (0, 2, 4), (0, 15, 30, 45, 60))
    zx0 = left + pw * z0 / (n * dt)
    f.add(f'<rect x="{zx0:.1f}" y="{t1}" width="{left + pw - zx0:.1f}" height="{h1}" '
          f'fill="none" stroke="{th.text_2}" stroke-width="1"/>')
    f.text(left, 20, "Whole episode", 15, weight=600)
    f.text(left + pw, 20, "numbers: stills above" if f.wide else "numbers: stills", 13,
           th.text_2, "end")
    panel(t2, h2, z0, z1, zy, (0, 0.5, 1, 1.5), (45, 50, 55, 60))
    f.text(left, t2 - 50, "Boxed: last 15 s, 0 to 1.5 m" if f.wide else "Boxed: last 15 s", 15,
           weight=600)

    def zx(t: float) -> float:
        return left + pw * (t - z0) / (z1 - z0)

    def zyv(v: float) -> float:
        return t2 + h2 * (1 - v / zy)

    lab_x = left + 6 if f.wide else zx(51.9)
    f.text(lab_x, zyv(0) - 6, "zone edge, 0 m", 13)
    f.text(lab_x, zyv(margin) - 7, f"guard margin, {margin:g} m" if f.wide
           else f"margin {margin:g} m", 13, th.text_2)
    lo = trace["min_clearance_step"]
    lt, lv = lo * dt, clearance[lo]
    f.dot(zx(lt), zyv(lv), th.sac)
    if f.wide:
        lx, ly = zx(56.6), zyv(0.7)
        f.line(lx + 4, ly + 4, zx(lt) - 5, zyv(lv) - 5, th.text_2, 1)
        f.text(lx, ly - 4, f"minimum {lv:.3f} m", 13, anchor="end")
        f.text(lx, ly + 13, f"at step {lo}", 13, th.text_2, "end")
    else:
        f.dot(left + 4, t2 + h2 + 44, th.sac)
        f.text(left + 14, t2 + h2 + 49, f"minimum {lv:.3f} m, at step {lo}", 13)
    f.add(f'<rect x="{left + pw - 108}" y="{t2 - 61}" width="13" height="13" '
          f'rx="2" fill="{th.brake}"/>')
    f.text(left + pw, t2 - 50, "guard braking", 13, th.text_2, "end")
    f.vtext(15, (t1 + t2 + h2) / 2, "Arm clearance to zone edge, m")
    f.text(left + pw / 2, height - 10, "Episode time", 13, th.text_2, "middle")
    return f.svg(height, "Arm clearance to the exclusion zone in one episode",
                 "Nearest arm link distance to the zone edge over a 60 second episode, "
                 "guard braking steps shaded, the five replay stills marked 1 to 5, with "
                 "a zoom on the last 15 seconds.")


def _box(f: Fig, x: float, y: float, w: float, h: float, title: str, lines: list[str],
         guard: bool = False) -> None:
    """Append a rounded diagram box with a bold title and small lines."""
    th = f.th
    stroke, fill = (th.guard, th.panel) if guard else (th.axis, th.surface)
    f.add(f'<rect x="{x:.1f}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
          f'stroke="{stroke}" stroke-width="{2 if guard else 1.5}"/>')
    f.text(x + w / 2, y + 27, title, 16, anchor="middle", weight=600)
    for i, s in enumerate(lines):
        f.text(x + w / 2, y + 50 + 19 * i, s, 13, th.text_2, "middle")


def _arrow(f: Fig, x: float, y1: float, y2: float, label: str) -> None:
    """Append a downward arrow with a label to its right."""
    f.line(x, y1, x, y2, f.th.text_2, 1.5)
    f.add(f'<path d="M{x:.1f},{y2:.1f} l-4.5,-8 h9 z" fill="{f.th.text_2}"/>')
    f.text(x + 10, (y1 + y2) / 2 + 5, label, 13, f.th.text_2)


def method_diagram(f: Fig) -> str:
    """Figure 1: controller, guard, valves and hydraulics, machine and person zone."""
    th = f.th
    width, height = f.w, 590
    bw = 360 if f.wide else 250
    cx = width / 2
    x = cx - bw / 2
    _box(f, x, 20, bw, 78, "Controller", ["SAC, PPO or the scripted cycle",
                                          "reads the observation"])
    _arrow(f, cx, 98, 136, "valve command")
    _box(f, x, 136, bw, 118, "Runtime guard", [
        "simulates one step of the command,",
        "then braking, with the plant model;",
        "accepts it if the whole arm stays",
        "outside the zone plus a margin"], guard=True)
    _arrow(f, cx, 254, 292, "command or brake")
    _box(f, x, 292, bw, 78, "Valves and hydraulics", ["spool lag, deadband,",
                                                      "delay line, cylinders"])
    _arrow(f, cx, 370, 408, "cylinder motion")
    _box(f, x, 408, bw, 78, "Machine", ["boom, stick, bucket and swing",
                                        "soil fill and spill"])
    loop_r = width - (26 if f.wide else 20)
    f.add(f'<path d="M{x + bw:.1f},447 H{loop_r} V59 H{x + bw + 9:.1f}" '
          f'fill="none" stroke="{th.text_2}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    f.add(f'<path d="M{x + bw:.1f},59 l9,-4.5 v9 z" fill="{th.text_2}"/>')
    f.vtext(loop_r + 12, 253, "observation", 90)
    loop_l = 40 if f.wide else 20
    px = cx if f.wide else 70
    f.add(f'<path d="M{x:.1f},195 H{loop_l} V536 H{px - 46}" fill="none" '
          f'stroke="{th.text_2}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    f.add(f'<path d="M{x:.1f},195 l-9,-4.5 v9 z" fill="{th.text_2}"/>')
    f.vtext(loop_l - 12, 365, "person position and zone")
    f.add(f'<circle cx="{px}" cy="542" r="36" fill="none" stroke="{th.text}" '
          f'stroke-width="1.5" stroke-dasharray="3 3"/>')
    f.add(f'<circle cx="{px}" cy="529" r="5" fill="{th.text}"/>')
    f.add(f'<path d="M{px},535 v16 M{px - 7},541 h14 M{px},551 l-6,9 M{px},551 l6,9" '
          f'stroke="{th.text}" stroke-width="1.6" fill="none"/>')
    if f.wide:
        f.text(px + 50, 538, "person, 2.5 m exclusion zone", 14)
        f.text(px + 50, 557, "present in about half the episodes", 13, th.text_2)
    else:
        f.text(px + 48, 530, "person, 2.5 m", 14)
        f.text(px + 48, 548, "exclusion zone, present", 13, th.text_2)
        f.text(px + 48, 565, "in about half the episodes", 13, th.text_2)
    return f.svg(height, "How a command reaches the machine",
                 "A controller proposes a valve command, a runtime guard checks it with the "
                 "plant model against the person's exclusion zone, and the accepted command "
                 "or a brake goes to the valves, hydraulics and machine.")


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
    for k, (step, what) in enumerate(STILLS, start=1):
        assert step < len(trace["clearance"])
        add(f"replay still {k}, s (step)", f"{step * dt:.2f} ({step})",
            f"one episode stills, figure 4 marker {k}: {what}", tsrc)
    assert {1015, 1157} <= set(brakes)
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
    for th in (LIGHT, DARK):
        for width in (WIDE, NARROW):
            size = "" if width == WIDE else "-m"
            figures = {
                "learning_curves": learning_curves(records, Fig(th, width)),
                "results": results_bars(records, reference, Fig(th, width)),
                "guard_episode": guard_episode(trace, Fig(th, width)),
                "method": method_diagram(Fig(th, width)),
            }
            for name, svg in figures.items():
                (OUT_FIG / f"{name}{size}{th.suffix}.svg").write_text(svg, encoding="utf-8")
    table = numbers(records, reference, trace)
    (OUT_DATA / "numbers.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    for row in table:
        print(f"{row['value']:>34}  {row['name']}  |{row['where']}|  [{row['source']}]")


if __name__ == "__main__":
    main()
