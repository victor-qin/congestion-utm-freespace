"""Generate every ``context/figures/*.png`` schematic cited from ``freespace_sim`` docstrings.

Each ``fig_*`` renders one PNG illustrating a spatial concept that a docstring/comment cites in
place of describing it in prose (AGENTS.md: "make a PNG ... and cite that figure as a comment").
Schematic and not to scale; constants match the shipped ``SimConfig`` defaults (terminal_radius
90 m, corridor 60 x 30 m, ceiling 125 m, hex ``x = R√3(q + r/2)``, ``y = 1.5R·r``). ``context/`` is
unmaintained (AGENTS.md), so this is a single throwaway generator, not per-figure modules.

Run: ``uv run python context/figures/make_figures.py``   (writes every PNG beside this file)
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, RegularPolygon,
)

from freespace_sim.config import SimConfig  # noqa: E402
from freespace_sim.geometry import BoxSpec  # noqa: E402
from freespace_sim.planner import hexgrid as hg  # noqa: E402
from freespace_sim.planner.colgen import translate  # noqa: E402
from freespace_sim.planner.colgen.network import (  # noqa: E402
    RowKey, _column_endpoint_steps, build_flight_graph, column_claims,
)
from freespace_sim.planner.colgen.objective import cost_model  # noqa: E402
from freespace_sim.planner.colgen.params import ColGenParams  # noqa: E402
from freespace_sim.planner.colgen.windows import derive_cell_window  # noqa: E402
from freespace_sim.types import FlightRequest, IntentStatus, Terminal  # noqa: E402

OUT = "context/figures"
SQRT3 = 3.0 ** 0.5

# Shared print-safe palette.
INK = "#2d3748"
GRID = "#9aa5b1"
HEXGRID = "#cbd5e0"
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
RED = "#c53030"
GREEN = "#2f855a"
RAW = "#a0aec0"


def _save(fig, name: str) -> None:
    """Write ``fig`` to ``context/figures/<name>.png`` at 150 dpi and close it."""
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


def _axial_to_xy(q: float, r: float, R: float) -> tuple[float, float]:
    """World (x, y) of pointy-top axial hex ``(q, r)``: ``x = R√3(q + r/2)``, ``y = 1.5R·r``."""
    return (R * SQRT3 * (q + r / 2.0), R * 1.5 * r)


def _edge_point(center, toward, r: float) -> tuple[float, float]:
    """The radius-``r`` point on ``center`` in the direction of ``toward`` (xy)."""
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    n = (dx * dx + dy * dy) ** 0.5
    return (center[0] + r * dx / n, center[1] + r * dy / n)


def _hex_dist(a, b) -> int:
    """Axial hex distance between ``(q, r)`` cells (cube metric)."""
    aq, ar = a
    bq, br = b
    return (abs(aq - bq) + abs(ar - br) + abs(aq + ar - bq - br)) // 2


def _box(ax, x, y, text, *, fc="white", ec=INK, tc=INK, fs=8.5, pad=0.5) -> None:
    """Rounded text box centred at ``(x, y)`` — the shared flow-chart primitive."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, zorder=5,
            bbox=dict(boxstyle=f"round,pad={pad}", facecolor=fc, edgecolor=ec, linewidth=1.5))


def fig_enroute_rulers() -> None:
    """volumes: the reference / flown / detour en-route rulers."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.set_aspect("equal")
    ax.axis("off")
    ox, dx, r = 0.0, 10.0, 1.0
    for cx, name in ((ox, "ORIGIN HUB"), (dx, "DEST HUB")):
        ax.add_patch(Circle((cx, 0), r, facecolor="#edf2f7", edgecolor=GRID, lw=1.4, zorder=1))
        ax.plot([cx], [0], "o", color=INK, ms=5, zorder=4)
        ax.text(cx, -1.55, name, ha="center", va="top", fontsize=9, color=INK, weight="bold")
    yc = 2.15
    ax.annotate("", xy=(dx, yc), xytext=(ox, yc),
                arrowprops=dict(arrowstyle="<->", color=GRID, lw=1.2))
    for cx in (ox, dx):
        ax.plot([cx, cx], [0, yc], ls=":", color=GRID, lw=0.9, zorder=0)
    ax.text((ox + dx) / 2, yc + 0.12, "centre → centre  =  5385 m", ha="center", va="bottom",
            fontsize=9, color=GRID)
    ax.annotate("", xy=(ox + r, 0), xytext=(ox, 0),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    ax.text(ox + r / 2, 0.16, "r_o = 210 m", ha="center", fontsize=8, color=INK)
    ax.annotate("", xy=(dx - r, 0), xytext=(dx, 0),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    ax.text(dx - r / 2, 0.16, "r_d = 210 m", ha="center", fontsize=8, color=INK)
    ax.plot([ox + r, dx - r], [0, 0], color=BLUE, lw=3.0, solid_capstyle="round", zorder=3)
    ax.text((ox + dx) / 2, -0.42, "reference = 5385 − 210 − 210 = 4965 m  (edge→edge straight)",
            ha="center", va="top", fontsize=9, color=BLUE, weight="bold")
    ax.plot([ox + r, 2.2, 4.0, 5.6, 7.4, dx - r], [0.0, 1.05, 1.5, 1.42, 0.95, 0.0], color=ORANGE,
            lw=2.4, marker="o", ms=4, zorder=3)
    ax.text((ox + dx) / 2, 1.72, "flown = Σ segments = 5689 m  (actual folded path)", ha="center",
            va="bottom", fontsize=9, color=ORANGE, weight="bold")
    ax.text((ox + dx) / 2, -0.95, "detour = max(0, flown − reference) = 724 m", ha="center",
            va="top", fontsize=9, color=INK)
    ax.set_title("En-route rulers — both start and end on the exit_radius circles,\n"
                 "so their difference is pure en-route detour (nothing inside a hub column counts)",
                 fontsize=10.5, color=INK, pad=10)
    ax.set_xlim(-2.0, 12.0)
    ax.set_ylim(-2.6, 2.9)
    _save(fig, "enroute_rulers")


def fig_corridor_box_extension() -> None:
    """volumes.corridor_segment_volume: anisotropic width/2 (level) vs height/2 (climb) extension."""
    w, h = 60.0, 30.0
    fig, (axp, axs) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    axp.set_title("Top-down: level segment — extend by corridor_width/2", fontsize=10, color=INK)
    ext = w / 2
    a, b, c = 120.0, 300.0, 480.0
    axp.add_patch(Rectangle((a - ext, -w / 2), (b + ext) - (a - ext), w, facecolor="#ebf3fb",
                            edgecolor=BLUE, lw=1.8))
    axp.add_patch(Rectangle((b - ext, -w / 2 - 4), (c + ext) - (b - ext), w, facecolor="none",
                            edgecolor=ORANGE, lw=1.8, ls="--"))
    axp.plot([a, b], [0, 0], color=INK, lw=1.5, marker="o", ms=4)
    axp.plot([b, c], [-4, -4], color=ORANGE, lw=1.2, marker="o", ms=3)
    axp.annotate("", xy=(a, w / 2 + 14), xytext=(a - ext, w / 2 + 14),
                 arrowprops=dict(arrowstyle="<->", color=GRID, lw=1.0))
    axp.text(a - ext / 2, w / 2 + 18, "width/2", ha="center", fontsize=8, color=GRID)
    axp.annotate("", xy=(b + ext, -w / 2 - 16), xytext=(b + ext, w / 2),
                 arrowprops=dict(arrowstyle="<->", color=GRID, lw=1.0))
    axp.text(b + ext + 10, 0, "width\n(= half-width\neach side)", ha="left", va="center",
             fontsize=8, color=GRID)
    axp.text((a + c) / 2, -w / 2 - 34, "consecutive boxes overlap by width/2 → ASTM §4.3.5 contiguity",
             ha="center", fontsize=8.5, color=INK)
    axp.set_xlim(a - ext - 30, c + ext + 90)
    axp.set_ylim(-w / 2 - 50, w / 2 + 34)
    axp.set_aspect("equal")
    axp.axis("off")

    axs.set_title("Side view: climb segment — extend by corridor_height/2 (not width/2)",
                  fontsize=10, color=INK)
    ceiling, z0, z1, xc = 125.0, 30.0, 110.0, 0.0
    axs.add_patch(Rectangle((xc - w / 2, z0 - h / 2), w, (z1 + h / 2) - (z0 - h / 2),
                            facecolor="#ebf3fb", edgecolor=BLUE, lw=1.8))
    axs.add_patch(Rectangle((xc - w / 2, z0 - w / 2), w, (z1 + w / 2) - (z0 - w / 2),
                            facecolor="none", edgecolor=RED, lw=1.5, ls=":"))
    axs.plot([xc, xc], [z0, z1], color=INK, lw=1.6, marker="o", ms=4)
    axs.axhline(ceiling, color=RED, lw=1.2, ls="-")
    axs.text(w / 2 + 6, ceiling, "airspace_ceiling_m", va="center", fontsize=8, color=RED)
    axs.text(w / 2 + 6, (z0 + z1) / 2, "correct: z ∈ [z0, z1] ± height/2", va="center", fontsize=8,
             color=BLUE)
    axs.text(w / 2 + 6, z1 + w / 2 + 4, "width/2 would overshoot →", va="bottom", fontsize=8,
             color=RED)
    axs.set_xlim(-w / 2 - 10, w / 2 + 150)
    axs.set_ylim(0, ceiling + 40)
    axs.set_aspect("equal")
    axs.axis("off")

    fig.suptitle("corridor_segment_volume: anisotropic longitudinal extension", fontsize=11.5,
                 color=INK, y=1.0)
    _save(fig, "corridor_box_extension")


def fig_exit_radius() -> None:
    """volumes.exit_radius: exit-lane inner edge vs the hub column, overlap penetration/gap."""
    r_t, w = 90.0, 60.0
    r_e = r_t + w / 2
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([0], [0], "o", color=INK, ms=6, zorder=5)
    ax.text(0, -12, "hub centre", ha="center", va="top", fontsize=9, color=INK)
    ax.add_patch(Circle((0, 0), r_t, facecolor="#edf2f7", edgecolor=BLUE, lw=1.8, zorder=1))
    ax.add_patch(Circle((0, 0), r_e, facecolor="none", edgecolor=ORANGE, lw=1.8, ls="--", zorder=2))
    ax.annotate("", xy=(r_t * 0.71, r_t * 0.71), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3))
    ax.text(r_t * 0.36, r_t * 0.40, "terminal_radius\n= 90 m", color=BLUE, fontsize=8.5, ha="center")
    ax.annotate("", xy=(-r_e * 0.71, r_e * 0.71), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3))
    ax.text(-r_e * 0.5, r_e * 0.78, "exit_radius\n= 90 + 60/2 = 120 m", color=ORANGE, fontsize=8.5,
            ha="center")
    ax.add_patch(Rectangle((r_e, -w / 2), 140, w, facecolor="#fdf0e6", edgecolor=ORANGE, lw=1.6,
                           zorder=3))
    ax.plot([r_e, r_e + 140], [0, 0], color=ORANGE, lw=1.2, zorder=4)
    ax.text(r_e + 70, -w / 2 - 12, "exit-lane corridor\n(flush at overlap = 0)", ha="center",
            va="top", fontsize=8.5, color=ORANGE)
    ax.text(0, -r_e - 40, "exit_radius = terminal_radius + corridor_width/2 − overlap\n"
            "overlap > 0 penetrates the column · overlap < 0 leaves a gap", ha="center", va="top",
            fontsize=9, color=INK)
    ax.set_title("exit_radius — the exit-lane inner edge relative to the hub column", fontsize=11,
                 color=INK, pad=8)
    lim = r_e + 160
    ax.set_xlim(-lim * 0.6, lim)
    ax.set_ylim(-r_e - 80, r_e + 20)
    _save(fig, "exit_radius")


def fig_segment_overlaps_column() -> None:
    """volumes.segment_overlaps_column: distance(centre, extended centreline) < R + width/2."""
    w, R = 60.0, 90.0
    ext = hw = w / 2
    cx, cy = 0.0, 0.0
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((cx, cy), R, facecolor="#edf2f7", edgecolor=INK, lw=1.6, zorder=1))
    ax.add_patch(Circle((cx, cy), R + hw, facecolor="none", edgecolor=GRID, lw=1.2, ls=":",
                        zorder=1))
    ax.plot([cx], [cy], "o", color=INK, ms=5, zorder=5)
    ax.text(R + 16, 0, "hub column\n(radius R)", ha="left", va="center", fontsize=9, color=INK)
    ax.text(cx, -(R + hw) - 10, "dotted = test radius  R + width/2", ha="center", va="top",
            fontsize=8, color=GRID)

    def draw_seg(y, color, label, dy):
        """Draw a horizontal segment at height ``y``, its extended centreline, and centre→line dist."""
        ax0, bx0 = -130.0, 250.0
        ax.plot([ax0, bx0], [y, y], color=color, lw=2.6, marker="o", ms=4, zorder=4)
        ax.plot([ax0 - ext, bx0 + ext], [y, y], color=color, lw=1.0, ls="--", zorder=3)
        ax.plot([cx, cx], [cy, y], color=color, lw=1.2, ls="-.", zorder=3)
        d = abs(y - cy)
        verdict = "TAGGED  (d < R + width/2)" if d < R + hw else "untagged  (d ≥ R + width/2)"
        ax.text(cx + 8, (cy + y) / 2, f"d = {d:.0f}", fontsize=8, color=color, ha="left",
                va="center")
        ax.text((ax0 + bx0) / 2, y + dy, f"{label} → {verdict}", fontsize=9, color=color,
                ha="center", va="center", weight="bold")

    draw_seg(105.0, ORANGE, "near-hub box", 26)
    draw_seg(-205.0, BLUE, "far cruise box", -26)
    ax.set_title("segment_overlaps_column — distance(centre, extended centreline) < R + width/2",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-175, 330)
    ax.set_ylim(-250, 165)
    _save(fig, "segment_overlaps_column")


def fig_fold_corners() -> None:
    """volumes.fold_corners_to_columns: drop in-column corners, re-root at the exit_radius edge."""
    r_e = 120.0
    center = (0.0, 0.0)
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle(center, r_e, facecolor="#edf2f7", edgecolor=BLUE, lw=1.8, ls="--", zorder=1))
    ax.plot([0], [0], "o", color=INK, ms=6, zorder=6)
    ax.text(0, -20, "hub centre", ha="center", va="top", fontsize=9, color=INK)
    ax.text(-r_e * 0.62, -r_e * 0.62, "exit_radius", color=BLUE, fontsize=9, ha="right", va="top")
    raw = [(0, 0), (70, 55), (210, 120), (400, 210), (600, 250)]
    rx, ry = zip(*raw)
    ax.plot(rx, ry, color=RAW, lw=1.6, ls=":", marker="o", ms=5, zorder=3,
            label="raw path — in-column corners dropped")
    outside = [p for p in raw if (p[0] ** 2 + p[1] ** 2) ** 0.5 >= r_e]
    ep = _edge_point(center, outside[0], r_e)
    fx, fy = zip(*([ep] + outside))
    ax.plot(fx, fy, color=ORANGE, lw=2.6, marker="o", ms=4, zorder=5,
            label="folded — re-rooted at exit_radius edge")
    ax.plot([ep[0]], [ep[1]], "o", color=ORANGE, ms=8, zorder=6)
    ax.annotate("", xy=ep, xytext=center, arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    ax.plot([], [], color=INK, lw=1.3, label="centre→edge leg — flown but UNRESERVED (column covers it)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.95, borderpad=0.8)
    ax.set_title("fold_corners_to_columns — drop in-column corners, re-root at the exit_radius edge",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-190, 640)
    ax.set_ylim(-110, 300)
    _save(fig, "fold_corners")


def fig_altitude_ladder() -> None:
    """config.flight_levels_m: boxes ± height/2, gaps > corridor_height, within [ground, ceiling]."""
    ground, ceiling = 0.0, 125.0
    levels = [30.0, 70.0, 110.0]
    h = 30.0
    half = h / 2.0
    xw = 3.0
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for z, name in ((ground, "ground_level_m = 0"), (ceiling, "airspace_ceiling_m = 125")):
        ax.axhline(z, color=RED, lw=1.6)
        ax.text(xw + 0.35, z, name, va="center", fontsize=9, color=RED)
    for i, z in enumerate(levels):
        ax.add_patch(Rectangle((0, z - half), xw, h, facecolor="#ebf3fb", edgecolor=BLUE, lw=1.7))
        ax.plot([0, xw], [z, z], color=BLUE, lw=1.0, ls="--")
        ax.text(xw / 2, z, f"level {i} = {z:.0f} m", ha="center", va="center", fontsize=9, color=INK)
        ax.text(-0.25, z - half, f"{z - half:.0f}", ha="right", va="center", fontsize=7.5, color=GRID)
        ax.text(-0.25, z + half, f"{z + half:.0f}", ha="right", va="center", fontsize=7.5, color=GRID)
    ax.annotate("", xy=(xw + 0.05, levels[0] + half), xytext=(xw + 0.05, levels[0] - half),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
    ax.text(xw + 0.15, levels[0], "box =\nlevel ±\nheight/2", va="center", fontsize=7.5, color=INK)
    gap_lo, gap_hi = levels[0] + half, levels[1] - half
    ax.annotate("", xy=(1.3, gap_hi), xytext=(1.3, gap_lo),
                arrowprops=dict(arrowstyle="<->", color=GRID, lw=1.1))
    ax.text(1.5, (gap_lo + gap_hi) / 2,
            f"gap {levels[1] - levels[0]:.0f} m > corridor_height {h:.0f} m  ⇒  disjoint in z (FCL)",
            va="center", ha="left", fontsize=8, color=GRID)
    ax.set_title("flight_levels_m — the A* altitude ladder (single source of truth)\n"
                 "boxes ± corridor_height/2, gaps > corridor_height, within [ground, ceiling]",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-1.2, 6.6)
    ax.set_ylim(-12, 140)
    ax.axis("off")
    _save(fig, "altitude_ladder")


def fig_segment_frame() -> None:
    """geometry.segment_frame / box_from_segment: local x along segment, y lateral, oriented box."""
    p0 = np.array([1.5, 1.5])
    p1 = np.array([7.5, 4.5])
    w = 1.6
    x = (p1 - p0) / np.linalg.norm(p1 - p0)
    y = np.array([-x[1], x[0]])
    ext = w / 2
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")
    a, b = p0 - x * ext, p1 + x * ext
    corners = [a + y * w / 2, b + y * w / 2, b - y * w / 2, a - y * w / 2]
    ax.add_patch(Polygon(corners, closed=True, facecolor="#eef1f5", edgecolor=GRID, lw=1.6))
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=INK, lw=1.8, marker="o", ms=6, zorder=4)
    ax.text(p0[0] - 0.15, p0[1] - 0.3, "p0", fontsize=10, color=INK, ha="right")
    ax.text(p1[0] + 0.15, p1[1] + 0.2, "p1", fontsize=10, color=INK)
    m = (p0 + p1) / 2
    ax.annotate("", xy=m + x * 2.0, xytext=m, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2))
    ax.text(*(m + x * 2.1), "local x\n(along p0→p1)", color=ORANGE, fontsize=9, ha="left",
            va="center")
    ax.annotate("", xy=m + y * 1.6, xytext=m, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2))
    ax.text(*(m + y * 1.75), "local y\n(lateral: perp to segment & world-up\n→ level corridor is flat)",
            color=BLUE, fontsize=9, ha="center", va="bottom")
    ax.text(4.5, 0.2,
            "box_from_segment builds the oriented box on this frame (extended by width/2 each end).\n"
            "Near-vertical segment: reference falls back to world-x (avoids a degenerate cross with world-up).",
            ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_title("segment_frame — local x along the segment, y lateral (columns = local→world)",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-0.3, 10.5)
    ax.set_ylim(-1.4, 6.6)
    _save(fig, "segment_frame")


def fig_hub_placement() -> None:
    """demand: reject-sampled non-overlapping hub airspaces + Voronoi (nearest-hub) assignment."""
    w = 10.0
    hubs = [(2.2, 7.6, 0.9, "A"), (7.9, 8.1, 0.9, "A"),
            (2.6, 2.4, 0.7, "B"), (6.2, 4.4, 0.7, "B"), (8.6, 2.2, 0.7, "B")]
    pts = np.array([[x, y] for x, y, _, _ in hubs])
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.set_aspect("equal")
    gx, gy = np.meshgrid(np.linspace(0, w, 400), np.linspace(0, w, 400))
    flat = np.stack([gx.ravel(), gy.ravel()], axis=1)
    owner = np.argmin(np.linalg.norm(flat[:, None, :] - pts[None, :, :], axis=2), axis=1)
    tint = np.array([(0.85, 0.91, 0.97), (0.99, 0.93, 0.86)])
    is_b = np.array([op == "B" for *_, op in hubs])
    rgb = tint[is_b[owner].astype(int)].reshape(gx.shape + (3,))
    ax.imshow(rgb, origin="lower", extent=(0, w, 0, w), zorder=0, interpolation="nearest")
    for x, y, r, op in hubs:
        c = BLUE if op == "A" else ORANGE
        ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=c, lw=1.8, zorder=3))
        ax.plot([x], [y], "o", color=c, ms=6, zorder=4)
    (x0, y0), (x1, y1) = pts[3], pts[2]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, ls=":"))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.2, "≥ r_i + r_j + gap\n(reject-sampled,\nall operators)",
            ha="center", va="bottom", fontsize=8, color=INK)
    cust = np.array([4.7, 6.2])
    owner_hub = pts[int(np.argmin(np.linalg.norm(pts - cust, axis=1)))]
    ax.plot([cust[0]], [cust[1]], "*", color=INK, ms=13, zorder=5)
    ax.annotate("", xy=owner_hub, xytext=cust, arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    ax.text(cust[0] + 0.15, cust[1] + 0.15, "customer →\nnearest hub", fontsize=8.5, color=INK)
    ax.plot([], [], "o", color=BLUE, label="operator A hub + keep-out")
    ax.plot([], [], "o", color=ORANGE, label="operator B hub + keep-out")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5, frameon=False)
    ax.set_title("hub placement — reject-sampled non-overlapping airspaces + Voronoi cells",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(0, w)
    ax.set_ylim(0, w)
    ax.set_xticks([])
    ax.set_yticks([])
    _save(fig, "hub_placement")


def fig_hex_lattice_overhead() -> None:
    """viz/metrics: hex-lattice quantization overhead — off-axis flight books up to 2/√3 − 1."""
    R = 1.0
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    for q in range(-1, 7):
        for r in range(-1, 6):
            cx, cy = _axial_to_xy(q, r, R)
            ax.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                        facecolor="white", edgecolor=HEXGRID, lw=1.0, zorder=0))
    dirs = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    start, goal = (0, 0), (4, 4)
    gx, gy = _axial_to_xy(*goal, R)
    cur, path = start, [start]
    for _ in range(50):
        if cur == goal:
            break
        cur = min(((cur[0] + d[0], cur[1] + d[1]) for d in dirs),
                  key=lambda c: (_axial_to_xy(*c, R)[0] - gx) ** 2 + (_axial_to_xy(*c, R)[1] - gy) ** 2)
        path.append(cur)
    xy = [_axial_to_xy(*c, R) for c in path]
    lat = sum(((xy[i + 1][0] - xy[i][0]) ** 2 + (xy[i + 1][1] - xy[i][1]) ** 2) ** 0.5
              for i in range(len(xy) - 1))
    sx, sy = _axial_to_xy(*start, R)
    straight = ((gx - sx) ** 2 + (gy - sy) ** 2) ** 0.5
    px, py = zip(*xy)
    ax.plot(px, py, color=ORANGE, lw=2.6, marker="o", ms=5, zorder=3,
            label=f"lattice path (hex centres) = {lat:.2f}")
    ax.plot([sx, gx], [sy, gy], color=BLUE, lw=2.4, ls="--", zorder=4,
            label=f"straight line = {straight:.2f}")
    ax.plot([sx, gx], [sy, gy], "o", color=BLUE, ms=7, zorder=5)
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.95)
    ax.text((sx + gx) / 2, min(sy, gy) - 1.9,
            f"drawn overhead = {100 * (lat / straight - 1):.1f}%     worst case  2/√3 − 1 ≈ 15.5%\n"
            "(pure hex-direction quantization — geometry, not congestion)", ha="center", va="top",
            fontsize=9.5, color=INK)
    ax.set_title("Hex-lattice quantization overhead — why detour splits into lattice vs traffic",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-2.5, 15.5)
    ax.set_ylim(-3.4, 9.6)
    _save(fig, "hex_lattice_overhead")


def fig_read_envelope() -> None:
    """parallel: padded probed-cell AABB + hub discs, and the dirty-commit intersection test."""
    R = 1.0
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.set_aspect("equal")
    ax.axis("off")
    probed = {(q, r) for q in range(1, 4) for r in range(1, 3)}
    xs, ys = [], []
    for q in range(-1, 6):
        for r in range(0, 4):
            cx, cy = _axial_to_xy(q, r, R)
            hit = (q, r) in probed
            ax.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                        facecolor="#ebf3fb" if hit else "white", edgecolor=HEXGRID,
                                        lw=1.0, zorder=1))
            if hit:
                xs.append(cx)
                ys.append(cy)
    pad = 0.9
    x0, x1 = min(xs) - R - pad, max(xs) + R + pad
    y0, y1 = min(ys) - R - pad + 0.2, max(ys) + R + pad - 0.2
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=BLUE, lw=2.0,
                           ls="--", zorder=3))
    ax.text((x0 + x1) / 2, y1 + 0.15, "read envelope = probed-cell AABB, padded by env_pad_m",
            ha="center", va="bottom", fontsize=9, color=BLUE)
    hub = (min(xs) - 2.4, max(ys) + 0.4)
    ax.add_patch(Circle(hub, 1.1, facecolor="none", edgecolor=BLUE, lw=1.6, ls="--", zorder=3))
    ax.text(hub[0], hub[1] - 1.25, "hub-read disc", ha="center", va="top", fontsize=8.5, color=BLUE)

    def commit(cx, cy, wx, wy, color, label, lx, ly):
        """Draw a committed-volume box and its dirty/clean verdict label."""
        ax.add_patch(Rectangle((cx, cy), wx, wy, facecolor=color, alpha=0.22, edgecolor=color,
                               lw=1.8, zorder=4))
        ax.text(lx, ly, label, fontsize=9, color=color, ha="center", weight="bold")

    commit(x0 + 1.0, y0 + 0.6, 1.6, 1.2, RED, "commit ∩ envelope\n→ DIRTY (replan serially)",
           x0 + 1.8, y0 - 0.55)
    commit(x1 + 1.3, y0 + 0.3, 1.4, 1.1, GREEN, "commit clear\n→ clean (keep speculation)",
           x1 + 2.0, y0 - 0.55)
    ax.set_title("parallel read envelope — a commit intersecting it makes the speculation dirty",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(min(xs) - 4.2, x1 + 3.6)
    ax.set_ylim(y0 - 1.6, y1 + 1.0)
    _save(fig, "read_envelope")


def fig_search_window() -> None:
    """astar window_bounds / planner._build_window: the reroute ellipse + padded search window."""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    o, d = np.array([2.0, 2.5]), np.array([10.0, 5.0])
    for c, angs, col, name in ((o, (40, 90, 140), BLUE, "origin"), (d, (220, 270, 320), ORANGE, "dest")):
        ax.add_patch(Circle(c, 0.55, facecolor="#edf2f7", edgecolor=col, lw=1.6, zorder=3))
        ax.plot([c[0]], [c[1]], "o", color=col, ms=5, zorder=4)
        for a in angs:
            e = c + 1.2 * np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
            ax.plot([c[0], e[0]], [c[1], e[1]], color=col, lw=1.2, zorder=2)
            ax.plot([e[0]], [e[1]], "o", color=col, ms=3, zorder=2)
        ax.text(c[0], c[1] - 1.0, f"{name} + lanes", ha="center", va="top", fontsize=8.5, color=col)
    lo, hi = np.minimum(o, d) - 1.3, np.maximum(o, d) + 1.3
    ax.add_patch(Rectangle(lo, *(hi - lo), facecolor="none", edgecolor=GRID, lw=1.4))
    m = 0.8
    ax.add_patch(Rectangle(lo - m, *(hi - lo + 2 * m), facecolor="none", edgecolor=INK, lw=1.4, ls="--"))
    mid = (o + d) / 2
    L = float(np.hypot(*(d - o)))
    ang = float(np.degrees(np.arctan2(d[1] - o[1], d[0] - o[0])))
    ax.add_patch(Ellipse(mid, L + 1.8, 3.2, angle=ang, facecolor=BLUE, alpha=0.12, edgecolor=BLUE, lw=1.2, zorder=1))
    ax.text(mid[0], mid[1] + 0.35, "A* reroute ellipse", fontsize=8.5, color=BLUE, ha="center")
    ax.text((lo - m)[0], (hi + m)[1] + 0.2, "search window = anchor bbox + lateral_margin ring", fontsize=9, color=INK, va="bottom")
    ax.set_title("A* search window — anchor bbox + lateral_margin must contain the reroute ellipse", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim((lo - m)[0] - 0.8, (hi + m)[0] + 0.8)
    ax.set_ylim((lo - m)[1] - 0.8, (hi + m)[1] + 0.9)
    _save(fig, "search_window")


def fig_hex_layout() -> None:
    """hexgrid: pointy-top axial (q, r) layout and the six neighbour directions."""
    R = 1.0
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    for q in range(-1, 4):
        for r in range(-1, 3):
            hx, hy = _axial_to_xy(q, r, R)
            ax.add_patch(RegularPolygon((hx, hy), numVertices=6, radius=R, orientation=0, facecolor="white", edgecolor=HEXGRID, lw=1.0))
            ax.text(hx, hy, f"{q},{r}", ha="center", va="center", fontsize=7, color=GRID)
    c = (1, 1)
    ccx, ccy = _axial_to_xy(*c, R)
    ax.add_patch(RegularPolygon((ccx, ccy), numVertices=6, radius=R, orientation=0, facecolor="#ebf3fb", edgecolor=BLUE, lw=1.8, zorder=2))
    ax.text(ccx, ccy, f"{c[0]},{c[1]}", ha="center", va="center", fontsize=8, color=INK, weight="bold")
    for dq, dr in ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)):
        nx, ny = _axial_to_xy(c[0] + dq, c[1] + dr, R)
        ax.annotate("", xy=(nx, ny), xytext=(ccx, ccy), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
        ax.text((ccx + nx) / 2, (ccy + ny) / 2, f"({dq:+d},{dr:+d})", fontsize=6.5, color=ORANGE, ha="center", va="center")
    ax.text((ccx), -3.0, "x = R√3(q + r/2),   y = 1.5R·r    (pointy-top axial)", ha="center", fontsize=9, color=INK)
    ax.set_title("Hex axial (q, r) layout and the six neighbour directions", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-3.2, 8.0)
    ax.set_ylim(-3.4, 4.2)
    _save(fig, "hex_layout")


def fig_rasterisation_coverage() -> None:
    """hexgrid/occupancy: a volume dilated by the hex circumradius blocks every hex whose centre it covers."""
    R = 1.0
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    cy = _axial_to_xy(0, 2, R)[1]
    x0, x1 = _axial_to_xy(0, 2, R)[0], _axial_to_xy(4, 2, R)[0]
    hw = 0.9
    infl = hw + R
    blocked = []
    for q in range(-1, 7):
        for r in range(0, 5):
            hx, hy = _axial_to_xy(q, r, R)
            inside = (x0 - infl <= hx <= x1 + infl) and abs(hy - cy) <= infl
            ax.add_patch(RegularPolygon((hx, hy), numVertices=6, radius=R, orientation=0,
                         facecolor="#ebf3fb" if inside else "white", edgecolor=HEXGRID, lw=1.0, zorder=1))
            if inside:
                blocked.append((hx, hy))
    ax.add_patch(Rectangle((x0, cy - hw), x1 - x0, 2 * hw, facecolor="none", edgecolor=INK, lw=1.8, zorder=3))
    ax.add_patch(Rectangle((x0 - infl, cy - infl), (x1 - x0) + 2 * infl, 2 * infl, facecolor="none", edgecolor=ORANGE, lw=1.4, ls="--", zorder=3))
    for hx, hy in blocked:
        ax.plot([hx], [hy], "o", color=BLUE, ms=3, zorder=4)
    ax.text((x0 + x1) / 2, cy + infl + 0.55, "inflation halo = corridor_width/2 + circumradius R (dashed)", ha="center", fontsize=9, color=ORANGE)
    ax.text((x0 + x1) / 2, cy - infl - 0.7, "blocked = hex whose CENTRE (dot) lies in the halo — over-block by up to a hex is safe", ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_title("Conservative rasterisation — a volume dilated by R decides hex-cell membership", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(x0 - infl - 1.5, x1 + infl + 1.5)
    ax.set_ylim(cy - infl - 1.7, cy + infl + 1.5)
    _save(fig, "rasterisation_coverage")


def fig_cell_blocking() -> None:
    """astar occupancy is_blocked: own-hub flights pass the shared column, foreign cruise is walled."""
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 90, facecolor="#edf2f7", edgecolor=BLUE, lw=1.8, zorder=2))
    ax.add_patch(Circle((0, 0), 120, facecolor="none", edgecolor=GRID, lw=1.3, ls="--", zorder=2))
    ax.add_patch(Circle((0, 0), 205, facecolor="none", edgecolor=GRID, lw=1.0, ls=":", zorder=2))
    ax.plot([0], [0], "o", color=INK, ms=5, zorder=3)
    ax.text(0, -14, "hub column\n(terminal_radius 90 m)", ha="center", va="top", fontsize=8.5, color=BLUE)
    ax.text(126, 60, "exit-lane edge ~120 m", fontsize=7.5, color=GRID)
    ax.text(150, -150, "inflated keep-out\n(terminal_cells ~205 m)", fontsize=7.5, color=GRID)
    ax.annotate("", xy=(-45, 55), xytext=(-255, 195), arrowprops=dict(arrowstyle="->", color=RED, lw=2.0))
    ax.plot([-45], [55], "x", color=RED, ms=11, mew=2, zorder=5)
    ax.text(-255, 205, "foreign cruise → BLOCKED", color=RED, fontsize=9, ha="left", weight="bold")
    ax.annotate("", xy=(235, 120), xytext=(60, 25), arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0))
    ax.text(120, 150, "own-hub exit lane → exempt", color=GREEN, fontsize=9, ha="left", weight="bold")
    ax.text(0, -235, "but an own-only cell still carrying a committed SIBLING corridor stays blocked (fixed_exit_lanes)", ha="center", va="top", fontsize=8, color=INK)
    ax.set_title("Cell blocking — own-hub exemption vs foreign walling", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-285, 285)
    ax.set_ylim(-265, 230)
    _save(fig, "cell_blocking")


def fig_takeoff_fan() -> None:
    """astar kernel: takeoff successors — climb straight up at the pad, then translate out to a lane × level."""
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 0.5, facecolor="#edf2f7", edgecolor=BLUE, lw=1.6, zorder=3))
    ax.plot([0], [0], "o", color=INK, ms=6, zorder=4)
    ax.annotate("↑ climb (z) at the pad", xy=(0, 0), xytext=(0.2, 0.5), fontsize=8, color=INK)
    ax.text(0, -0.8, "pad / column", ha="center", va="top", fontsize=8.5, color=BLUE)
    for a in range(0, 360, 60):
        e = 2.6 * np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        ax.annotate("", xy=e, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
        ax.plot([e[0]], [e[1]], "o", color=ORANGE, ms=4)
    ax.text(0, 3.1, "then translate out to one of N exit lanes at cruise level", ha="center", fontsize=9, color=ORANGE)
    ax.text(0, -3.0, "successor order: for lane × for level", ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_title("A* takeoff fan — climb at the pad, then lane × level successors", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.6, 3.6)
    _save(fig, "takeoff_fan")


def fig_batched_turns() -> None:
    """shortcut batched_turns: seed one turn, then probe maximal straight runs on each side."""
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.set_aspect("equal")
    ax.axis("off")
    pts = {"A": (0, 0), "B": (1.5, 0.12), "C": (3, 0.05), "D": (4.5, 0.12), "E": (6, 0),
           "F": (6.9, 1.1), "G": (8, 2.2), "H": (9.4, 2.85), "I": (10.8, 3.4)}
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    ax.plot(xs, ys, color=GRID, lw=1.2, ls=":", marker="o", ms=4, zorder=1)
    for k, (x, y) in pts.items():
        ax.text(x, y + 0.2, k, fontsize=8, color=INK, ha="center")
    ax.plot([pts["A"][0], pts["E"][0]], [pts["A"][1], pts["E"][1]], color=BLUE, lw=2.4, zorder=2)
    ax.text(3, -0.55, "incoming run A…E", color=BLUE, fontsize=8.5, ha="center")
    ax.plot([pts["G"][0], pts["I"][0]], [pts["G"][1], pts["I"][1]], color=ORANGE, lw=2.4, zorder=2)
    ax.text(9.6, 3.0, "outgoing run G…I", color=ORANGE, fontsize=8.5, ha="left")
    ax.annotate("", xy=pts["G"], xytext=pts["E"], arrowprops=dict(arrowstyle="->", color=RED, lw=1.8))
    ax.text(6.5, 1.05, "seed turn E→G", color=RED, fontsize=8.5, ha="left")
    ax.text(5.4, -1.3, "probe order: seed E→G, batch A→G, fallbacks D/C/B→G, then A→I with →H fallbacks", ha="center", va="top", fontsize=8, color=INK)
    ax.set_title("Batched turns — one seed turn, then probe maximal straight runs on each side", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-1, 12.2)
    ax.set_ylim(-1.9, 4.2)
    _save(fig, "batched_turns")


def fig_hover_tail_steps() -> None:
    """compiled_hex_occupancy.hover_tail_steps: why the landing-column tail is ``ceil(...) + 2``.

    A committed landing column is marked by ``hexgrid._step_range`` as ``floor((t_end + dt +
    time_buffer_s)/dt)``. Two discretisation effects push the number of tail steps ABOVE the naive
    ``ceil((hover+climb+buffer)/dt)``: ``_step_range``'s own ``+dt`` widening, and the floor slip when
    the arrival lands mid-step. The ``+2`` is integer headroom that dominates both, so ``MAXS`` (which
    only sizes the box) is always a safe upper bound. Schematic, dt := one drawing cell."""
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    ax.axis("off")

    s_a = 2                       # arrival step (integer boundary on the ruler)
    f = 0.55                      # arrival lands MID-step (fraction past the boundary)
    t_a = s_a + f
    H = 3.2                       # hover + max climb, in dt units
    b = 0.45                      # time_buffer_s, in dt units (the ASTM buffer — already counted)
    widen = 1.0                   # _step_range's explicit + dt
    t_end = t_a + H
    top = t_end + b + widen       # the continuous value _step_range floors
    s1 = int(np.floor(top))       # top blocked step
    y, hbar = 1.0, 0.46

    x0, x1 = 0, 9
    for s in range(x0, x1 + 1):                       # step boundaries
        ax.axvline(s, color=HEXGRID, lw=0.8, zorder=0)
        ax.text(s, -0.16, str(s), ha="center", va="top", fontsize=7.5, color=GRID)
    ax.plot([x0, x1], [0, 0], color=INK, lw=1.0, zorder=1)
    ax.text((x0 + x1) / 2, -0.52, "time  →   (each cell = one dt)", ha="center", va="top",
            fontsize=8.5, color=INK)

    def seg(a, c, color, hatch):
        ax.add_patch(Rectangle((a, y), c - a, hbar, facecolor=color, edgecolor=INK,
                               lw=1.0, hatch=hatch, alpha=0.85, zorder=2))
    seg(t_a, t_end, BLUE, None)
    seg(t_end, t_end + b, GREEN, "///")
    seg(t_end + b, top, ORANGE, "xxx")
    ax.text((t_a + t_end) / 2, y + hbar / 2, "hover + climb", ha="center", va="center",
            fontsize=8.5, color="white", weight="bold", zorder=3)

    # legend for the two narrow tail segments (keeps the timeline uncluttered)
    lx = 0.2
    for color, hatch, txt in ((GREEN, "///", "+ time_buffer_s  (ASTM; already counted)"),
                              (ORANGE, "xxx", "+ dt  (_step_range widening)")):
        ax.add_patch(Rectangle((lx, 2.28), 0.30, 0.22, facecolor=color, edgecolor=INK,
                               hatch=hatch, alpha=0.85))
        ax.text(lx + 0.42, 2.39, txt, ha="left", va="center", fontsize=8, color=INK)
        lx += 4.5

    ax.plot([t_a], [y], "o", color=INK, ms=6, zorder=4)                  # arrival, mid-step
    ax.plot([t_a, t_a], [0, y], ls="--", color=INK, lw=1.0, zorder=1)
    ax.text(t_a, y + hbar + 0.16, "arrival  (mid-step ⇒ floor slip)", ha="center",
            va="bottom", fontsize=8, color=INK)

    ys = y + hbar + 0.18                                                  # floor-snap, above the bar
    ax.plot([top], [ys], "o", color=ORANGE, ms=5, zorder=4)
    ax.annotate("", xy=(s1, ys), xytext=(top, ys),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax.text(top + 0.08, ys, "⌊·/dt⌋", ha="left", va="center", fontsize=8, color=RED)
    ax.plot([s1, s1], [0, y], ls=":", color=RED, lw=1.2, zorder=1)
    ax.text(s1, 0.10, "s1", ha="center", va="bottom", fontsize=8.5, color=RED, weight="bold")

    ceil_steps = int(np.ceil(H + b))     # ceil((hover+climb+buffer)/dt)  — the numerator
    tail = s1 - s_a                      # steps actually marked past arrival
    box = ceil_steps + 2                 # hover_tail_steps

    def bracket(depth, end, color, label):
        yb = -0.98 - depth * 0.60
        ax.annotate("", xy=(end, yb), xytext=(s_a, yb),
                    arrowprops=dict(arrowstyle="|-|", color=color, lw=1.4))
        ax.text((s_a + end) / 2, yb - 0.10, label, ha="center", va="top", fontsize=8, color=color)
    bracket(0, s_a + ceil_steps, GRID, f"ceil((hover+climb+buffer)/dt) = {ceil_steps}   ← undercounts")
    bracket(1, s_a + tail, RED, f"marked tail = s1 − s_a = {tail}")
    bracket(2, s_a + box, GREEN, f"hover_tail_steps = ceil + 2 = {box}   (box depth: always ≥ tail)")

    ax.set_xlim(-0.4, 9.4)
    ax.set_ylim(-3.1, 2.65)
    _save(fig, "hover_tail_steps")


def fig_itinerary_reservation() -> None:
    """One round-trip itinerary: what it reserves at each pad, and for how long."""
    # Geometry from a real planned itinerary (hub -> customer 2 km away, turnaround_s=180):
    # (t_start, t_end, z_lo, z_hi, label_key). The dwell runs 183.5 s, not 180 — the return's
    # realized takeoff slipped past the nominal turnaround, which is exactly why the box is
    # sized from both legs' results rather than from the request.
    CUST = "#5b9bd5"
    pads = [(0.0, 28.5, 0.0, 125.0, BLUE),      # hub column: leg 1 takeoff
            (84.0, 112.5, 0.0, 125.0, CUST),    # customer column: leg 1 descent
            (112.5, 296.0, 0.0, 5.0, GREEN),    # customer GROUND BOX: parked
            (296.0, 324.5, 0.0, 125.0, CUST),   # customer column: leg 2 climb
            (380.0, 408.5, 0.0, 125.0, BLUE)]   # hub column: leg 2 landing
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    for t0, t1, z0, z1, color in pads:
        ax.add_patch(Rectangle((t0, z0), t1 - t0, z1 - z0, fc=color, ec="white", lw=1.4,
                               alpha=0.9, zorder=3))
        ax.text((t0 + t1) / 2, z1 + 4, f"{t1 - t0:.0f}s", ha="center", fontsize=8.5, color=color)
    # Two flown legs at cruise altitude; the gap between them is the dwell, which is NOT flown.
    for t0, t1 in ((16.0, 84.0), (312.0, 380.0)):
        ax.plot([t0, t1], [75.0, 75.0], color=RAW, lw=1.6, ls="--", zorder=4)
    ax.axhline(5.0, color=GREEN, lw=0.8, ls=":")
    ax.text(-12, 8, "ground_box_height_m", fontsize=8, color=GREEN, va="bottom", ha="left")
    ax.annotate("aircraft parked: another flight may overfly,\nbut none may land here",
                xy=(258, 5), xytext=(258, 46), ha="center", fontsize=8.5, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("altitude (m)")
    ax.set_ylim(-6, 151)
    ax.set_xlim(-20, 470)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE, label="hub column (full height)"),
                       Rectangle((0, 0), 1, 1, fc=CUST, label="customer column: descent / climb"),
                       Rectangle((0, 0), 1, 1, fc=GREEN, label="customer GROUND BOX: parked"),
                       plt.Line2D([], [], color=RAW, ls="--", label="flown centerline")],
              loc="upper center", ncol=4, fontsize=8.5, frameon=False)
    ax.set_title("One round-trip itinerary: what it reserves, and for how long\n"
                 "the full column is held only while the aircraft sweeps it",
                 fontsize=11.5, fontweight="bold", loc="left")
    _save(fig, "itinerary_reservation")


def fig_sipp_safe_intervals() -> None:
    """sipp: per-cell safe intervals (left) and safe-interval successor expansion (right)."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axl.set_title("Safe intervals for one hex cell", fontsize=10.5, color=INK)
    axl.axis("off")
    w0, w1 = 0.0, 14.0
    axl.plot([w0, w1], [2.0, 2.0], color=INK, lw=1.0, zorder=1)
    for s in range(int(w0), int(w1) + 1):
        axl.plot([s, s], [1.95, 2.05], color=GRID, lw=0.8)
    axl.text((w0 + w1) / 2, 1.5, "step →   over the window [ws0, ws1]", ha="center", va="top", fontsize=8.5, color=INK)
    for a, b in ((3, 5), (9, 11)):
        axl.add_patch(Rectangle((a, 2.12), b - a, 0.5, facecolor=RED, alpha=0.6, edgecolor=INK, lw=1.0))
    axl.text(3, 2.78, "blocked spans (committed corridor + column claims)", fontsize=8.5, color=RED, va="bottom")
    for a, b in ((0, 3), (5, 9), (11, 14)):
        axl.add_patch(Rectangle((a, 1.28), b - a, 0.45, facecolor=GREEN, alpha=0.4, edgecolor=GREEN, lw=1.2))
    axl.text(0, 0.98, "free intervals SIPP searches — the complement over the window", fontsize=8.5, color=GREEN, va="top")
    axl.set_xlim(-0.6, 14.8)
    axl.set_ylim(0.4, 3.2)

    axr.set_title("Safe-interval successor expansion", fontsize=10.5, color=INK)
    axr.axis("off")
    sx, sy = 0.0, 2.0
    axr.add_patch(Rectangle((sx - 0.7, sy - 0.35), 1.7, 0.7, facecolor="#ebf3fb", edgecolor=BLUE, lw=1.6))
    axr.text(sx + 0.15, sy, "state\n(cell, interval)", ha="center", va="center", fontsize=8, color=BLUE)
    for i, ny in enumerate((3.0, 2.0, 1.0)):
        axr.add_patch(Rectangle((3.6, ny - 0.22), 1.4, 0.44, facecolor="#f0fff4", edgecolor=GREEN, lw=1.2))
        axr.text(4.3, ny, f"nbr {i + 1} free iv", ha="center", va="center", fontsize=7, color=GREEN)
        axr.annotate("", xy=(3.6, ny), xytext=(sx + 1.0, sy), arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    axr.text(4.3, 3.6, "one successor per reachable neighbour interval\n(pre-move hover folded in)", ha="center", fontsize=7.5, color=INK)
    axr.annotate("", xy=(sx + 0.15, sy + 1.35), xytext=(sx + 0.15, sy + 0.4), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    axr.annotate("", xy=(sx + 0.15, sy - 1.35), xytext=(sx + 0.15, sy - 0.4), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    axr.text(sx + 0.35, sy + 1.4, "L+1 rung", fontsize=7.5, color=ORANGE, va="bottom")
    axr.text(sx + 0.35, sy - 1.4, "L−1 rung (both levels clear across the climb window)", fontsize=7.5, color=ORANGE, va="top")
    axr.set_xlim(-1.4, 6.4)
    axr.set_ylim(0.2, 4.0)

    fig.suptitle("SIPP — safe intervals from the claim arena, expanded interval-by-interval", fontsize=11.5, color=INK, y=1.0)
    _save(fig, "sipp_safe_intervals")


def fig_lns_anytime_loop() -> None:
    """lns.solver.run_lns + state.try_repair: destroy→repair→accept-iff-cheaper, monotone curve."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})

    axl.set_title("One iteration = one ledger transaction", fontsize=10.5, color=INK)
    axl.axis("off")
    axl.set_xlim(0, 10)
    axl.set_ylim(0, 10)
    _box(axl, 5, 9.2, "pick operator  (adaptive weights)", fc="#ebf3fb", ec=BLUE)
    _box(axl, 5, 7.4, "DESTROY: tombstone victims\n(release_many)", fc="#fdf0e6", ec=ORANGE)
    _box(axl, 5, 5.6, "REPAIR: replan victims in order\n(shortcut / A* / SIPP)", fc="#fdf0e6", ec=ORANGE)
    _box(axl, 5, 3.8, "conflict-free  AND  cheaper?", ec=INK)
    _box(axl, 2.1, 1.7, "ADOPT\n(commit repair)", fc="#f0fff4", ec=GREEN, tc=GREEN)
    _box(axl, 7.9, 1.7, "REVERT\n(rewind: re-commit\nold volumes)", fc="#fff5f5", ec=RED, tc=RED)
    for y0, y1 in ((8.7, 8.0), (6.9, 6.2), (5.1, 4.4)):
        axl.annotate("", xy=(5, y1), xytext=(5, y0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    axl.annotate("", xy=(2.6, 2.3), xytext=(4.2, 3.3),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))
    axl.text(2.6, 3.0, "yes", fontsize=8, color=GREEN, ha="center")
    axl.annotate("", xy=(7.4, 2.3), xytext=(5.8, 3.3),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    axl.text(7.4, 3.0, "no", fontsize=8, color=RED, ha="center")
    axl.annotate("", xy=(5.2, 8.9), xytext=(2.1, 2.4),
                 arrowprops=dict(arrowstyle="->", color=GRID, lw=1.2,
                                 connectionstyle="arc3,rad=-0.42"))
    axl.text(0.7, 6.0, "next iteration\n(seed = new\nSeedSequence)", fontsize=7.5, color=GRID,
             ha="center", rotation=90, va="center")

    axr.set_title("Anytime incumbent — monotone, stoppable at any iteration", fontsize=10.5, color=INK)
    rng = np.random.default_rng(5)
    cost = [100.0]
    accepted = []
    for i in range(46):
        if rng.random() < 0.32:
            cost.append(cost[-1] - rng.uniform(1.0, 7.0))
            accepted.append(i + 1)
        else:
            cost.append(cost[-1])
    axr.step(range(len(cost)), cost, where="post", color=BLUE, lw=2.0, zorder=2)
    axr.plot(accepted, [cost[i] for i in accepted], "o", color=GREEN, ms=5, zorder=3,
             label="accepted (cost drops)")
    axr.plot([i for i in range(1, len(cost)) if i not in accepted],
             [cost[i] for i in range(1, len(cost)) if i not in accepted], "x", color=RAW, ms=5,
             zorder=3, label="rejected (revert; flat)")
    axr.set_xlabel("iteration", fontsize=9, color=INK)
    axr.set_ylabel("incumbent cost", fontsize=9, color=INK)
    axr.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)
    axr.text(1, cost[-1] + 1.5, "never increases — a rejected repair leaves the ledger untouched",
             fontsize=8.5, color=INK)
    axr.grid(True, color=HEXGRID, lw=0.6, zorder=0)

    fig.suptitle("LNS anytime loop — accept only a conflict-free, strictly cheaper repair",
                 fontsize=11.5, color=INK, y=1.0)
    _save(fig, "lns_anytime_loop")


def fig_lns_destroy_operators() -> None:
    """lns.neighborhood: agent-based virtual-timeline walk vs map-based hex BFS destroy operators."""
    R = 1.0
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.0, 5.4))

    axl.set_title("agent_based — random walk on one flight, restricted to\n"
                  "moves that can still beat the incumbent arrival", fontsize=10, color=INK)
    axl.set_aspect("equal")
    axl.axis("off")
    goal = (6, 0)
    for q in range(-1, 8):
        for r in range(-2, 3):
            cx, cy = _axial_to_xy(q, r, R)
            if _hex_dist((q, r), goal) > 7:
                continue
            axl.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                         facecolor="white", edgecolor=HEXGRID, lw=0.8, zorder=0))
    walk = [(0, 0), (1, 0), (2, -1), (3, -1), (4, 0), (5, 0)]
    arrival = 8
    for k, cell in enumerate(walk):
        cx, cy = _axial_to_xy(*cell, R)
        # a move is legal only while t+1 + steps_to(goal) < arrival_step (shrinking budget cone)
        slack = arrival - (k + _hex_dist(cell, goal))
        fc = "#ebf3fb" if slack > 0 else "#fff5f5"
        axl.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                     facecolor=fc, edgecolor=BLUE, lw=1.3, zorder=1))
        axl.text(cx, cy + 0.32, f"t={k}", ha="center", fontsize=7, color=INK)
    wx = [_axial_to_xy(*c, R)[0] for c in walk]
    wy = [_axial_to_xy(*c, R)[1] for c in walk]
    axl.plot(wx, wy, color=BLUE, lw=2.2, marker="o", ms=4, zorder=2)
    sx, sy = _axial_to_xy(*walk[0], R)
    axl.annotate("seed\n(most-delayed flight)", xy=(sx, sy + 0.5), xytext=(sx - 0.4, sy + 2.2),
                 ha="center", fontsize=7.5, color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1))
    gx, gy = _axial_to_xy(*goal, R)
    axl.add_patch(RegularPolygon((gx, gy), numVertices=6, radius=R, orientation=0,
                                 facecolor="#edf2f7", edgecolor=INK, lw=1.4, zorder=1))
    axl.text(gx, gy, "goal", ha="center", va="center", fontsize=7.5, color=INK)
    for cell, col in (((2, -1), ORANGE), ((4, 0), GREEN)):
        cx, cy = _axial_to_xy(*cell, R)
        axl.plot([cx + 0.28], [cy - 0.28], "*", color=col, ms=12, zorder=4)
    axl.text((sx + gx) / 2, -4.0, "walk start ∈ [unimpeded launch, arrival); each move must keep "
             "t+1+dist(goal) < arrival\n★ = owner of a claim the walk hits → collected as a victim",
             ha="center", va="top", fontsize=7.5, color=INK)
    axl.set_ylim(-5.0, 4.2)

    axr.set_title("map_based — BFS outward from a random contention cell,\n"
                  "collecting claimants of each contended cell reached", fontsize=10, color=INK)
    axr.set_aspect("equal")
    axr.axis("off")
    start = (3, 1)
    contended = {(3, 1), (4, 0), (2, 2), (5, 1), (1, 2)}
    for q in range(0, 7):
        for r in range(-1, 4):
            cx, cy = _axial_to_xy(q, r, R)
            ring = _hex_dist((q, r), start)
            if ring > 3:
                continue
            fc = ("#dbeafe", "#e8f0fb", "#f2f6fc", "white")[min(ring, 3)]
            if (q, r) in contended:
                fc = "#fdf0e6"
            axr.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                         facecolor=fc, edgecolor=HEXGRID, lw=0.8, zorder=1))
            if (q, r) in contended:
                axr.plot([cx], [cy], "*", color=ORANGE, ms=13, zorder=3)
    scx, scy = _axial_to_xy(*start, R)
    axr.add_patch(RegularPolygon((scx, scy), numVertices=6, radius=R, orientation=0,
                                 facecolor="none", edgecolor=RED, lw=2.2, zorder=2))
    axr.text(scx, scy - 1.5, "start = random\ncontention cell", ha="center", va="top", fontsize=7.5,
             color=RED)
    for ring, lbl in ((1, "BFS ring 1"), (2, "ring 2"), (3, "ring 3")):
        ex, ey = _axial_to_xy(start[0] + ring, start[1], R)
        axr.text(ex, ey + 0.75, lbl, ha="center", fontsize=7, color=BLUE)
    axr.text(scx, scy + 2.55, "★ contended cell → outward-in-time sweep (δ = 0, ±1, …)\n"
             "collects every movable claimant", ha="center", fontsize=7.5, color=INK)
    axr.set_ylim(-2.8, 4.6)

    fig.suptitle("LNS destroy operators — how each grows a neighborhood to re-plan",
                 fontsize=11.5, color=INK, y=1.0)
    _save(fig, "lns_destroy_operators")


def fig_lns_drop_vs_sync() -> None:
    """lns.parallel: SYNC per-round barrier (idle lanes) vs DROP apply-on-arrival (no idle)."""
    fig, (axt, axb) = plt.subplots(2, 1, figsize=(11.2, 6.2), sharex=True)
    m = 3
    lanes = [2.5, 1.5, 0.5]

    def task(ax, lane, x0, dur, color, edge=INK):
        ax.add_patch(Rectangle((x0, lane - 0.28), dur, 0.56, facecolor=color, alpha=0.75,
                               edgecolor=edge, lw=1.2, zorder=2))

    axt.set_title("SYNC — barrier per round: dispatch m, wait all, apply best-of-m, discard m−1",
                  fontsize=10.5, color=INK)
    rounds = [(0.0, [1.4, 2.6, 1.9]), (2.9, [2.2, 1.6, 2.0]), (5.2, [1.7, 2.3, 1.5])]
    for r0, durs in rounds:
        barrier = r0 + max(durs) + 0.1
        best = int(np.argmax(durs)) if False else int(np.argmin(durs))  # pick one "winner"
        best = 1
        for j, dur in enumerate(durs):
            task(axt, lanes[j], r0, dur, BLUE if j == best else RAW)
            if r0 + dur < barrier:  # idle wait until the barrier
                axt.add_patch(Rectangle((r0 + dur, lanes[j] - 0.28), barrier - (r0 + dur), 0.56,
                                        facecolor="none", edgecolor=GRID, lw=0.9, ls=":", zorder=1,
                                        hatch="///"))
            if j == best:
                axt.plot([r0 + dur], [lanes[j]], "*", color=GREEN, ms=13, zorder=4)
            else:
                axt.text(r0 + dur - 0.2, lanes[j], "✕", color=RED, ha="center", va="center",
                         fontsize=9, zorder=4)
        axt.axvline(barrier, color=INK, lw=1.4, ls="--", zorder=3)
    axt.text(0.05, 3.35, "hatched = worker idle at the barrier   ★ applied best   ✕ discarded",
             fontsize=8, color=INK)
    axt.set_ylim(0, 3.6)
    axt.set_yticks(lanes)
    axt.set_yticklabels([f"w{w}" for w in range(m)], fontsize=8)

    axb.set_title("DROP — no barrier: apply on arrival, re-dispatch immediately (no lane idles)",
                  fontsize=10.5, color=INK)
    schedule = [(0, 0.0, 1.4, "clean"), (1, 0.0, 2.6, "overwrite"), (2, 0.0, 1.9, "clean"),
                (0, 1.4, 1.8, "discard"), (2, 1.9, 1.5, "clean"), (1, 2.6, 1.7, "clean"),
                (0, 3.2, 2.1, "clean"), (2, 3.4, 1.9, "overwrite"), (1, 4.3, 1.6, "clean")]
    verdict_col = {"clean": GREEN, "overwrite": ORANGE, "discard": RED}
    for w, x0, dur, verdict in schedule:
        task(axb, lanes[w], x0, dur, "#cbd5e0")
        axb.plot([x0 + dur], [lanes[w]], "o", color=verdict_col[verdict], ms=6, zorder=4)
    axb.text(0.05, 3.35, "result arrives against a STALE base_version → "
             "clean (merge) · overwrite (whole soln still wins) · discard",
             fontsize=8, color=INK)
    axb.set_ylim(0, 3.6)
    axb.set_yticks(lanes)
    axb.set_yticklabels([f"w{w}" for w in range(m)], fontsize=8)
    axb.set_xlabel("wall clock  →", fontsize=9, color=INK)
    axb.set_xlim(-0.15, 8.2)

    fig.suptitle("Parallel LNS scheduling — SYNC buys wall clock, DROP converts it to accepts",
                 fontsize=11.5, color=INK, y=0.99)
    _save(fig, "lns_drop_vs_sync")


def fig_od_hop_ellipse() -> None:
    """colgen network/dp_kernel/pricing: the O-D hop-ellipse corridor.

    A priced route stays within ``shortest + overrun`` summed hops, so the reachable cells are
    exactly ``hex_dist(o, c) + hex_dist(c, d) <= shortest + overrun`` — the hop budget IS the
    corridor radius. ``overrun`` = ``params.max_air_overrun_hops`` (0 pins the geodesic band).
    """
    R = 1.0
    origin, dest = (0, 0), (6, 0)
    overrun = 2
    shortest = _hex_dist(origin, dest)
    radius = shortest + overrun
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.set_aspect("equal")
    ax.axis("off")
    for q in range(-3, 10):
        for r in range(-5, 6):
            if _hex_dist(origin, (q, r)) > radius:
                continue
            cx, cy = _axial_to_xy(q, r, R)
            d = _hex_dist(origin, (q, r)) + _hex_dist((q, r), dest)
            if d <= shortest:
                fc = "#fdf0e6"          # geodesic band (d == shortest)
            elif d <= radius:
                fc = "#ebf3fb"          # inside the overrun corridor
            else:
                fc = "white"
            ax.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                        facecolor=fc, edgecolor=HEXGRID, lw=0.8, zorder=1))
    for cell, name, col in ((origin, "O", BLUE), (dest, "D", ORANGE)):
        cx, cy = _axial_to_xy(*cell, R)
        ax.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                    facecolor=col, edgecolor=INK, lw=1.6, zorder=3))
        ax.text(cx, cy, name, ha="center", va="center", fontsize=12, color="white", weight="bold",
                zorder=4)
    ax.plot([], [], "s", color="#fdf0e6", markeredgecolor=HEXGRID,
            label="geodesic cells  (d = shortest)")
    ax.plot([], [], "s", color="#ebf3fb", markeredgecolor=HEXGRID,
            label=f"overrun corridor  (shortest < d ≤ shortest+{overrun})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5, frameon=False)
    ax.set_title("O-D hop-ellipse — priced cells satisfy hex_dist(O,c) + hex_dist(c,D) ≤ "
                 "shortest + overrun\n(the hop budget IS the corridor radius; foreign keep-out is "
                 "removed separately)", fontsize=10.5, color=INK, pad=8)
    _save(fig, "od_hop_ellipse")


def fig_pricing_dag() -> None:
    """colgen dp_kernel._price_dag / network: layered cell×step space-time DAG, parity-swapped tables."""
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.axis("off")
    n_steps, cells = 6, [3.0, 2.0, 1.0, 0.0]
    dx = 1.9
    # parity bands: even steps use table A, odd steps table B (swapped once per step)
    for s in range(n_steps):
        band = "#ebf3fb" if s % 2 == 0 else "#fdf0e6"
        ax.add_patch(Rectangle((s * dx - 0.55, -0.7), 1.1, 4.4, facecolor=band, alpha=0.5,
                               edgecolor="none", zorder=0))
        ax.text(s * dx, 3.95, f"step {s}\ntbl {'A' if s % 2 == 0 else 'B'}", ha="center",
                fontsize=7.5, color=INK)
    reach = {0: [1], 1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2], 5: [1]}
    for s, rows in reach.items():
        for c in rows:
            x, y = s * dx, cells[c]
            ax.add_patch(Circle((x, y), 0.16, facecolor="white", edgecolor=INK, lw=1.2, zorder=3))
    def arc(s0, c0, c1, color, lw=1.2, z=2):
        ax.annotate("", xy=(s0 * dx + dx, cells[c1]), xytext=(s0 * dx, cells[c0]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw, shrinkA=6, shrinkB=6),
                    zorder=z)
    # first arcs (origin/root → layer 1) in red; internal in grey; last arcs (→ dest) in green
    arc(0, 1, 1, RED, 1.8)
    arc(0, 1, 2, RED, 1.8)
    for s, (c0, c1) in ((1, (1, 1)), (1, (1, 2)), (1, (2, 1)), (1, (2, 2)),
                        (2, (1, 1)), (2, (2, 2)), (3, (1, 1)), (3, (2, 2))):
        arc(s, c0, c1, GRID)
    arc(4, 1, 1, GREEN, 1.8)
    arc(4, 2, 1, GREEN, 1.8)
    ax.plot([0], [cells[1]], "o", color=RED, ms=9, zorder=4)
    ax.text(-0.35, cells[1], "root\n(origin,\nseeded at\nstep start)", ha="right", va="center",
            fontsize=7.5, color=RED)
    dxp, dyp = 5 * dx, cells[1]
    ax.add_patch(RegularPolygon((dxp, dyp), numVertices=6, radius=0.22, orientation=0,
                                facecolor=GREEN, edgecolor=INK, lw=1.2, zorder=4))
    ax.text(dxp + 0.35, dyp, "sink\n(dest)", ha="left", va="center", fontsize=7.5, color=GREEN)
    ax.plot([], [], color=RED, lw=1.8, label="first arc (origin role)")
    ax.plot([], [], color=GRID, lw=1.2, label="internal arc")
    ax.plot([], [], color=GREEN, lw=1.8, label="last arc (dest role)")
    ax.legend(loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    ax.set_title("Pricing DAG — cell×step nodes, hop arcs by role; two dominance tables swap by\n"
                 "step parity (never compare labels at different steps); roots seeded before arcs "
                 "write s+1", fontsize=10.5, color=INK, pad=8)
    ax.set_xlim(-1.8, 11.0)
    ax.set_ylim(-0.9, 4.4)
    _save(fig, "pricing_dag")


def fig_label_dp_dominance() -> None:
    """colgen dp_kernel: coexisting labels per (cell, hop) keyed by the `recent` tail; window = depth."""
    R = 1.0
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    axl.set_title("`recent` = last min(hop+1, depth) cells of the path\n"
                  "(depth = revisit window width − 1)", fontsize=10, color=INK)
    axl.set_aspect("equal")
    axl.axis("off")
    for q in range(-1, 8):
        for r in range(-2, 3):
            cx, cy = _axial_to_xy(q, r, R)
            axl.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                         facecolor="white", edgecolor=HEXGRID, lw=0.7, zorder=0))
    depth = 3
    path = [(0, 0), (1, 0), (2, -1), (3, 0), (4, 1), (5, 1), (6, 1)]
    xs = [_axial_to_xy(*c, R)[0] for c in path]
    ys = [_axial_to_xy(*c, R)[1] for c in path]
    axl.plot(xs, ys, color=BLUE, lw=2.0, marker="o", ms=4, zorder=2)
    for c in path[-depth:]:              # the recent tail: last `depth` cells, part of the key
        cx, cy = _axial_to_xy(*c, R)
        axl.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=R, orientation=0,
                                     facecolor="#ebf3fb", edgecolor=BLUE, lw=1.8, zorder=1))
    tx, ty = _axial_to_xy(*path[-1], R)
    axl.text(tx, ty + 0.85, "(cell c, hop k)", ha="center", fontsize=8, color=INK)
    hx, hy = _axial_to_xy(*path[-2], R)
    axl.text((hx + tx) / 2, ty - 1.7, f"shaded = recent tail (last {depth} cells)\n"
             "→ this label's dominance key", ha="center", va="top", fontsize=8, color=BLUE)
    ox, oy = _axial_to_xy(*path[0], R)
    axl.text(ox, oy - 1.4, "origin", ha="center", va="top", fontsize=7.5, color=INK)

    axr.set_title("Dominance key splits one (cell, hop) into many labels", fontsize=10, color=INK)
    axr.axis("off")
    axr.set_xlim(0, 10)
    axr.set_ylim(0, 10)
    _box(axr, 5, 8.8, "key = (cell, recent[0:depth], origin_paid_rows, first_hop)",
         fc="#edf2f7", fs=8)
    chips = [("recent=(c, e0, d0)", BLUE, 7.0), ("recent=(c, e1, d1)", ORANGE, 5.6),
             ("recent=(c, e2, d2)", GREEN, 4.2)]
    for txt, col, y in chips:
        _box(axr, 5, y, txt + "  first_hop=…", ec=col, tc=col, fs=8)
    axr.annotate("", xy=(5, 7.6), xytext=(5, 8.35), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    axr.text(5, 2.9, "distinct keys ⇒ none dominates the others\n"
             "≈ 34 labels per (cell, hop)  (LABEL_MULTIPLICITY)\n"
             "wider revisit window ⇒ deeper key ⇒ more labels",
             ha="center", va="top", fontsize=8.5, color=INK)

    fig.suptitle("Label-DP dominance — window width IS the dominance-key depth",
                 fontsize=11.5, color=INK, y=1.0)
    _save(fig, "label_dp_dominance")


def fig_completion_envelope() -> None:
    """colgen pricing.completion_envelope / can_compete: keep a label if SOME hop count could win."""
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    hops = np.arange(1, 22)
    max_air_hops = 16
    # optimistic best reduced cost achievable at each hop count:
    #   benefit - pi_f - delay_lb(hops) + max_negative_credit   (delay_lb rises with hops)
    delay_lb = 0.7 * (hops - 1)
    optimistic = 9.0 - delay_lb + 2.0 * np.exp(-0.25 * (hops - 6) ** 2)
    incumbent = 3.0
    inside = hops <= max_air_hops
    ax.axhline(incumbent, color=RED, lw=1.6, ls="--", zorder=2)
    ax.text(21, incumbent + 0.15, "incumbent RC", ha="right", va="bottom", fontsize=8.5, color=RED)
    ax.bar(hops[inside], optimistic[inside], width=0.7, color="#cbd5e0", edgecolor=INK, lw=0.6,
           zorder=1)
    can = inside & (optimistic >= incumbent)
    ax.bar(hops[can], optimistic[can], width=0.7, color=GREEN, alpha=0.75, edgecolor=INK, lw=0.6,
           zorder=3, label="can compete (kept)")
    ax.bar(hops[~inside], optimistic[~inside], width=0.7, color="white", edgecolor=GRID, lw=0.6,
           ls=":", zorder=1)
    ax.axvline(max_air_hops + 0.5, color=ORANGE, lw=1.6, zorder=4)
    ax.text(max_air_hops + 0.6, optimistic.max() * 0.92, "cap at max_air_hops\n"
            "(entries past the ceiling\ndescribe completions the\nsearch cannot make)",
            ha="left", va="top", fontsize=8, color=ORANGE)
    ax.set_xlabel("total hops of the completion", fontsize=9, color=INK)
    ax.set_ylabel("optimistic reduced cost", fontsize=9, color=INK)
    ax.set_xticks(hops[::2])
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)
    ax.set_title("Completion envelope — a label stays alive as soon as ANY hop count in range\n"
                 "could beat the incumbent; the whole label is pruned only when none can",
                 fontsize=10.5, color=INK, pad=8)
    ax.set_ylim(0, optimistic.max() + 1.5)
    _save(fig, "completion_envelope")


def fig_cg_loop() -> None:
    """colgen solver.solve: seed/ladder/bootstrap init, then master LP → price → add columns loop."""
    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)

    ax.text(2.0, 9.4, "INITIAL POOL", ha="center", fontsize=9, color=INK, weight="bold")
    _box(ax, 2.0, 8.3, "geodesic seed per flight", fc="#ebf3fb", ec=BLUE, fs=8)
    _box(ax, 2.0, 6.9, "departure ladder\n(pure clock shifts —\narithmetic, no DP)", fc="#ebf3fb",
         ec=BLUE, fs=8)
    _box(ax, 2.0, 5.2, "bootstrap variants\n(rank roots by score)", fc="#ebf3fb", ec=BLUE, fs=8)
    for y0, y1 in ((7.9, 7.5), (6.2, 5.9)):
        ax.annotate("", xy=(2.0, y1), xytext=(2.0, y0), arrowprops=dict(arrowstyle="->", color=BLUE,
                    lw=1.3))
    ax.annotate("", xy=(5.5, 6.1), xytext=(3.5, 5.2), arrowprops=dict(arrowstyle="->", color=INK,
                lw=1.4))

    _box(ax, 6.6, 6.3, "master LP\n→ duals π", fc="#fdf0e6", ec=ORANGE)
    _box(ax, 10.0, 6.3, "price sweep over\nper-flight DAGs\n(‖ workers)", fc="#fdf0e6", ec=ORANGE)
    _box(ax, 10.0, 3.3, "add columns with\nreduced cost < 0", fc="#fdf0e6", ec=ORANGE)
    _box(ax, 6.6, 3.3, "update UB & gap", fc="#fdf0e6", ec=ORANGE)
    ax.annotate("", xy=(8.7, 6.3), xytext=(8.0, 6.3), arrowprops=dict(arrowstyle="->", color=INK,
                lw=1.4))
    ax.annotate("", xy=(10.0, 4.0), xytext=(10.0, 5.7), arrowprops=dict(arrowstyle="->", color=INK,
                lw=1.4))
    ax.annotate("", xy=(8.0, 3.3), xytext=(9.0, 3.3), arrowprops=dict(arrowstyle="->", color=INK,
                lw=1.4))
    ax.annotate("", xy=(6.6, 5.7), xytext=(6.6, 4.0), arrowprops=dict(arrowstyle="->", color=INK,
                lw=1.4))
    ax.text(5.9, 4.85, "gap > tol\n& time left", fontsize=7.5, color=INK, ha="right")

    _box(ax, 12.6, 3.3, "final restricted-\nmaster IP + repair\n(ip_reserve_s tail)", fc="#f0fff4",
         ec=GREEN, tc=GREEN)
    ax.annotate("", xy=(11.4, 3.3), xytext=(11.0, 3.3), arrowprops=dict(arrowstyle="->",
                color=GREEN, lw=1.4))
    ax.text(11.2, 4.15, "converged /\nbound / timeout", fontsize=7.5, color=GREEN, ha="center")

    ax.text(7.0, 0.9, "A finished sweep is answer-identical serial or parallel; a sweep that hits "
            "pricing_deadline is not\n(a pool gets further through pricing_order — more pricing in "
            "the same budget, not the same answer)", ha="center", va="top", fontsize=8, color=INK)
    ax.set_title("Column-generation loop — build a warm pool, then price against LP duals until the "
                 "gap closes", fontsize=10.5, color=INK, pad=8)
    _save(fig, "cg_loop")


def fig_pricing_pool_schedule() -> None:
    """colgen pricing_pool: longest-completed-prefix (index order) and the serial W(W-1)/2 launch ramp."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.0, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})

    axl.set_title("Accepted set = longest completed PREFIX of pricing_order\n"
                  "(keep the contiguous prefix; discard everything at/after the first timeout)",
                  fontsize=9.5, color=INK)
    deadline = 6.0
    n = 9
    finish = [1.2, 2.0, 2.7, 3.1, 6.8, 4.0, 4.5, 7.4, 5.2]   # completion time by index
    first_gap = next(i for i, f in enumerate(finish) if f > deadline)
    for i, f in enumerate(finish):
        kept = i < first_gap
        color = GREEN if kept else RED
        axl.barh(n - 1 - i, min(f, deadline + 0.9), height=0.62,
                 color=color, alpha=0.35 if not kept else 0.7, edgecolor=INK, lw=0.8, zorder=2)
        axl.plot([f], [n - 1 - i], "o", color=color, ms=6, zorder=3)
        tag = "kept" if kept else ("first timeout" if i == first_gap else "discarded (after gap)")
        axl.text(0.1, n - 1 - i, f"flight {i}", va="center", ha="left", fontsize=7.5, color=INK,
                 zorder=4)
        axl.text(min(f, deadline + 0.9) + 0.15, n - 1 - i, tag, va="center", fontsize=7,
                 color=color)
    axl.axvline(deadline, color=INK, lw=1.6, ls="--", zorder=1)
    axl.text(deadline, n + 0.1, "pricing_deadline\n(one absolute wall clock)", ha="center",
             va="bottom", fontsize=8, color=INK)
    axl.text(0.1, -0.9, "flight 5 finished early but sits AFTER the first gap → discarded "
             "(never a set with holes)", fontsize=7.5, color=RED)
    axl.set_ylim(-1.4, n + 1.2)
    axl.set_xlim(0, deadline + 2.6)
    axl.set_yticks([])
    axl.set_xlabel("wall clock  →", fontsize=8.5, color=INK)

    axr.set_title("Worker launch is parent-SERIAL:\nidle worker-seconds grow as W(W−1)/2",
                  fontsize=9.5, color=INK)
    W = 5
    spawn = 1.0
    for w in range(W):
        axr.add_patch(Rectangle((0, W - 1 - w - 0.3), w * spawn, 0.6, facecolor="none",
                                edgecolor=GRID, lw=1.0, ls=":", hatch="///", zorder=1))
        axr.add_patch(Rectangle((w * spawn, W - 1 - w - 0.3), 3.0, 0.6, facecolor=BLUE, alpha=0.6,
                                edgecolor=INK, lw=1.0, zorder=2))
        axr.text(-0.15, W - 1 - w, f"w{w}", ha="right", va="center", fontsize=8, color=INK)
    axr.text(W * spawn * 0.5, -0.7, "hatched = waiting for earlier spawns\n"
             "Σ idle = 0+1+…+(W−1) = W(W−1)/2 spawn-costs", ha="center", va="top", fontsize=8,
             color=INK)
    axr.plot([], [], color=BLUE, lw=6, alpha=0.6, label="pricing")
    axr.set_xlim(-0.6, W * spawn + 3.4)
    axr.set_ylim(-1.6, W)
    axr.set_yticks([])
    axr.set_xlabel("wall clock  →", fontsize=8.5, color=INK)

    fig.suptitle("Parallel pricing pool — determinism (index-order prefix) and the serial-launch "
                 "cost", fontsize=11.0, color=INK, y=1.01)
    _save(fig, "pricing_pool_schedule")


def _certificate_example():
    """Build the certificate-reuse example and assert cached/cold claim parity."""
    cfg = SimConfig(
        dt_s=4.0,
        nominal_speed_mps=30.0,
        flight_levels_m=(100.0,),
        horizon_s=7200.0,
        region_size_m=(60_000.0, 30_000.0),
        terminal_airspace_always_active=True,
    )
    radius = hg.circumradius(cfg)
    path = ((-3, 0), (-2, 0), (-1, 0), (0, 0), (0, 1), (1, 1), (2, 1), (3, 1))

    def point(cell):
        """Return the ground-level world coordinate for one axial cell."""
        return np.r_[hg.hex_center(*cell, radius), cfg.ground_level_m]

    request = FlightRequest(9001, point(path[0]), point(path[-1]), 0.0)
    terms = [(point((0, 3)), Terminal("permanent", 1, radius=90.0))]
    params = ColGenParams()
    graph = build_flight_graph(request, cfg, terms, params)
    base = translate.Column(request.flight_id, 2, 0, None, None, path, 0.0)
    intent = translate.column_to_intent(base, request, cfg)
    assert intent.status is IntentStatus.ACCEPTED
    model = cost_model(cfg, params)
    base = replace(base, delay_s=model.intent_cost(intent, cfg))
    claims = column_claims(base, graph, cfg)
    shifted = replace(
        base,
        departure_step=5,
        delay_s=base.delay_s + model.ground_weight * 3 * cfg.dt_s,
    )
    shifted_claims = column_claims(shifted, graph, cfg)
    delta = shifted.departure_step - base.departure_step
    expected = frozenset(
        RowKey.cell(*row.cell_coord, row.level, row.step + delta)
        if row.kind == "cell"
        else RowKey.term(row.terminal_id, row.step + delta)
        for row in claims
    )
    cold = column_claims(shifted, build_flight_graph(request, cfg, terms, params), cfg)
    assert shifted_claims == expected == cold
    shifted_intent = translate.column_to_intent(shifted, request, cfg)
    assert shifted_intent.status is IntentStatus.ACCEPTED
    assert abs(model.intent_cost(shifted_intent, cfg) - shifted.delay_s) < 1e-8
    assert len(intent.volumes) == len(shifted_intent.volumes)
    for before, after in zip(intent.volumes, shifted_intent.volumes, strict=True):
        assert before.shape == after.shape
        assert abs(after.t_start - before.t_start - delta * cfg.dt_s) < 1e-8
        assert abs(after.t_end - before.t_end - delta * cfg.dt_s) < 1e-8
    arrival = base.departure_step + graph.takeoff_steps[0] + len(path) - 1
    windows = _column_endpoint_steps(base, graph, cfg, arrival)
    selected = path[2:5]
    rows = {
        name: {
            str(cell): sorted(
                row.step for row in collection
                if row.kind == "cell" and row.cell_coord == cell and row.level == 0
            )
            for cell in selected
        }
        for name, collection in (("base", claims), ("shifted", shifted_claims))
    }
    assert rows["base"][str((0, 0))] == [8, 9, 10, 11]
    assert rows["shifted"][str((0, 0))] == [11, 12, 13, 14]
    data = {
        "claim_count": len(claims),
        "shown_rows": rows,
        "cell_window_offsets": derive_cell_window(cfg),
        "relative_endpoint_windows": [
            (window.start - base.departure_step, window.stop - base.departure_step)
            for window in windows
        ],
    }
    assert data["claim_count"] == 201
    return cfg, base, intent, terms, data


def _certificate_box_polygon(spec: BoxSpec) -> np.ndarray:
    """Project a filed ledger box onto the horizontal plane."""
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    local = corners * np.asarray(spec.extents) / 2
    return (local @ spec.rotation().T + np.asarray(spec.center))[:, :2]


def _certificate_panel(ax, xy, width, height, title, lines, color) -> None:
    """Draw one certificate cache/validation panel in normalized coordinates."""
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.015",
                               facecolor=color, edgecolor="#D3DFE5", linewidth=1))
    ax.text(x + .025, y + height - .055, title, va="top", weight="bold", fontsize=15,
            color="#172F43")
    ax.text(x + .025, y + height - .118, lines, va="top", fontsize=12.5,
            linespacing=1.65, color="#172F43")


def _pool_timelines(ax, lanes, deadline, title) -> None:
    """Draw per-worker flight bars; each bar is ``(start, length, label, colour)``."""
    ax.set_title(title, fontsize=9.5, color=INK)
    for w, bars in enumerate(lanes):
        y = len(lanes) - 1 - w
        end = 0.0
        for start, length, label, colour in bars:
            ax.add_patch(Rectangle((start, y - 0.3), length, 0.6, facecolor=colour, alpha=0.7,
                                   edgecolor=INK, lw=0.8, zorder=2))
            ax.text(start + length / 2, y, label, ha="center", va="center", fontsize=7.5,
                    color="white" if colour != RAW else INK, zorder=3)
            end = max(end, start + length)
        ax.text(-0.15, y, f"w{w}", ha="right", va="center", fontsize=8, color=INK)
        ax.plot([end], [y], "|", color=INK, ms=12, zorder=3)
    ax.axvline(deadline, color=INK, lw=1.2, ls="--", zorder=1)
    ax.text(deadline, len(lanes) - 0.35, "deadline", ha="center", va="bottom", fontsize=7.5,
            color=INK)
    ax.set_xlim(-0.6, 12.2)
    ax.set_ylim(-0.9, len(lanes))
    ax.set_yticks([])
    ax.set_xlabel("wall clock  →", fontsize=8.5, color=INK)


def fig_pricing_pool_tail_stealing() -> None:
    """colgen pricing_pool `_Dispatch`: pricing-order queues, idle workers steal the busiest tail."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.0, 3.6), sharey=True)
    deadline = 4.6
    # Labels are pricing_order indices. w0 owns 0,3,6,7,8; w1 owns 1,4; w2 owns 2,5.
    static = [
        [(0, 1.5, "0", BLUE), (1.5, 2.0, "3", BLUE), (3.5, 1.0, "6", BLUE),
         (4.5, 2.5, "7", BLUE), (7.0, 4.0, "8", BLUE)],
        [(0, 2.0, "1", BLUE), (2.0, 1.5, "4", BLUE)],
        [(0, 1.0, "2", BLUE), (1.0, 2.0, "5", BLUE)],
    ]
    # w2 runs dry first (t=3) and takes the tail, 8; w1 (t=3.5) takes the next tail, 7.
    # w0 had 6 sent ahead of time, so it keeps it.
    stolen = [
        [(0, 1.5, "0", BLUE), (1.5, 2.0, "3", BLUE), (3.5, 1.0, "6", BLUE)],
        [(0, 2.0, "1", BLUE), (2.0, 1.5, "4", BLUE), (3.5, 0.5, "", RAW),
         (4.0, 2.5, "7", ORANGE)],
        [(0, 1.0, "2", BLUE), (1.0, 2.0, "5", BLUE), (3.0, 0.5, "", RAW),
         (3.5, 4.0, "8", ORANGE)],
    ]
    _pool_timelines(axl, static, deadline,
                    "Fixed owners: w0's queue is the sweep's critical path")
    _pool_timelines(axr, stolen, deadline,
                    "Tail stealing: each idle worker takes the busiest queue's LAST unsent flight")
    fig.text(0.5, -0.06, "Labels are pricing_order positions. Orange = stolen, and owned by the "
             "thief in later sweeps (the old owner drops its graph); grey = the thief's one cold "
             "build.\nQueues stay in pricing order and only the far end is stolen, so flights 0–6 "
             "finish by the deadline either way: the accepted prefix is unchanged.",
             ha="center", va="top", fontsize=8, color=INK)
    fig.suptitle("Parallel pricing pool — work stealing balances the slowest worker without "
                 "moving the accepted prefix", fontsize=11.0, color=INK, y=1.02)
    _save(fig, "pricing_pool_tail_stealing")


def fig_colgen_certificate_reuse() -> None:
    """Render spatial and temporal views of cached column-claim reuse with cold parity checks."""
    cfg, base, intent, terms, data = _certificate_example()
    gray, cert_ink = "#617281", "#172F43"
    blue, orange = "#1767A6", "#CE6B22"

    fig = plt.figure(figsize=(15, 7.7), facecolor="white")
    fig.suptitle("Same spatial route: reuse the validation result", fontsize=22,
                 weight="bold", color=cert_ink, y=.975)
    fig.text(.5, .918, "Departure 8 s → 20 s changes the clock; the flight's spatial shape is unchanged",
             ha="center", fontsize=13.5, color=gray)
    ax = fig.add_axes((.05, .24, .47, .60))
    radius = hg.circumradius(cfg)
    angles = np.deg2rad(30 + np.arange(6) * 60)
    for q in range(-5, 5):
        for r in range(-2, 5):
            center = hg.hex_center(q, r, radius)
            vertices = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
            ax.add_patch(Polygon(vertices, facecolor="white", edgecolor="#E1E7EC", lw=.8))
    for volume in intent.volumes:
        if isinstance(volume.shape, BoxSpec):
            ax.add_patch(Polygon(_certificate_box_polygon(volume.shape), facecolor=blue,
                                 edgecolor=blue, alpha=.19, lw=1.4))
    for center, terminal in terms:
        ax.add_patch(Circle(center[:2], terminal.radius, facecolor="#F9DDDB",
                            edgecolor="#AD514E", linestyle="--", lw=2))
        ax.text(center[0], center[1], "Permanent\nairspace", ha="center", va="center",
                fontsize=12, color="#85403F")
    xy = np.array([hg.hex_center(*cell, radius) for cell in base.cell_path])
    ax.plot(*xy.T, color=blue, lw=3, zorder=4)
    ax.scatter(*xy.T, color=blue, s=28, zorder=5)
    for name, cell in zip("ABC", base.cell_path[2:5], strict=True):
        point = hg.hex_center(*cell, radius)
        ax.annotate(name, point, xytext=(0, -28), textcoords="offset points", ha="center",
                    weight="bold", fontsize=14, color=cert_ink)
    for label, point in (("Origin", xy[0]), ("Destination", xy[-1])):
        ax.add_patch(Circle(point, cfg.effective_hover_radius_m, facecolor=blue, alpha=.15))
        ax.annotate(label, point, xytext=(0, -43), textcoords="offset points",
                    ha="center", fontsize=12, color=cert_ink)
    ax.set(xlim=(-470, 550), ylim=(-170, 475), aspect="equal")
    ax.set_axis_off()
    ax.text(.5, -.10, "Shaded polygons are actual filed corridor boxes.\n"
            "The same path, altitude, and lane choices identify the cached route.",
            ha="center", transform=ax.transAxes, fontsize=12, color=gray, linespacing=1.5)
    right = fig.add_axes((.56, .13, .40, .74))
    right.set(xlim=(0, 1), ylim=(0, 1))
    right.set_axis_off()
    _certificate_panel(right, (.025, .69), .94, .28, "First departure: validate once",
                       "Check cells, hops, endpoint / lane agreement,\n"
                       "translated geometry, detour limits, static walls.\n"
                       f"Build the union of {data['claim_count']} capacity-row IDs.", "#EAF2F9")
    _certificate_panel(right, (.025, .36), .94, .25, "Save a successful cache entry",
                       r"$K=(f, R, \ell, L_o, L_d)$" + "  (within this graph / configuration)\n"
                       r"$K\ \mapsto\ (d_0, A_0, \omega_o, \omega_d)$" + "\n"
                       "Base departure, row IDs, relative endpoint windows.", "#E9F4EF")
    _certificate_panel(right, (.025, .025), .94, .25, "Later departure: reuse + recheck",
                       "Match K; check new departure / arrival bounds.\n"
                       "Check the endpoint-window rounding guard.\n"
                       "Shift row timestamps; retain the spatial validation.", "#FFF1E5")
    for top, bottom in ((.69, .61), (.36, .275)):
        right.annotate("", (.50, bottom + .01), (.50, top - .015),
                       arrowprops=dict(arrowstyle="-|>", color=gray, lw=1.7))
    fig.text(.5, .025, "The master/IP still checks capacity conflicts with other flights for each timed alternative.",
             ha="center", color=cert_ink, fontsize=13, weight="bold")
    fig.savefig(f"{OUT}/colgen_certificate_spatial.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    fig.subplots_adjust(left=.10, right=.97, bottom=.21, top=.77, hspace=.65)
    fig.suptitle("Reuse the claim pattern by shifting its time indices", fontsize=22,
                 color=cert_ink, weight="bold", y=.97)
    fig.text(.5, .898, r"$A_{d+\Delta}=T_\Delta(A_d)$" + "     •     Δ = 3 steps = 12 seconds",
             ha="center", fontsize=17, color=cert_ink)
    fig.text(.5, .84, "One filled square = one capacity coefficient equal to 1; blank = 0",
             ha="center", fontsize=12.5, color=gray)
    cells = ((-1, 0), (0, 0), (0, 1))
    for ax, key, color, title in zip(
        axes, ("base", "shifted"), (blue, orange),
        ("Original: departure step 2 (8 s)", "Alternative: departure step 5 (20 s)"), strict=True,
    ):
        for j, cell in enumerate(cells):
            for step in range(6, 17):
                claimed = step in data["shown_rows"][key][str(cell)]
                ax.add_patch(Rectangle((step - .5, j - .35), 1, .7,
                                       facecolor=color if claimed else "#F4F7F9",
                                       edgecolor="white", lw=2))
                if claimed:
                    ax.text(step, j, "1", ha="center", va="center", color="white", fontsize=12)
        ax.set_yticks(range(3), ("Cell A", "Cell B", "Cell C"))
        ax.set(ylim=(2.65, -.7), xlim=(5.5, 16.5))
        ax.set_title(title, fontsize=14, loc="left", color=color, pad=12, weight="bold")
        ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=12)
        ax.set_xticks(range(6, 17))
        ax.tick_params(axis="x", labelbottom=True)
    axes[1].set_xlabel(r"Capacity-row time index $\tau$ (one step = 4 s)", fontsize=13, labelpad=10)
    fig.text(.5, .105, r"Cell B: $\{8,9,10,11\}\ \longrightarrow\ \{11,12,13,14\}$",
             ha="center", fontsize=17, color=cert_ink)
    fig.text(.5, .035, "Shown: three interior cells. The verified full row set also includes endpoint occupancy.\n"
             "If endpoint rounding changes the relative windows, rows are rebuilt while spatial validation is reused.",
             ha="center", fontsize=12, color=gray, linespacing=1.5)
    fig.savefig(f"{OUT}/colgen_certificate_temporal.png", dpi=160, facecolor="white")
    plt.close(fig)
    print("wrote", f"{OUT}/colgen_certificate_spatial.png")
    print("wrote", f"{OUT}/colgen_certificate_temporal.png")


def fig_cpu_preparation_builders() -> None:
    """Plot isolated preparation and matched direct-solver wall times from raw summaries.

    Parameters
    ------------
    - None: reads analysis/colgen/builder_data/summary.json.

    Return
    --------
    - output (None): writes two standalone scientific PNG figures.
    """
    import json
    from pathlib import Path

    summary = json.loads(Path("analysis/colgen/builder_data/summary.json").read_text())
    groups = summary["preparation"]
    variants = ("base", "corridor", "roles", "geometry", "endpoint", "all")
    labels = ("PR145 base", "Corridor distances", "Lazy role tags", "FP64 geometry arrays",
              "Endpoint memberships", "All four builders")
    cold = [next(g for g in groups if g["variant"] == v and g["phase"] == "cold"
                 and not g["control"]) for v in variants]
    fig, (ax, warm) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.4, 1]},
                                   constrained_layout=True)
    values = np.array([g["mean_s"] for g in cold])
    errors = np.array([[g["mean_s"]-g["min_s"] for g in cold],
                       [g["max_s"]-g["mean_s"] for g in cold]])
    bars = ax.barh(labels, values, color=[RAW, BLUE, BLUE, BLUE, BLUE, GREEN], xerr=errors,
                   capsize=3)
    ax.bar_label(bars, labels=[f"{x:.2f} s" for x in values], padding=6, fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Cold CPU preparation (seconds)", title="Each builder enabled alone",
           xlim=(0, values.max()*1.19))
    phases = ("warm", "changed", "changed_warm", "restored")
    x = np.arange(len(phases))
    for variant, shift, color in (("base", -.18, RAW), ("all", .18, GREEN)):
        selected = [next(g for g in groups if g["variant"] == variant and g["phase"] == phase
                         and not g["control"]) for phase in phases]
        warm.bar(x+shift, [g["mean_s"] for g in selected], width=.36, color=color,
                 label="PR145 base" if variant=="base" else "All builders")
    warm.set(xticks=x, xticklabels=["Same\nprices", "Changed\nprices", "Changed\nwarm", "Restored\nprices"],
             ylabel="CPU preparation (seconds)", title="Warm and changed-price calls")
    warm.legend(fontsize=9)
    fig.suptitle("Hard88 on PR145: exact preparation fingerprints preserved", fontsize=13)
    fig.text(.05, -.045, "Means and observed ranges; separate cold trials, not additive savings. "
             "Preparation only: excludes search, runtime, import and evidence hashing.", fontsize=9)
    _save(fig, "cpu_builder_preparation")
    if not summary["solves"]:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    x = np.arange(2)
    for variant, shift, color in (("base", -.18, RAW), ("all", .18, GREEN)):
        measurements = [[r["elapsed_s"] for r in summary["solves"]
                         if r["name"].startswith(f"{variant}-solve-w{workers}-")]
                        for workers in (0, 12)]
        means = np.array([np.mean(v) for v in measurements])
        errors = np.array([[np.mean(v)-min(v) for v in measurements],
                           [max(v)-np.mean(v) for v in measurements]])
        bars = ax.bar(x+shift, means, width=.36, color=color, yerr=errors, capsize=4,
                      label="PR145 base" if variant=="base" else "All builders")
        ax.bar_label(bars, fmt="%.2f s", padding=5)
    ax.set(xticks=x, xticklabels=["Serial CPU preparation", "12 synchronous CPU workers"],
           ylabel="Production solver wall time (seconds)",
           title="Hard88: same GPU integer/approach mode, matched completion")
    ax.legend()
    fig.text(.07, -.04, "Actual Metal; batch 1; cap 250,000; Gurobi 1 thread. "
             "Means/ranges, no per-flight audit JSON overhead.", fontsize=9)
    _save(fig, "cpu_builder_solver")



def fig_zeta_connectivity_comparison(forward: bool = False) -> None:
    """Draw the four declared axial connection sets before any flight-specific filtering.

    Parameters
    ------------
    - forward (bool): show positive progress along an example 17-degree OD direction.

    Return
    --------
    - output (None): writes the original or separately named forward connection PNG.
    """
    pitch = 120.0
    radius = pitch / SQRT3
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.8), constrained_layout=True)
    variants = [("Full 480 m", None, 480.0), ("240 m radius", None, 240.0),
                ("12 hex links", {1, 3}, 480.0), ("12 + 12 long links", {1, 3, 7}, 480.0)]
    for ax, (label, norms, limit) in zip(axes.flat, variants, strict=True):
        count = 0
        for q in range(-5, 6):
            for r in range(-5, 6):
                x, y = _axial_to_xy(q, r, radius)
                distance = np.hypot(x, y)
                if distance > 505:
                    continue
                ax.add_patch(RegularPolygon((x, y), 6, radius=radius, orientation=0,
                                             facecolor="white", edgecolor=HEXGRID, linewidth=.5))
                norm = q*q + q*r + r*r
                allowed = norm > 0 and distance <= limit + 1e-8 and (norms is None or norm in norms)
                if forward:
                    angle = np.deg2rad(17.0)
                    allowed = allowed and x*np.cos(angle) + y*np.sin(angle) > 1e-8
                if allowed:
                    color = ORANGE if norms is not None and norm == 7 else BLUE
                    ax.plot([0, x], [0, y], color=color, alpha=.65, lw=1)
                    ax.scatter(x, y, color=color, s=20, zorder=4)
                    count += 1
        ax.add_patch(Circle((0, 0), limit, fill=False, color=INK, ls="--", lw=1))
        ax.scatter(0, 0, c=INK, s=36, zorder=5)
        if forward:
            ax.annotate("toward destination", (480*np.cos(angle), 480*np.sin(angle)),
                        (200, -430), arrowprops={"arrowstyle": "->", "color": INK},
                        fontsize=8, color=INK)
        ax.set_title(f"{label} · {count} destinations", fontsize=12)
        ax.set_aspect("equal")
        ax.set(xlim=(-540, 540), ylim=(-540, 540), xlabel="x (m)", ylabel="y (m)")
        ax.set_xticks([-480, 0, 480])
        ax.set_yticks([-480, 0, 480])
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Forward cruise · example OD direction 17°" if forward else
                 "Connection choices at 120 m center pitch", fontsize=15)
    _save(fig, "zeta_forward_connections_20261117" if forward else "zeta_connectivity_20261117")

def fig_zeta_pricing_results(data_path: str) -> None:
    """Plot measured phase times and one actual flight from the compared schedules.

    Parameters
    ------------
    - data_path (str): JSON with per-arm timing samples and selected centerlines.

    Return
    --------
    - output (None): writes timing and route PNGs for the 100-flight comparison.
    """
    import json
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    fig, ax = plt.subplots(figsize=(10.2, 5.6), constrained_layout=True)
    labels = [arm["label"] for arm in data["arms"]]
    ys = np.arange(len(labels))
    left = np.zeros(len(labels))
    phases = [("common_seed", "Shared seed preparation", RAW),
              ("graph_seed", "Graph + seed validation", ORANGE),
              ("pricing", "Pricing", BLUE),
              ("remaining", "Master, final IP, audits, other", GREEN)]
    for key, label, color in phases:
        values = np.array([arm[key] for arm in data["arms"]])
        ax.barh(ys, values, left=left, label=label, color=color, height=.6)
        left += values
    for y, arm in zip(ys, data["arms"], strict=True):
        ax.plot(arm["totals"], [y] * len(arm["totals"]), "|", color=INK, ms=12, mew=1.4)
        ax.text(max(arm["totals"]) + 2, y, f'{np.mean(arm["totals"]):.1f} s',
                va="center", fontsize=10, color=INK)
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(a["totals"]) for a in data["arms"]) * 1.16)
    ax.set_xlabel("Elapsed seconds · total includes shared seed preparation")
    ax.set_title("100 actual flights · 12 pricing workers", loc="left", fontsize=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False)
    fig.text(.5, -.04, "* One run; other arms two runs. Marks show individual total times.",
             ha="center", fontsize=9, color=INK)
    _save(fig, "zeta_pricing_timings_20261117")

    fig_zeta_pricing_routes(data_path)


def fig_zeta_pricing_routes(
    data_path: str, output_name: str = "zeta_pricing_routes_20261117",
) -> None:
    """Compare selected centerlines with a second panel exposing overlapping Zeta routes.

    Parameters
    ------------
    - data_path (str): JSON with selected centerlines, endpoint coordinates and optional notes.
    - output_name (str): output PNG basename under context/figures.

    Return
    --------
    - output (None): writes the comparison without shifting any route coordinates.
    """
    import json
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    routes = data["routes"]
    origin = np.asarray(data["origin"], dtype=float)[:2]
    destination = np.asarray(data["destination"], dtype=float)[:2]
    direction = destination - origin
    direction /= np.linalg.norm(direction)
    perpendicular = np.array([-direction[1], direction[0]])
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 8.0), sharex=True)
    styles = [(RAW, "-", ".", 1.5, 0), (BLUE, "-", "o", 3.0, 0),
              (ORANGE, "-", ".", 1.8, 0), (GREEN, "--", "s", 1.8, 3),
              (RED, ":", "^", 1.5, 6)]
    for route, (color, linestyle, marker, width, offset) in zip(routes, styles):
        points = np.asarray(route["centerline"], dtype=float)[:, :2] - origin
        for panel, ax in enumerate(axes):
            if panel == 1 and route["label"] == "Current DP":
                continue
            ax.plot(points @ direction / 1000.0, points @ perpendicular,
                    color=color, ls=linestyle, lw=width, marker=marker, ms=4,
                    markevery=(offset, 12), markerfacecolor="white",
                    label=f'{route["label"]}: cost {route["cost"]:.2f}; departure {route["departure_s"]:.0f} s')
    for ax in axes:
        ax.axhline(0, color=GRID, ls="--", lw=.7)
        ax.set_ylabel("Lateral displacement (m)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
    axes[0].set_title(f'Actual flight {data["flight_id"]} · selected cruise centerlines', loc="left")
    axes[1].set_title("Zeta routes · closer vertical scale", loc="left", fontsize=11)
    axes[1].set_xlabel("Distance along origin–destination direction (km)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower left",
               bbox_to_anchor=(.10, .045), ncol=2)
    if data.get("route_notes"):
        fig.text(.10, .012, "\n".join(data["route_notes"]), fontsize=9, color=INK)
    fig.subplots_adjust(left=.10, right=.985, top=.95, bottom=.22, hspace=.25)
    _save(fig, output_name)


def fig_zeta_history_merge(data_path: str, forward: bool = False) -> None:
    """Plot paired elapsed-time and certified-gap results for history merging.

    Parameters
    ------------
    - data_path (str): task metrics JSON containing matched group means and samples.
    - forward (bool): compare the forward-only domain instead of history merging.

    Return
    --------
    - output (None): writes zeta_equivalent_merge_20261117.png beside existing figures.
    """
    import json
    from pathlib import Path

    groups = json.loads(Path(data_path).read_text())["groups"]
    methods = [("hex12", "12 directions"), ("radius240", "240 m radius"),
               ("full480", "Full 480 m")]
    indexed = {(g["variant"], g["forward" if forward else "merge"]): g for g in groups}
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.8), constrained_layout=True)
    specifications = [("pricing_s", "Pricing wall time", "seconds", 1),
                      ("total_s", "Total wall time", "seconds", 1),
                      ("global_integer_gap", "Certified integer gap", "percent", 100)]
    for ax, (metric, title, unit, scale) in zip(axes, specifications, strict=True):
        for enabled, offset, color, label in ((False, -.18, RAW, "Before"),
                                               (True, .18, BLUE, "Forward cruise" if forward else "Merge enabled")):
            ys = np.arange(len(methods)) + offset
            values = [indexed[(method, enabled)]["means"][metric] * scale
                      for method, _label in methods]
            ax.barh(ys, values, height=.32, color=color, label=label)
            for y, value, (method, _label) in zip(ys, values, methods, strict=True):
                samples = np.array(indexed[(method, enabled)]["samples"][metric]) * scale
                ax.plot(samples, [y] * len(samples), "|", color=INK, ms=7)
                ax.text(max(samples) + max(values) * .025, y, f"{value:.1f}",
                        va="center", fontsize=9, color=INK)
        ax.set_yticks(np.arange(len(methods)), [label for _method, label in methods])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(unit)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.16)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18)
    axes[0].legend(loc="upper right", frameon=False)
    fig.suptitle("100 actual flights · same 12 workers and search caps", x=.02, ha="left")
    repeats = ("One exploratory pair per graph; merging enabled in both arms.\n" if forward else
               "Two runs per restricted arm; one per full-480 m arm.\n")
    fig.text(.02, -.055, repeats +
             "Totals include shared seeds, startup and audit; cold compilation excluded.\n" +
             ("Forward bounds cover only the forward domain plus the shared seed pool." if forward else
              "Restricted bounds cover their graph plus the fixed shared seed pool."),
             fontsize=9, color=INK)
    _save(fig, "zeta_forward_results_20261117" if forward else "zeta_equivalent_merge_20261117")


def fig_zeta_lattice_bound(data_path: str) -> None:
    """Compare the distance bound and equivalent-history merging independently.

    Parameters
    ------------
    - data_path (str): matched actual100 metrics JSON with group means and samples.

    Return
    --------
    - output (None): writes the lattice-bound comparison PNG beside existing figures.
    """
    import json
    from pathlib import Path

    groups = json.loads(Path(data_path).read_text())["groups"]
    indexed = {(g["variant"], g["lattice"], g["merge"]): g for g in groups}
    combinations = [(False, False, "Baseline", RAW), (False, True, "Merging", ORANGE),
                    (True, False, "Distance bound", BLUE), (True, True, "Both", GREEN)]
    rows = [(indexed[(variant, bound, merge)], f"{label} · {name}", color)
            for variant, label in (("hex12", "12 directions"), ("radius240", "240 m radius"))
            for bound, merge, name, color in combinations]
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 11.5), constrained_layout=True)
    specifications = [("pricing_s", "Pricing wall time", "seconds", 1),
                      ("total_s", "Total wall time", "seconds", 1),
                      ("global_integer_gap", "Certified integer gap", "percent", 100)]
    for ax, (metric, title, unit, scale) in zip(axes, specifications, strict=True):
        for y, (group, label, color) in enumerate(rows):
            value = group["means"][metric] * scale
            samples = np.asarray(group["samples"][metric]) * scale
            ax.barh(y, value, color=color, height=.65)
            ax.plot(samples, [y] * len(samples), "|", color=INK, ms=8)
            ax.annotate(f"{value:.1f}", (max(samples), y), (5, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_yticks(np.arange(len(rows)), [label for _group, label, _color in rows])
        ax.invert_yaxis()
        ax.axhline(3.5, color=GRID, lw=.8)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(unit)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("100 actual flights · unchanged route domains and search caps", x=.02, ha="left")
    fig.text(.02, -.045,
             "Marks show individual runs; labels show means. All arms share the same 3,500 initial routes.\n"
             "Totals include shared seeds, startup and audit; cold compilation excluded.\n"
             "Each gap covers the restricted graph plus the fixed shared route pool, not full 480 m.",
             fontsize=9, color=INK)
    _save(fig, "zeta_lattice_bound_20261117")


def fig_zeta_unresolved(data_path: str) -> None:
    """Show repeated histories and residual length distinctions in capped searches.

    Parameters
    ------------
    - data_path (str): per-flight summary from the fixed-price unresolved-search study.

    Return
    --------
    - output (None): writes zeta_unresolved_20261117.png beside existing figures.
    """
    import json
    from pathlib import Path

    rows = json.loads(Path(data_path).read_text())["rows"]
    remaining = [row for row in rows if row["merge_status"] == "cap"]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 10.4),
                             gridspec_kw={"height_ratios": [14, 6]})
    panels = [
        (rows, [("Surviving labels", RAW, [row["stored"] for row in rows]),
                ("Equal state and paid charge", BLUE, [row["groups"] for row in rows])],
         "Original 50,000-expansion cap · 14 unresolved searches"),
        (remaining, [("Exact stored lengths", ORANGE,
                      [row["remaining"]["exact_length_groups"] for row in remaining]),
                     ("Diagnostic length grouping", GREEN,
                      [row["remaining"]["rounded_1e7_m_groups"] for row in remaining])],
         "After existing merging · six searches still capped"),
    ]
    for ax, (entries, series, title) in zip(axes, panels, strict=True):
        ys = np.arange(len(entries))
        for offset, (label, color, values) in zip((-.18, .18), series, strict=True):
            ax.barh(ys + offset, np.asarray(values) / 1000, height=.32,
                    color=color, label=label)
            for y, value in zip(ys + offset, values, strict=True):
                ax.text(value / 1000 + .6, y, f"{value:,}", va="center", fontsize=8)
        ax.set_yticks(ys, [str(row["flight_id"]) for row in entries])
        ax.invert_yaxis()
        ax.set_ylabel("Flight")
        ax.set_xlabel("Stored labels or groups (thousands)")
        ax.set_xlim(0, 85)
        ax.set_title(title, loc="left", fontsize=12, pad=34)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
                  frameon=False, fontsize=9, borderaxespad=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18)
    fig.subplots_adjust(left=.09, right=.98, top=.91, bottom=.13, hspace=.45)
    fig.suptitle("Repeated histories consume the search budget", x=.09, ha="left", y=.988)
    fig.text(.09, .015,
             "Top: groups retain time, endpoint context, both lengths and paid reservations; sequence order is omitted.\n"
             "Bottom: grouping lengths to 0.0000001 m is diagnostic only. Actual grouped spreads are ≤ 1.1 × 10⁻¹¹ m.\n"
             "Counts include already-expanded labels. Diagnostic grouping is not a proved pruning rule.",
             fontsize=8.5, color=INK)
    _save(fig, "zeta_unresolved_20261117")


def fig_zeta_unresolved_budget(data_path: str) -> None:
    """Compare useful outcomes from merging and larger fixed-price work limits.

    Parameters
    ------------
    - data_path (str): summary JSON with outcome counts for the same fourteen flights.

    Return
    --------
    - output (None): writes zeta_unresolved_budget_20261117.png beside existing figures.
    """
    import json
    from pathlib import Path

    stages = json.loads(Path(data_path).read_text())["stages"]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    left = np.zeros(len(stages))
    ys = np.arange(len(stages))
    for field, label, color in (("proof", "No-improvement proof", GREEN),
                                ("column", "New useful route", BLUE),
                                ("unfinished", "Still unfinished", ORANGE)):
        values = np.asarray([stage[field] for stage in stages])
        ax.barh(ys, values, left=left, color=color, label=label, height=.55)
        for y, start, value in zip(ys, left, values, strict=True):
            if value:
                ax.text(start + value / 2, y, str(value), ha="center", va="center",
                        color="white", weight="bold", fontsize=11)
        left += values
    ax.set_yticks(ys, [stage["label"] for stage in stages])
    ax.invert_yaxis()
    ax.set_xlim(0, 14)
    ax.set_xticks(range(0, 15, 2))
    ax.set_xlabel("Flights among the 14 originally capped searches")
    ax.set_title("What additional search establishes at the same saved prices", loc="left", fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.34, -.52), ncol=3, fontsize=9)
    fig.subplots_adjust(left=.26, right=.985, top=.85, bottom=.35)
    fig.text(.02, .015,
             "Caps: up to 4 million expansions; cooperative deadlines up to 120 s. Each stage restarts.\n"
             "A useful route advances pricing; it is not a no-improvement proof or a fleet-cost saving.",
             fontsize=9, color=INK)
    _save(fig, "zeta_unresolved_budget_20261117")


def fig_zeta_shorter_history(data_path: str) -> None:
    """Compare guarded shorter histories with the matched twelve-direction controls.

    Parameters
    ------------
    - data_path (str): actual100 metrics with paired arm means and individual samples.

    Return
    --------
    - output (None): writes desktop and mobile versions beside existing figures.
    """
    import json
    from pathlib import Path

    groups = json.loads(Path(data_path).read_text())["groups"]
    arms = [("lattice", "Distance bound", RAW),
            ("equivalent", "+ equal merge", BLUE),
            ("shorter", "+ shorter merge", GREEN)]
    specifications = [("pricing_s", "Pricing wall time", "seconds", 1),
                      ("total_s", "Total wall time", "seconds", 1),
                      ("global_integer_gap", "Certified cost gap", "percent", 100),
                      ("search_expanded", "Expanded histories", "millions", 1e-6)]
    for mobile in (False, True):
        fig, axes = plt.subplots(4 if mobile else 2, 1 if mobile else 2,
                                 figsize=(5.2, 10) if mobile else (10.5, 6.1))
        for ax, (metric, title, unit, scale) in zip(axes.flat, specifications, strict=True):
            largest = max(max(groups[arm]["samples"][metric]) * scale for arm, _label, _color in arms)
            for y, (arm, _label, color) in enumerate(arms):
                value = groups[arm]["means"][metric] * scale
                samples = np.asarray(groups[arm]["samples"][metric]) * scale
                ax.barh(y, value, height=.56, color=color)
                ax.plot(samples, [y] * len(samples), "|", color=INK, ms=8)
                ax.text(max(samples) + largest * .025, y, f"{value:.2f}", va="center", fontsize=9)
            ax.set_yticks(range(len(arms)), [label for _arm, label, _color in arms])
            ax.invert_yaxis()
            ax.set_xlim(0, largest * 1.22)
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_xlabel(unit)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.18)
            ax.spines[["top", "right", "left"]].set_visible(False)
        fig.suptitle("100 actual flights · 12-direction pricing", x=.02, ha="left")
        fig.subplots_adjust(left=.25 if mobile else .13, right=.97,
                            top=.94 if mobile else .88, bottom=.14 if mobile else .20,
                            wspace=.47, hspace=.8 if mobile else .55)
        note = (
            "Two runs per arm; ticks show samples and labels show means.\n"
            "Same 12 workers and 50k-expansion cap. Totals include shared\n"
            "seed preparation, graph/startup and audit; cold build separate.\n"
            "Gap = (feasible cost − lower bound) / feasible cost.\n"
            "Scope: 12-direction graph plus fixed full480 seeds."
        ) if mobile else (
            "Two runs per arm; ticks show samples and labels show means. Same 12 workers and 50k-expansion cap.\n"
            "Totals include shared seed preparation, graph/startup and audit; cold native compilation is separate.\n"
            "Gap = (feasible cost − valid lower bound) / feasible cost. Scope: 12-direction graph plus fixed full480 seeds."
        )
        fig.text(.02, .025, note, fontsize=9, color=INK)
        _save(fig, "zeta_shorter_history_20261117" + ("_mobile" if mobile else ""))


def fig_zeta_dp_vs_search() -> None:
    """Illustrate processing order on one additive-cost graph, not a measured flight.

    Parameters
    ------------
    - None: the small acyclic example deliberately gives both algorithms the same graph.

    Return
    --------
    - output (None): writes checked traces and a static process comparison PNG.
    """
    import heapq
    import json
    from pathlib import Path

    nodes = {"S": (0, 1), "A": (1, 0), "B": (1, 2), "C": (2, 0),
             "D": (2, 1), "E": (2, 2), "F": (3, 1), "G": (4, 1)}
    edges = [("S", "A", 1), ("S", "B", 3), ("A", "C", 8), ("A", "D", 6),
             ("B", "D", 1), ("B", "E", 2), ("C", "F", 1), ("D", "F", 1),
             ("E", "F", 4), ("F", "G", 1)]
    heuristic = {"S": 4, "A": 3, "B": 3, "C": 2, "D": 2, "E": 2, "F": 1, "G": 0}
    assert all(heuristic[a] <= cost + heuristic[b] for a, b, cost in edges)

    def solve(best_first: bool) -> list[dict]:
        """Record either a forward layer sweep or a consistent-heuristic priority search."""
        scores, parents, order = {"S": 0}, {}, []
        queue = [(heuristic["S"], "S")]
        frames = [{"order": [], "scores": dict(scores), "parents": {}, "done": False}]
        sweep = iter(nodes)
        while True:
            if best_first:
                if not queue:
                    break
                bound, node = heapq.heappop(queue)
                if node in order or bound != scores[node] + heuristic[node]:
                    continue
            else:
                node = next(sweep, None)
                if node is None:
                    break
            order.append(node)
            for source, target, cost in edges:
                if source == node and scores[node] + cost < scores.get(target, float("inf")):
                    scores[target] = scores[node] + cost
                    parents[target] = node
                    if best_first:
                        heapq.heappush(queue, (scores[target] + heuristic[target], target))
            frames.append({"order": list(order), "scores": dict(scores),
                           "parents": dict(parents), "done": node == "G"})
            if node == "G":
                break
        return frames

    dp, astar = solve(False), solve(True)
    assert dp[-1]["scores"]["G"] == astar[-1]["scores"]["G"] == 6
    assert dp[-1]["order"] == list(nodes)
    assert astar[-1]["order"] == ["S", "A", "B", "D", "F", "G"]
    assert dp[2]["scores"]["D"] == 7 and dp[3]["scores"]["D"] == 4
    data = {"nodes": nodes, "edges": edges, "heuristic": heuristic, "dp": dp, "astar": astar,
            "best_path": ["S", "B", "D", "F", "G"], "optimal_cost": 6,
            "scope": "Illustrative additive-cost DAG; same graph for both, not actual flight counts."}
    Path(OUT, "zeta_dp_vs_search_20261117.json").write_text(json.dumps(data, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    for ax, title, frames in zip(axes, ["DP: sweep through time layers", "A*-style: smallest completion bound first"], [dp, astar], strict=True):
        frame = frames[-1]
        for a, b, cost in edges:
            x, y = nodes[a]
            tx, ty = nodes[b]
            good = (a, b) in list(zip(data["best_path"], data["best_path"][1:]))
            ax.annotate("", (tx, -ty), (x, -y), arrowprops={"arrowstyle": "->", "color": GREEN if good else HEXGRID,
                                                         "lw": 2.2 if good else 1.2, "shrinkA": 14, "shrinkB": 14})
            ax.text((x+tx)/2, -(y+ty)/2+.08, str(cost), ha="center", color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .5}, fontsize=10)
        for node, (x, y) in nodes.items():
            visited = node in frame["order"]
            ax.scatter(x, -y, s=420, color=BLUE if visited else "white", edgecolor=BLUE if visited else GRID, zorder=5)
            ax.text(x, -y, node, ha="center", va="center", color="white" if visited else INK, zorder=6)
            if visited:
                ax.text(x+.16, -y+.20, str(frame["order"].index(node)+1), fontsize=10, color=BLUE)
        for t in range(5):
            ax.text(t, .48, f"time {t}", ha="center", fontsize=10, color=INK)
        ax.set_title(title, fontsize=13, loc="left")
        ax.set(xlim=(-.35, 4.35), ylim=(-2.4, .7))
        ax.axis("off")
    fig.subplots_adjust(top=.88, bottom=.11, hspace=.35)
    fig.suptitle("Both return the best route; neither enumerates every route", fontsize=15)
    fig.text(.05, .025, "Same illustrative graph, additive costs. Numbers beside nodes show processing order; green is the cost-6 route.\n"
             "Production DP also prunes; Zeta keeps reservation histories and can return an improving route before proving optimality.", fontsize=10)
    _save(fig, "zeta_dp_vs_search_20261117")


def fig_zeta_wall_time_with_dp(data_path: str) -> None:
    """Compare recorded DP and twelve-direction pricing and total elapsed times.

    Parameters
    ------------
    - data_path (str): verified timing samples and labels, with earlier DP identified.

    Return
    --------
    - output (None): writes desktop and mobile wall-time comparison PNGs.
    """
    import json
    from pathlib import Path

    rows = json.loads(Path(data_path).read_text())["rows"]
    colors = [ORANGE, RAW, BLUE, GREEN, "#805ad5"]
    for mobile in (False, True):
        fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2,
                                 figsize=(6.3, 8.7) if mobile else (12.2, 5.5))
        for ax, (key, title) in zip(axes.flat, [("pricing_s", "Pricing wall time"),
                                               ("total_s", "Total wall time")], strict=True):
            largest = max(max(row[key]) for row in rows)
            for y, (row, color) in enumerate(zip(rows, colors, strict=True)):
                samples = row[key]
                value = float(np.mean(samples))
                ax.barh(y, value, height=.58, color=color)
                ax.plot(samples, [y]*len(samples), "|", color=INK, ms=9)
                ax.text(max(samples)+largest*.025, y, f"{value:.2f} s", va="center",
                        fontsize=10, color=INK)
            ax.set_yticks(range(len(rows)), [row["label"] for row in rows], fontsize=10)
            ax.invert_yaxis()
            ax.set_xlim(0, largest*1.24)
            ax.set_title(title, loc="left", fontsize=13)
            ax.set_xlabel("Elapsed seconds")
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.18)
            ax.spines[["top", "right", "left"]].set_visible(False)
        fig.suptitle("100 actual flights · 12 pricing workers", x=.02, ha="left", fontsize=15)
        fig.subplots_adjust(left=.30 if mobile else .16, right=.97,
                            top=.92 if mobile else .85, bottom=.19 if mobile else .32,
                            wspace=.75, hspace=.5)
        note = (
            "Bars: means; ticks: recorded runs. Two runs except forward-only (one).\n"
            "DP is an earlier benchmark with a different route/reservation model.\n"
            "All Zeta rows use 12 directions and the distance bound.\n"
            "Forward-only also changes the seed pool (3,495 versus 3,500).\n"
            "Totals include setup, seed work and audit; cold compilation separate."
        )
        fig.text(.02, .025, note, fontsize=9, color=INK, linespacing=1.5)
        _save(fig, "zeta_wall_time_with_dp_20261117" + ("_mobile" if mobile else ""))


def fig_zeta_expansion_atlas() -> None:
    """Draw matched-scale cruise successor sets and separate algorithm illustrations.

    Parameters
    ------------
    - None: uses the verified 120 m pitch and connection norms from the prototype.

    Return
    --------
    - output (None): writes an overview, individual panels, and an offset manifest.
    """
    import json
    from pathlib import Path

    modes = {
        "adjacent": ("A* / current DP", {1}, 1, "6 destinations · 120 m maximum"),
        "hex12": ("12-direction Zeta*", {1, 3}, 4, "12 destinations · 208 m maximum"),
        "radius240": ("Zeta* · 240 m radius", None, 2, "18 destinations · 240 m maximum"),
        "long": ("12 + long Zeta*", {1, 3, 7}, 4, "24 destinations · 317 m maximum"),
        "prim433": ("Primitive Zeta* · 433 m", {1, 3, 7, 13}, 4, "36 destinations · 433 m maximum"),
        "prim520": ("Primitive Zeta* · 523 m", {1, 3, 7, 13, 19}, 5, "48 destinations · 523 m maximum"),
        "full480": ("Full Zeta* · 480 m radius", None, 4, "60 destinations · 480 m maximum"),
        "demo600": ("Earlier small demo · 600 m", None, 5, "90 destinations · 600 m maximum"),
        "hybrid": ("Hybrid · cheap then full", None, 4, "24 first → 60 on fallback; not 84"),
        "forward": ("Forward-only · 12 directions", {1, 3}, 4, "6 of 12 · example heading 17°"),
        "theta": ("Theta* · parent shortcuts", {1, 3}, 4, "Reference concept; not a 100-flight arm"),
    }
    extra_modes = {
        "forward240": ("Forward-only · 240 m", None, 2, "9 of 18 · example heading 17°"),
        "forward_long": ("Forward-only · 12 + long", {1, 3, 7}, 4, "12 of 24 · example heading 17°"),
        "forward_prim433": ("Forward-only · prim433", {1, 3, 7, 13}, 4, "18 of 36 · example heading 17°"),
        "forward_prim520": ("Forward-only · prim520", {1, 3, 7, 13, 19}, 5, "24 of 48 · example heading 17°"),
        "forward480": ("Forward-only · 480 m", None, 4, "30 of 60 · example heading 17°"),
    }
    angle = np.deg2rad(17.0)
    grid = [(q, r) for q in range(-8, 9) for r in range(-8, 9)
            if abs(q + r / 2) <= 5.6 and abs(SQRT3 * r / 2) <= 5.6]
    manifest = {}

    def draw(ax: plt.Axes, mode: str, definition: tuple) -> None:
        """Render one declared set; keep the same spatial scale in every panel."""
        title, norms, limit, subtitle = definition
        allowed = [(q, r) for q, r in grid if 0 < q*q + q*r + r*r <= limit**2
                   and (norms is None or q*q + q*r + r*r in norms)]
        before = list(allowed)
        is_forward = mode.startswith("forward")
        if is_forward:
            allowed = [(q, r) for q, r in allowed
                       if (q+r/2)*np.cos(angle) + SQRT3*r/2*np.sin(angle) > 1e-8/120]
        for q, r in grid:
            x, y = _axial_to_xy(q, r, 1 / SQRT3)
            ax.add_patch(RegularPolygon((x, y), 6, radius=1/SQRT3, orientation=0,
                                        facecolor="white", edgecolor=HEXGRID, linewidth=.45))
        if is_forward:
            perpendicular = np.array([-np.sin(angle), np.cos(angle)]) * 5.5
            ax.plot([-perpendicular[0], perpendicular[0]], [-perpendicular[1], perpendicular[1]],
                    color=RAW, ls="--", lw=1)
            for q, r in set(before) - set(allowed):
                x, y = _axial_to_xy(q, r, 1/SQRT3)
                ax.plot(x, y, "x", color=RAW, ms=4, zorder=3)
            ax.annotate("", xy=(5.2*np.cos(angle), 5.2*np.sin(angle)),
                        xytext=(3.7*np.cos(angle), 3.7*np.sin(angle)),
                        arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.5})
            ax.text(4.3*np.cos(angle), 4.3*np.sin(angle)+.55, "forward", ha="center",
                    color=GREEN, fontsize=9)
        for q, r in allowed:
            x, y = _axial_to_xy(q, r, 1/SQRT3)
            norm = q*q + q*r + r*r
            color = ORANGE if (
                (mode in ("long", "forward_long") and norm == 7)
                or (mode in ("prim433", "forward_prim433") and norm == 13)
                or (mode in ("prim520", "forward_prim520") and norm == 19)
            ) else BLUE
            if mode == "hybrid":
                color = ORANGE if norm in {1, 3, 7} else BLUE
            ax.plot([0, x], [0, y], color=color, alpha=.65, lw=.95, zorder=2)
            ax.scatter(x, y, color=color, s=16, zorder=4)
        reach = max(np.sqrt(q*q + q*r + r*r) for q, r in allowed)
        if mode != "theta":
            ax.add_patch(Circle((0, 0), reach, fill=False, color=GRID, ls=(0, (3, 3)), lw=1))
        else:
            parent = (-3.5, -SQRT3/2)
            for q, r in allowed:
                x, y = _axial_to_xy(q, r, 1/SQRT3)
                ax.plot([parent[0], x], [parent[1], y], color=ORANGE, alpha=.6, lw=.9, ls="--")
            ax.plot([parent[0], 0], [parent[1], 0], color=INK, lw=1.3)
            ax.scatter(*parent, color=ORANGE, marker="s", s=35, zorder=5)
            ax.text(parent[0]-.15, parent[1]-.8, "parent p", fontsize=9, ha="center", color=ORANGE)
            ax.text(.1, -.8, "current u", fontsize=9, color=INK)
        ax.scatter(0, 0, color=INK, s=32, zorder=6)
        ax.set_aspect("equal")
        ax.set(xlim=(-5.65, 5.65), ylim=(-5.65, 5.65))
        ax.axis("off")
        ax.set_title(title + "\n" + subtitle, fontsize=11, loc="left", pad=7, color=INK)
        ax.plot([-4.8, -3.8], [-5.05, -5.05], color=INK, lw=2)
        ax.text(-4.3, -4.82, "120 m", fontsize=8, ha="center", color=INK)
        manifest[mode] = {"offsets": sorted(allowed), "count": len(allowed),
                          "max_link_m": None if mode == "theta" else float(reach * 120),
                          "current_target_radius_m": float(reach * 120), "title": title}

    all_modes = modes | extra_modes
    order = (
        "adjacent", "hex12", "radius240",
        "long", "prim433", "prim520",
        "full480", "demo600", "hybrid",
        "forward", "forward240", "forward_long",
        "forward_prim433", "forward_prim520", "forward480",
        "theta",
    )
    fig, axes = plt.subplots(6, 3, figsize=(14, 26))
    for ax, mode in zip(axes.flat, order):
        draw(ax, mode, all_modes[mode])
    for extra_ax in axes.flat[len(order):-1]:
        extra_ax.axis("off")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.05, .80, "Same connections, less search work", fontsize=13, color=INK,
                       weight="bold", transform=axes.flat[-1].transAxes)
    axes.flat[-1].text(.05, .70,
                       "Distance bounds\nEqual-history merging\nShorter-history merging\nGeometry and row caches\n\n"
                       "These change how we explore the graph;\nthey do not enlarge or shrink its link set.\n\n"
                       "Forward-only is a graph restriction.\nAt special aligned headings, perpendicular\nlinks are excluded too, so counts can be lower.",
                       fontsize=12, color=INK, va="top", linespacing=1.7,
                       transform=axes.flat[-1].transAxes)
    fig.suptitle("One expansion on the hex grid · same scale in every panel", fontsize=19, x=.035, ha="left")
    fig.subplots_adjust(left=.025, right=.975, top=.925, bottom=.075, hspace=.25, wspace=.15)
    fig.text(.035, .025,
             "Black dot = current waypoint; colored dots = candidate cruise endpoints; dashed circle = longest offered link.\n"
             "120 m center pitch. Counts precede walls, corridor, budget and time feasibility. This is one expansion, not total route reach.\n"
             "Bounds, caches and history merging do not change these link sets. Altitude, departure and terminal choices are omitted.",
             fontsize=11, color=INK)
    _save(fig, "zeta_expansion_atlas_20261117")
    for mode, definition in (modes | extra_modes).items():
        fig, ax = plt.subplots(figsize=(4.7, 4.8))
        draw(ax, mode, definition)
        fig.subplots_adjust(left=.03, right=.97, top=.87, bottom=.02)
        _save(fig, "zeta_expansion_20261117_" + mode)
    assert [manifest[k]["count"] for k in ("adjacent", "hex12", "radius240", "long", "prim433", "prim520", "full480", "demo600")] == [6, 12, 18, 24, 36, 48, 60, 90]
    assert [manifest[k]["count"] for k in ("forward", "forward240", "forward_long", "forward_prim433", "forward_prim520", "forward480")] == [6, 9, 12, 18, 24, 30]
    assert set(map(tuple, manifest["hex12"]["offsets"])) < set(map(tuple, manifest["radius240"]["offsets"]))
    assert not set(map(tuple, manifest["radius240"]["offsets"])) <= set(map(tuple, manifest["long"]["offsets"]))
    Path(OUT, "zeta_expansion_atlas_20261117.json").write_text(json.dumps(manifest, indent=2) + "\n")


def fig_forward_dp_experiment(data_path: str) -> None:
    """Compare matched forward12 pricing wall time and retained search work.

    Parameters
    ------------
    - data_path (str): audited zeta-forward-dp-20261118/summary.json result file.

    Return
    --------
    - output (None): writes zeta_forward_dp_20261118.png with two-run means and ranges.
    """
    import json
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    means = data["means"]
    arms = ("best_first", "forward_dp")
    labels = ("Best-first", "Forward DP")
    colors = (BLUE, ORANGE)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.3), gridspec_kw={"height_ratios": [1, 1.35]})
    timing, operations = axes
    for index, arm in enumerate(arms):
        m = means[arm]
        timing.barh(index, m["pricing_s"], color=colors[index], height=.52)
        timing.barh(index, m["total_s"]-m["pricing_s"], left=m["pricing_s"],
                    color=HEXGRID, height=.52)
        timing.text(m["pricing_s"]*.5, index, f'{m["pricing_s"]:.2f} s pricing',
                    ha="center", va="center", color="white", fontsize=12, weight="bold")
        timing.text(m["total_s"]+1, index, f'{m["total_s"]:.2f} s total',
                    ha="left", va="center", color=INK, fontsize=12)
        lo, hi = m["total_range"]
        timing.plot((lo, hi), (index, index), color=INK, lw=2)
    timing.set_yticks(range(2), labels, fontsize=12)
    timing.invert_yaxis()
    timing.set_xlim(0, max(means[a]["total_s"] for a in arms)*1.25)
    timing.set_xlabel("Elapsed seconds · means of two alternating runs", fontsize=11)
    timing.set_title("100 requests · 12 persistent pricing workers", loc="left", fontsize=16, weight="bold")
    timing.text(0, -.38, "Gray: startup, shared seeds, graph, master/IP, and audits. Black: total-time range.",
                transform=timing.transAxes, fontsize=10, color=INK)
    metrics = (("search_expanded", "Expanded histories"), ("search_generated", "Generated histories"),
               ("edge_evaluations", "Edge checks"))
    for index, (key, label) in enumerate(metrics):
        for arm_index, arm in enumerate(arms):
            value = means[arm][key]/1e6
            position = index + (arm_index-.5)*.29
            operations.barh(position, value, height=.25, color=colors[arm_index], label=labels[arm_index] if index==0 else None)
            operations.text(value+.06, position, f"{value:.3f} M", va="center", fontsize=11, color=INK)
    operations.set_yticks(range(3), [label for _, label in metrics], fontsize=12)
    operations.invert_yaxis()
    operations.set_xlim(0, max(means[a]["edge_evaluations"] for a in arms)/1e6*1.2)
    operations.set_xlabel("Operations across all CG rounds (millions)", fontsize=11)
    operations.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2,
                      frameon=False, fontsize=11)
    for axis in axes:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", alpha=.15)
        axis.set_axisbelow(True)
    notes = []
    for arm, label in zip(arms, labels):
        m=means[arm]
        notes.append(f'{label}: {m["iterations"]:.0f} rounds; {m["completed_flights"]:.0f}/100 pricing proofs; '
                     f'cost {m["objective_cost"]:.3f}; certified gap {100*m["global_integer_gap"]:.2f}%.')
    fig.text(.06, .06, "\n".join(notes)+"\nScope: forward12 + the same 3,495 fixed forward seeds; longer seed links allowed.",
             fontsize=11, color=INK, va="top")
    fig.subplots_adjust(left=.23, right=.96, top=.94, bottom=.18, hspace=.65)
    _save(fig, "zeta_forward_dp_20261118")


def fig_zeta_native_index(data_path: str) -> None:
    """Compare shared-index pricing and full elapsed wall in two unchanged Zeta domains.

    Parameters
    ------------
    - data_path (str): audited zeta-native-index-20261118/summary.json result file.

    Return
    --------
    - output (None): writes zeta_native_index_20261118.png with repeat ranges and work counts.
    """
    import json
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    groups = data["groups"]
    modes = ("forward_dp", "full480")
    names = ("Forward12 DP", "Full 480 m best-first")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for axis, metric, title in zip(axes, ("matched_pricing_s", "total_s"),
                                  ("Pricing wall on matching work", "Total wall including setup and audits")):
        for i, mode in enumerate(modes):
            for j, (arm, color) in enumerate((("off", BLUE), ("on", ORANGE))):
                result = groups[mode][arm]
                value = result[metric]
                lo, hi = result[metric+"_range"]
                y = i*1.3 + j*.35
                axis.barh(y, value, height=.28, color=color,
                          label="Index "+arm if i == 0 else None)
                axis.plot((lo, hi), (y, y), color=INK, lw=2)
                axis.text(value+1, y, f"{value:.2f} s", va="center", fontsize=11, color=INK)
        axis.set_yticks([.175, 1.475], names, fontsize=11)
        axis.invert_yaxis()
        axis.set_xlim(0, max(groups[m][a][metric] for m in modes for a in ("off", "on"))*1.24)
        axis.set_xlabel("Elapsed seconds", fontsize=11)
        axis.set_title(title, fontsize=13, loc="left", weight="bold")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", alpha=.16)
        axis.set_axisbelow(True)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.11), ncol=2, frameon=False)
    notes = ["100 fixed requests · 12 workers · DP: two runs per option; full480: one run per option"]
    for mode, name in zip(modes, names):
        result = groups[mode]["on"]
        notes.append(f'{name}: {result["matched_rounds"]:.0f} matched rounds; '
                     f'{result["matched_expanded"]/1e6:.3f} M expanded / '
                     f'{result["matched_generated"]/1e6:.3f} M generated.')
    notes.append("Forward12 scope includes 3,495 fixed forward seeds; full480 uses its fixed 3,500-seed pool.")
    notes.append("Full480 totals hit the pricing budget; compare matching work, not total speed. Cold build is separate.")
    fig.text(.02, .23, "\n".join(notes), fontsize=10, color=INK, va="top", linespacing=1.6)
    fig.subplots_adjust(left=.19, right=.97, top=.80, bottom=.37, wspace=.65)
    _save(fig, "zeta_native_index_20261118")


FIX_CASES = f"{OUT}/occupancy_fix_cases_data.json"


def _fix_case(key: str) -> dict:
    """One recorded denial from :data:`FIX_CASES` (written by the PR #153 replay probes)."""
    import json

    with open(FIX_CASES) as f:
        return json.load(f)[key]


def _footprint(ax, c, ext, rot, **kw) -> None:
    """Draw an oriented box's ground footprint: ``c`` centre (xy), ``ext`` full (L, W, H), ``rot`` row-major 3x3."""
    m = np.asarray(rot, float).reshape(3, 3)[:2, :2]
    hl, hw = ext[0] / 2.0, ext[1] / 2.0
    corners = [np.asarray(c[:2]) + m @ np.array(p) for p in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]
    ax.add_patch(Polygon(corners, closed=True, **kw))


def _hex_lattice(ax, anchor, R: float, xlim, ylim) -> None:
    """Faint pointy-top hex lattice through ``anchor`` (any cell centre) covering the view."""
    a, b = np.array([R * SQRT3, 0.0]), np.array([R * SQRT3 / 2.0, 1.5 * R])
    n = int(max(xlim[1] - xlim[0], ylim[1] - ylim[0]) / R) + 4
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = np.asarray(anchor) + i * a + j * b
            if xlim[0] - R <= x <= xlim[1] + R and ylim[0] - R <= y <= ylim[1] + R:
                ax.add_patch(RegularPolygon((x, y), 6, radius=R, orientation=0, fc="none",
                                            ec=HEXGRID, lw=0.6, zorder=0))


def _path(ax, boxes, color, hop: float, lw=2.2) -> None:
    """A flight's corridor: faint box footprints plus its centreline through the hop vertices (cell centres).

    Each box spans one hop of length ``hop`` along its local x axis, so its endpoints are ``c ± hop/2·u``;
    consecutive boxes share an endpoint, which orders the chain.
    """
    boxes = sorted(boxes, key=lambda b: b["t"][0])
    for b in boxes:
        _footprint(ax, b["c"], b["ext"], b["rot"], fc=color, ec=color, alpha=0.13, lw=0.8, zorder=2)
    ends = []
    for b in boxes:
        u = np.asarray(b["rot"], float).reshape(3, 3)[:2, 0] * hop / 2.0
        ends.append((np.asarray(b["c"][:2]) - u, np.asarray(b["c"][:2]) + u))
    a0, b0 = ends[0]
    if len(ends) > 1 and min(np.hypot(*(a0 - e)) for e in ends[1]) < min(np.hypot(*(b0 - e)) for e in ends[1]):
        a0, b0 = b0, a0
    pts = [a0, b0]
    for a, b in ends[1:]:
        pts.append(b if np.hypot(*(a - pts[-1])) < np.hypot(*(b - pts[-1])) else a)
    xy = np.array(pts)
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, zorder=4, solid_capstyle="round")
    ax.annotate("", xy=xy[-1], xytext=xy[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=4)


def fig_fix_own_column_interior() -> None:
    """PR #153 fix 1 (astar occupancy.add_volume): a committed corridor inside its OWN hub column stays blocked.

    Real case: density_future_wing_zipline, walls off, seed 0, flight 11755 vs 5035 — the first flight
    whose outcome differs between the pre-fix and fixed runs, so both panels plan against the same traffic.
    """
    d = _fix_case("interior")
    R, xlim, ylim = d["R"], (-470, 330), (-640, 330)
    hop = R * SQRT3
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 7.9), sharex=True, sharey=True)
    for ax, after in zip(axes, (False, True)):
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        _hex_lattice(ax, d["cells"][0]["xy"], R, xlim, ylim)
        ax.add_patch(Circle((0, 0), d["hub_radius"], fc="#f7fafc", ec=INK, lw=1.4, ls="--", zorder=1))
        ax.text(d["hub_radius"] + 8, 30, f"hub column\nr = {d['hub_radius']:.0f} m", fontsize=8.5, color=INK,
                zorder=6)
        for c in d["cells"]:
            if c["dropped"] and not after:
                ax.add_patch(RegularPolygon(c["xy"], 6, radius=R, orientation=0, fc="white", ec=RED, lw=1.3,
                                            hatch="///", zorder=1.5))
            else:
                ax.add_patch(RegularPolygon(c["xy"], 6, radius=R, orientation=0, fc="#bee3f8", ec=BLUE, lw=0.9,
                                            zorder=1.5))
        mine, color = (d["b_new"], GREEN) if after else (d["b_old"], ORANGE)
        for xy in d["b_new_cells"] if after else d["b_old_cells"]:
            ax.add_patch(RegularPolygon(xy, 6, radius=R * 0.93, orientation=0, fc="none", ec=color, lw=1.4,
                                        ls="--", zorder=3))
        _path(ax, d["a_boxes"], BLUE, hop)
        _path(ax, mine, color, hop)
        ax.plot([0], [0], "o", color=INK, ms=4, zorder=5)
        ax.set_xlabel("x from hub centre (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("y from hub centre (m)")
    hit = d["b_old_collide"][0]["xy"]
    axes[0].plot(*hit, "X", color=RED, ms=16, mec="white", mew=1.2, zorder=7)
    axes[0].annotate(f"both claim this cell in the\nsame steps: the ledger\nrejects {d['b']} (conflict_filed)",
                     xy=hit, xytext=(hit[0] + 140, hit[1] - 150), fontsize=9, color=RED, weight="bold",
                     arrowprops=dict(arrowstyle="->", color=RED, lw=1.2), zorder=7)
    caps = (f"{d['a']} leaves by its lane, then cuts back across its own column.\n"
            f"Its cells inside that column were dropped from occupancy\n(hatched), so A* routed {d['b']} through one.",
            "Every committed cell is kept, inside the column too. On the\n"
            f"same traffic, {d['b']} now leaves by another lane and shares\nno cell with {d['a']}.")
    for ax, cap, title, col in zip(axes, caps, ("Before: interior cells dropped → conflict_filed",
                                                "After: interior cells blocked → planned around"), (RED, GREEN)):
        ax.set_title(title, fontsize=11.5, weight="bold", loc="left", color=col, pad=52)
        ax.text(0, 1.015, cap, transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK)
    handles = [Rectangle((0, 0), 1, 1, fc="#bee3f8", ec=BLUE, label=f"cell blocked by {d['a']}"),
               Rectangle((0, 0), 1, 1, fc="white", ec=RED, hatch="///", label="cell dropped by old code"),
               Rectangle((0, 0), 1, 1, fc="none", ec=INK, ls="--", label=f"cell {d['b']} claims"),
               plt.Line2D([], [], color=BLUE, lw=2.2, label=f"flight {d['a']} (committed first)"),
               plt.Line2D([], [], color=ORANGE, lw=2.2, label=f"flight {d['b']}, old plan"),
               plt.Line2D([], [], color=GREEN, lw=2.2, label=f"flight {d['b']}, fixed plan")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Fix 1 — a corridor inside its own hub column was invisible to other flights "
                 f"(future density, walls off, seed 0; both leave the hub at t = {d['hub_t'][0]:.0f} s, "
                 f"corridors shown for t = {d['window'][0]:.0f}–{d['window'][1]:.0f} s)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0.045, 1, 0.975))
    _save(fig, "fix_own_column_interior")


def _pad_bar(ax, y: float, t0: float, t1: float, kind: str, color, *, ghost=False, hatch=None) -> None:
    """One pad reservation on a timeline row: a tall bar for a full-height column, a short one for a
    parked ground box, so bar height mirrors the reserved altitude band."""
    h = 0.62 if kind == "column" else 0.26
    if ghost:
        ax.add_patch(Rectangle((t0, y - h / 2), t1 - t0, h, fc="none", ec=GRID, lw=1.1, ls="--", zorder=2))
        return
    ax.add_patch(Rectangle((t0, y - h / 2), t1 - t0, h, fc=color, alpha=0.95 if kind == "column" else 0.38,
                           ec=color, lw=1.0, hatch=hatch, zorder=3))


def _pad_axes(ax, xlim, labels, title: str, title_color, caption: str) -> None:
    """Shared timeline frame for the pad figures: two rows, time axis, title + caption above."""
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([0, 1], labels, fontsize=9)
    ax.set_xlabel("time (s)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=HEXGRID, lw=0.6)
    ax.set_title(title, fontsize=11.5, weight="bold", loc="left", color=title_color, pad=40)
    ax.text(0, 1.02, caption, transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK)


def fig_fix_parked_aircraft_pad() -> None:
    """PR #153 fix 2a (astar occupancy.add_volume): a parked aircraft's full-height twin enters ``pad``.

    Real case: density_future_wing_zipline, walls on, seed 0, flight 10645 vs 8397. Both panels plan
    10645 against the SAME ledger (a replay stopped at 10645), once with the old and once with the PR code.
    """
    d = _fix_case("parked")
    R, ox = d["R"], d["other_xy"]
    fig = plt.figure(figsize=(13.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.18)
    other_park = next(r for r in d["other_rows"] if r[2] == "parked")
    for col, after in enumerate((False, True)):
        me = GREEN if after else ORANGE
        ax = fig.add_subplot(gs[0, col])
        lim = (-150, 150)
        ax.set_aspect("equal")
        ax.set_xlim(*lim)
        ax.set_ylim(-118, 118)
        _hex_lattice(ax, d["dest_cell"], R, lim, lim)
        if after:
            for xy in d["twin_cells"]:
                ax.add_patch(RegularPolygon(xy, 6, radius=R, orientation=0, fc="#c6f6d5", ec=GREEN, lw=1.0,
                                            zorder=1))
        ax.add_patch(RegularPolygon(d["dest_cell"], 6, radius=R * 0.97, orientation=0, fc="none",
                                    ec=RED if after else ORANGE, lw=2.0, ls="-" if after else "--", zorder=2))
        ax.add_patch(Circle(ox, d["hover_r"], fc=BLUE, alpha=0.55, ec=BLUE, zorder=4))
        ax.add_patch(Circle((0, 0), d["hover_r"], fc=me, alpha=0.75, ec=me, zorder=4))
        ax.plot([0, ox[0]], [0, ox[1]], color=INK, lw=0.9, zorder=5)
        ax.text(ox[0] + 14, ox[1] + 6, f"{d['other']} parked\n(0–5 m ground box)", fontsize=8.5, color=BLUE, zorder=6)
        ax.text(-14, -14, f"{d['fid']} lands\nhere", fontsize=8.5, color=me, ha="right", va="top", zorder=6)
        ax.text(ox[0] + 4, ox[1] - 16, f"{d['dist']:.1f} m apart", fontsize=8, color=INK, zorder=6)
        ax.text(d["dest_cell"][0], d["dest_cell"][1] - R * 0.78,
                "pad_clear: blocked while parked" if after else "pad_clear: clear (map empty)",
                fontsize=8.5, ha="center", color=RED if after else ORANGE, weight="bold", zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xlabel("x from landing pad (m)")
        ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax.set_ylabel("y from landing pad (m)")
        title, color = (("Before: parked aircraft not in the pad map → conflict_filed", RED) if not after else
                        ("After: its full-height twin marks the pad map → waits", GREEN))
        cap = (f"{d['other']}'s ground box sits below every flight level, so the level rasterizer dropped\n"
               f"it: the pad map stayed empty and {d['fid']}'s landing cell looked clear." if not after else
               "The ground box's full-height twin enters the pad map only (cruise may\n"
               f"still overfly), so {d['fid']}'s landing cell is blocked while {d['other']} is parked.")
        ax.set_title(title, fontsize=11.5, weight="bold", loc="left", color=color, pad=40)
        ax.text(0, 1.02, cap, transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK)

        tl = fig.add_subplot(gs[1, col])
        xlim = (other_park[0] - 60, d["new_rows"][-1][1] + 30)
        for t0, t1, kind in d["other_rows"]:
            _pad_bar(tl, 1, t0, t1, kind, BLUE)
        if after:
            for t0, t1, kind in d["old_rows"]:
                _pad_bar(tl, 0, t0, t1, kind, me, ghost=True)
            tl.text(d["old_rows"][0][0], 0.36, "old landing", fontsize=8, color=GRID, va="bottom")
        for t0, t1, kind in (d["new_rows"] if after else d["old_rows"]):
            _pad_bar(tl, 0, t0, t1, kind, me)
        if not after:
            a, b = max(d["old_hit"][0], other_park[0]), min(d["old_hit"][1], other_park[1])
            tl.axvspan(a, b, color=RED, alpha=0.18, zorder=1)
            tl.text((a + b) / 2, 1.45, "overlap → ledger: conflict_filed", fontsize=9, color=RED, ha="center",
                    weight="bold")
        else:
            tl.text(d["new_rows"][-1][1], -0.42, f"lands after {d['other']} leaves: the outbound waits "
                    f"{d['new_out_ground']:.0f} s at its hub (was {d['old_out_ground']:.0f} s)", fontsize=8.6,
                    color=me, ha="right", va="top")
        tl.set_xlim(*xlim)
        tl.set_ylim(-0.75, 1.7)
        tl.set_yticks([0, 1], [f"{d['fid']} at its pad", f"{d['other']}, {d['dist']:.1f} m away"], fontsize=9)
        tl.set_xlabel("time (s)")
        tl.spines[["top", "right", "left"]].set_visible(False)
        tl.tick_params(axis="y", length=0)
        tl.grid(axis="x", color=HEXGRID, lw=0.6)
    handles = [Rectangle((0, 0), 1, 1, fc=INK, label="full-height column (descent / climb)"),
               Rectangle((0, 0), 1, 1, fc=INK, alpha=0.38, label="parked ground box"),
               Rectangle((0, 0), 1, 1, fc="#c6f6d5", ec=GREEN, label="pad-map cells from the twin"),
               Rectangle((0, 0), 1, 1, fc="none", ec=GRID, ls="--", label="old plan (for reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Fix 2 — an aircraft parked between legs was invisible to landings "
                 "(future density, walls on, seed 0; same committed traffic in both panels)", fontsize=10, y=0.995)
    fig.subplots_adjust(top=0.875, bottom=0.085, left=0.08, right=0.98)
    _save(fig, "fix_parked_aircraft_pad")


def fig_fix_return_ground_hold() -> None:
    """PR #153 fixes 2b + 3 (planner/pad_hold.py, ItineraryPlanner.plan): a return may only hold on the
    ground until traffic reaches its pad; a return that can neither leave nor stay re-times the outbound.

    Real case: density_future_wing_zipline_amazon, walls off, seed 0, flight 9158 vs 13985, both panels
    planned against the SAME ledger (a replay stopped at 9158).
    """
    d = _fix_case("ground_hold")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), sharey=True)
    xlim = (d["old_rows"][0][0] - 40, d["new_rows"][-1][1] + 30)
    labels = [f"{d['fid']} at its pad", f"{d['other']}, {d['dist']:.1f} m away"]
    land, park, climb = d["old_rows"]
    turn_end = park[0] + d["turnaround"]
    caps = (f"{d['fid']} lands, but its return cannot climb out (the air above the pad is busy), so\nit "
            f"waits {d['old_return_ground']:.0f} s on the ground. No search checked that it was still parked when "
            f"{d['other']}\nlanded next to it, so the itinerary check rejects the whole trip.",
            f"The return may hold only until ground traffic first reaches its pad (t = {d['first_hit']:.0f} s), so "
            f"it\nfails ({d['attempt1_return']}). The itinerary re-times the outbound to keep the pad clear\n"
            f"{d['retime_hold']:.0f} s: it leaves the hub at t = {d['new_out_dep']:.0f} s, not "
            f"{d['old_out_dep']:.0f} s, and the trip flies.")
    titles = (("Before: ground hold ran into a neighbour → conflict_filed", RED),
              ("After: hold capped, outbound re-timed → accepted", GREEN))
    for ax, after, cap, (title, tc) in zip(axes, (False, True), caps, titles):
        _pad_axes(ax, xlim, labels, title, tc, cap)
        for t0, t1, kind in d["other_rows"]:
            _pad_bar(ax, 1, t0, t1, kind, BLUE)
        if not after:
            _pad_bar(ax, 0, *land[:2], "column", ORANGE)
            _pad_bar(ax, 0, park[0], turn_end, "parked", ORANGE)
            _pad_bar(ax, 0, turn_end, park[1], "parked", ORANGE, hatch="///")
            _pad_bar(ax, 0, *climb[:2], "column", ORANGE)
            ax.text((turn_end + park[1]) / 2, -0.32, f"return's ground hold, {d['old_return_ground']:.0f} s",
                    fontsize=8.5, color=ORANGE, ha="center", va="top")
            a, b = d["other_rows"][0][0], d["other_rows"][-1][1]
            ax.axvspan(a, b, color=RED, alpha=0.16, zorder=1)
            ax.text((a + b) / 2, 1.45, "still parked → conflict_filed", fontsize=9, color=RED, ha="center",
                    weight="bold")
        else:
            _pad_bar(ax, 0, *land[:2], "column", GREEN, ghost=True)
            _pad_bar(ax, 0, park[0], d["first_hit"], "parked", GREEN, ghost=True)
            ax.axvline(d["first_hit"], color=RED, lw=1.4, ls=":", zorder=4)
            ax.text(d["first_hit"] + 4, -0.32, "hold cap: return\ncannot leave in time", fontsize=8, color=RED,
                    va="top")
            nl, npk, nc = d["new_rows"]
            _pad_bar(ax, 0, *nl[:2], "column", GREEN)
            _pad_bar(ax, 0, npk[0], npk[0] + d["turnaround"], "parked", GREEN)
            _pad_bar(ax, 0, npk[0] + d["turnaround"], npk[1], "parked", GREEN, hatch="///")
            _pad_bar(ax, 0, *nc[:2], "column", GREEN)
            ax.text(nl[0] - 6, 0.42, "re-timed\ntrip", fontsize=8.5, color=GREEN, ha="right", va="bottom")
            ax.text(land[0], 0.42, "first attempt", fontsize=8, color=GRID, va="bottom")
    handles = [Rectangle((0, 0), 1, 1, fc=INK, label="full-height column (descent / climb)"),
               Rectangle((0, 0), 1, 1, fc=INK, alpha=0.38, label="parked: turnaround"),
               Rectangle((0, 0), 1, 1, fc=INK, alpha=0.38, hatch="///", label="parked: return's ground hold"),
               Rectangle((0, 0), 1, 1, fc="none", ec=GRID, ls="--", label="first attempt (rejected)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Fix 3 — a return's ground hold kept its aircraft parked into another flight's landing "
                 "(future density + Amazon, walls off, seed 0; same committed traffic in both panels)",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    _save(fig, "fix_return_ground_hold")


def fig_zeta_fcfs240(data_path: str) -> None:
    """Show per-flight planning time and certificate status for the captured FCFS cohort.

    Parameters
    ------------
    - data_path (str): audited standalone240.json from the frozen radius240 run.

    Return
    --------
    - output (None): writes desktop and mobile PNGs in context/figures.
    """
    import json
    from collections import Counter
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    records = data["progress"]
    counts = Counter(record["reason"] for record in records)
    names = [name for name in ("optimal", "merge_uncertainty", "deadline", "search_cap",
                               "graph_infeasible") if counts[name]]
    labels = {"optimal": "Optimal", "merge_uncertainty": "Numerical allowance",
              "deadline": "Deadline", "search_cap": "Work cap",
              "graph_infeasible": "Infeasible graph"}
    for mobile in (False, True):
        with plt.rc_context({"font.size": 12}):
            fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2,
                                     figsize=(5.3, 7.6) if mobile else (10.5, 4.8),
                                     layout="constrained")
            timings, statuses = axes
            for accepted, complete, color, label in (
                (True, True, GREEN, "Accepted, proved"),
                (True, False, ORANGE, "Accepted, incomplete"),
                (False, False, RED, "Denied"),
            ):
                points = [(i + 1, row["plan_wall_s"]) for i, row in enumerate(records)
                          if row["accepted"] == accepted
                          and (not accepted or row["complete"] == complete)]
                if points:
                    x, y = zip(*points)
                    timings.scatter(x, y, s=22, color=color, label=label, zorder=3)
            timings.axhline(5.0, color=GRID, linestyle="--", linewidth=1)
            timings.set(xlabel="FCFS request order", ylabel="Planning wall time (s)",
                        xlim=(0, len(records)+1), ylim=(0, max(5.4, max(
                            row["plan_wall_s"] for row in records)*1.08)))
            timings.set_title("Time per flight", loc="left")
            handles, legend_labels = timings.get_legend_handles_labels()
            fig.legend(handles, legend_labels, frameon=False, fontsize=10,
                       loc="outside lower center", ncol=1 if mobile else 3)
            colors = [GREEN if name == "optimal" else ORANGE for name in names]
            bars = statuses.barh([labels[name] for name in names],
                                 [counts[name] for name in names], color=colors)
            statuses.bar_label(bars, padding=4)
            statuses.invert_yaxis()
            statuses.set(xlabel="Number of searches", xlim=(0, max(counts.values())*1.18))
            statuses.set_title("Per-leg certificates", loc="left")
            for ax in axes:
                ax.spines[["top", "right"]].set_visible(False)
            fig.suptitle(f"Standalone Zeta* · 240 m radius\n{data['served']}/{data['requests']} accepted",
                         fontsize=15)
            _save(fig, "zeta_fcfs240_20261118" + ("_mobile" if mobile else ""))


def fig_zeta_arrival_bound(data_path: str) -> None:
    """Show what the arrival completion bound adds to one label and what compiling it saves.

    Parameters
    ------------
    - data_path (str): summary JSON with one captured label's per-slice landing charges and
      air costs, and the mirrored saved-call wall times for each arm.

    Return
    --------
    - output (None): writes ``zeta_arrival_bound.png`` beside the other figures.
    """
    import json
    from pathlib import Path

    data = json.loads(Path(data_path).read_text())
    sample = data["sample"]
    fig, (label_ax, wall_ax) = plt.subplots(
        1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]},
        constrained_layout=True)

    stamp, width = sample["stamp"], sample["delta"]
    offsets = np.asarray(sample["starts"]) - stamp
    gross, charge = np.asarray(sample["gross_charge"]), np.asarray(sample["charge"])
    air = np.asarray(sample["air"])
    total = charge + air
    best = int(np.argmin(total))
    label_ax.axvspan(sample["earliest"] - stamp, sample["latest"] - stamp, color=HEXGRID,
                     alpha=.35, lw=0, label="Possible landing window")
    if np.any(gross != charge):
        label_ax.bar(offsets, gross, width=width, align="edge", color=RAW, alpha=.45,
                     label="Destination prices (incl. rows already paid)")
    label_ax.bar(offsets, charge, width=width, align="edge", color=ORANGE, alpha=.85,
                 label="Destination prices still unpaid")
    centres = offsets + width / 2
    label_ax.plot(centres, air, color=BLUE, lw=2, label="Least air cost of landing then")
    label_ax.plot(centres, total, color=INK, lw=1.2, marker=".", ms=4, label="Sum")
    label_ax.plot(centres[best], total[best], "*", color=RED, ms=16, zorder=4,
                  label=f"Cheapest landing: +{total[best]:.2f} added to the floor")
    label_ax.set(xlabel="Landing time after the label's current clock (s)",
                 ylabel="Cost still to pay (reduced-cost units)")
    label_ax.set_title(f"One real label · flight {sample['flight_id']} · {sample['mode']} · "
                       "turn rule on", loc="left", fontsize=12)
    label_ax.legend(frameon=False, fontsize=9, loc="upper left")
    label_ax.text(0.02, 0.73,
                  f"Sunk cost (ground + paid prices + all credit): {sample['ordinary']:.2f}\n"
                  f"Cheapest landing: air {air[best]:.2f} + destination {charge[best]:.2f}\n"
                  f"Arrival floor: {sample['floor']:.2f}",
                  transform=label_ax.transAxes, ha="left", va="top", fontsize=9.5, color=INK,
                  bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID, lw=.6))

    arms = (("none", "No completion bound", RAW),
            ("arrival-main", "Arrival bound · Python floor", ORANGE),
            ("arrival-branch", "Arrival bound · compiled floor", GREEN))
    rows = [(mode, arm, name, color) for mode in data["modes"] for arm, name, color in arms]
    for y, (mode, arm, name, color) in enumerate(rows):
        group = data["modes"][mode][arm]
        wall_ax.barh(y, group["wall_s"], color=color, height=.65)
        wall_ax.plot(group["runs"], [y] * len(group["runs"]), "|", color=INK, ms=8)
        capped = group["reasons"].get("search_cap", 0)
        wall_ax.annotate(f"{group['wall_s']:.1f} s · {capped} capped",
                         (max(group["runs"]), y), (5, 0), textcoords="offset points",
                         va="center", fontsize=9)
    wall_ax.set_yticks(np.arange(len(rows)), [f"{mode} · {name}" for mode, _a, name, _c in rows],
                       fontsize=9)
    wall_ax.invert_yaxis()
    for split in range(1, len(data["modes"])):
        wall_ax.axhline(split * len(arms) - .5, color=GRID, lw=.8)
    wall_ax.set_xlim(right=wall_ax.get_xlim()[1] * 1.35)
    wall_ax.set(xlabel="Search wall time, 10 saved hard calls (s)")
    wall_ax.set_title("What the bound costs, and what compiling saves", loc="left",
                      fontsize=12)
    for ax in (label_ax, wall_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    wall_ax.grid(axis="x", alpha=.18)
    fig.text(.01, -.06,
             "Left: every completion must reserve its destination at some landing time; landing "
             "later needs a longer flight, so it costs more air time.\nThe bound adds the "
             "cheapest (unpaid destination prices + air cost) over the window. Right: marks are "
             "mirrored runs; bars their mean. The Python and compiled floors return bit-identical\n"
             "values, so those two arms make the same search decisions; the search already has a "
             "distance bound, so the new information is mainly the destination price.",
             fontsize=9, color=INK)
    _save(fig, "zeta_arrival_bound")


def _lp_weights(data_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group near-integral weights at their endpoints and take one maximum per flight."""
    with np.load(data_path) as data:
        x = data["x"]
        flights, groups = np.unique(data["fid"], return_inverse=True)
    x[x <= 1e-6] = 0
    x[x >= 1 - 1e-6] = 1
    peak = np.zeros(len(flights))
    np.maximum.at(peak, groups, x)
    return x, x[(x > 0) & (x < 1)], peak


def fig_zeta_lp_cdf(
    data_path: str,
    crossover_path: str | None = None,
    *,
    source_run: str = "20261216T233952Z-zs-feas716-pr-03125a",
    output_name: str | None = None,
    subtitle: str = "PR #184",
) -> None:
    """Plot empirical CDFs of fractional route weights and the largest weight per flight.

    Parameters
    ------------
    - data_path (str): NPZ with aligned x and fid arrays from the PR #184 seed-0 LP replay.
    - crossover_path (str | None): same final LP after crossover, for a paired comparison.
    - source_run (str): SuperCloud run that generated the final route pool.
    - output_name (str | None): optional output stem for a separate comparison.
    - subtitle (str): route generation settings for the fixed 2× density scenario.

    Return
    --------
    - output (None): write the named PNG in the figure directory.
    """
    x, fractional, peak = _lp_weights(data_path)
    after = _lp_weights(crossover_path) if crossover_path else None
    ink, muted, grid = "#172f45", "#516577", "#dee6ec"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.35))
    fig.subplots_adjust(left=.075, right=.967, bottom=.217, top=.688, wspace=.24)
    heading = "Crossover on the final LP" if after else "How concentrated is the LP assignment?"
    fig.text(.032, .922, heading, fontsize=20, color=ink, weight="bold")
    fig.text(.032, .858, f"{subtitle}   /   {len(peak):,} flights   /   2× density   /   "
             "forward_long   /   seed 0   /   final route pool", fontsize=11, color=muted)
    if after:
        summary = (f"{len(x):,} route variables      {len(fractional):,} → {len(after[1]):,} "
                   f"fractional      {sum(peak == 1):,} → {sum(after[2] == 1):,} flights "
                   "with one route at full weight")
    else:
        summary = (f"{len(x):,} route variables      {sum(x == 0):,} near zero      "
                   f"{len(fractional):,} fractional      {sum(x == 1):,} near one")
    fig.text(.032, .795, summary, fontsize=12, color=ink)
    for ax, values, title, unit, color, marks in (
        (axes[0], fractional, "Fractional route variables", "Route weight", "#175aaa", (.25, .50)),
        (axes[1], peak, "Largest route weight per flight", "Largest weight", "#007b6c", (.40, .75)),
    ):
        n = len(values)
        sx = np.sort(values)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color=ink, pad=12)
        ax.set_xlim(0, 1.01)
        ax.set_xticks(np.arange(6) / 5, ["0", "0.2", "0.4", "0.6", "0.8", "1"])
        ax.set_xlabel(unit, fontsize=11, color=ink, labelpad=8)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=muted, length=0, pad=6, labelsize=10)
        ax.grid(axis="y", color=grid, lw=.9)
        if after:
            other = after[1] if ax is axes[0] else after[2]
            for sample, label, tone, style in (
                (sx, "Barrier", "#175aaa", "--"),
                (np.sort(other), "After crossover", "#b04a16", "-"),
            ):
                cdf = np.arange(len(sample) + 1) / len(sample)
                ax.step(np.r_[0, sample, 1], np.r_[cdf, 1], where="post",
                        color=tone, ls=style, lw=2.1, zorder=3,
                        label=f"{label}   ·   median {np.median(sample):.3f}")
            ax.set_ylim(0, 1.045)
            ax.set_yticks(np.arange(5) / 4, ["0%", "25%", "50%", "75%", "100%"])
            ax.set_ylabel("Cumulative share", fontsize=10, color=muted, labelpad=5)
            ax.legend(loc="lower right", frameon=False, labelcolor=ink, fontsize=10)
            continue
        ax.step(np.r_[0, sx, 1], np.r_[0, np.arange(1, n + 1), n], where="post",
                color=color, lw=2.1, zorder=3)
        ax.set_ylim(0, n * 1.045)
        ticks = [0, 750, 1500, 2250, n] if ax is axes[0] else [0, 180, 360, 540, n]
        ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
        ax.set_ylabel("Cumulative count", fontsize=10, color=muted, labelpad=5)
        for threshold in marks:
            count = int(sx.searchsorted(threshold, side="right"))
            ax.vlines(threshold, 0, count, color=color, lw=1, ls=":", alpha=.7)
            ax.scatter([threshold], [count], color=color, s=26, zorder=4)
            ax.annotate(f"At {threshold:.2f}\n{count:,} ({count / n:.1%})",
                        (threshold, count), xytext=(9, -12), textcoords="offset points",
                        va="top", fontsize=10, color=color,
                        bbox={"facecolor": fig.get_facecolor(), "edgecolor": "none", "pad": 1})
    fig.text(.032, .066, "Each step counts observations at or below the threshold. "
             "The left panel excludes values within 10⁻⁶ of 0 or 1.", fontsize=10, color=muted)
    fig.text(.032, .027, f"Source   /   Local LP replay of SuperCloud run {source_run}",
             fontsize=9, color=muted)
    _save(fig, output_name or ("zeta_lp_crossover" if after else "zeta_lp_cdf"))


def fig_zeta_spatial_density() -> None:
    """Compare spatial search and delayed departure options on matched SuperCloud runs.

    Parameters
    ------------
    - None. The adjacent CSV records one row per run before the rebase onto PR #182.

    Return
    --------
    - output (None): writes zeta_spatial_density.png beside the source data.
    """
    import csv
    from pathlib import Path

    with Path(__file__).with_name("zeta_spatial_density.csv").open() as source:
        rows = {(r["scenario"], r["walk"], int(r["seed"]), int(r["steps"]), r["obstacle_mode"]): r
                for r in csv.DictReader(source)}
    walks = ("forward_long", "prim433", "prim520")
    pairs = [(walk, seed) for walk in walks for seed in range(3)]
    changes = np.array([
        [100 * (float(rows["w60_d2", walk, seed, steps, "br"][metric]) /
                float(rows["w60_d2", walk, seed, 20, "br"][metric]) - 1)
         for metric in ("total_cost", "solve_s") for steps in (10, 15)]
        for walk, seed in pairs
    ])
    fig = plt.figure(figsize=(11, 16.8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1000), ylim=(1060, -460))
    ax.axis("off")
    ink, muted, line = "#152f42", "#476073", "#d4dfe5"
    teal, rust = "#016b67", "#a33b13"

    def label(x, y, value, size=12, *, color=ink, bold=False, align="left"):
        """Keep text aligned to the same baseline within each row."""
        ax.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=align, va="center")

    def rule(y):
        """Separate groups while keeping comparable numbers close together."""
        ax.plot([34, 966], [y, y], color=line, lw=1, zorder=0)

    label(34, -426, "ZETA*    /    SPATIAL ROUTE DIVERSITY     •     45 SUPERCLOUD RUNS",
          10.5, color=teal, bold=True)
    label(34, -382, "Detours cut cost in all 9 comparisons", 22, bold=True)
    label(34, -343, "Turning on parallel initialization and best-response searches reduced cost by "
          "3.9–16.9%. Eight solves took longer.", 11.2, color=muted)
    rule(-313)
    label(34, -279, "Spatial search off vs. on", 16, bold=True)
    label(966, -279, "20 steps   /   seed 0   /   all flights served", 11.5, color=muted, align="right")
    label(530, -238, "Total cost", 12, bold=True, align="center")
    label(842, -238, "Solve time (s)", 12, bold=True, align="center")
    label(34, -207, "Scenario", 11, bold=True, color=muted)
    label(216, -207, "Walk", 11, bold=True, color=muted)
    xs = (465, 554, 659, 769, 853, 966)
    for x, name in zip(xs, ("Off", "On", "Change") * 2):
        label(x, -207, name, 11, color=muted, bold=True, align="right")
    for group, (scenario, title) in enumerate((
        ("steady2p5m", "steady2p5m"), ("legacy400", "legacy400"), ("w60_d2", "2×  •  60 s"),
    )):
        y = -170 + group * 106
        label(34, y + 7, title, 12, bold=True)
        count = rows[scenario, walks[0], 0, 20, "off"]["flights"]
        label(34, y + 37, f"{count} flights", 11, color=muted)
        for i, walk in enumerate(walks):
            baseline, spatial = (rows[scenario, walk, 0, 20, mode] for mode in ("off", "br"))
            label(216, y + i * 32, walk, 11.5)
            for j, metric in enumerate(("total_cost", "solve_s")):
                off, on = float(baseline[metric]), float(spatial[metric])
                label(xs[3 * j], y + i * 32, f"{off:,.0f}", 11.5, align="right")
                label(xs[3 * j + 1], y + i * 32, f"{on:,.0f}", 11.5, align="right")
                label(xs[3 * j + 2], y + i * 32, f"{on / off - 1:+.1%}", 11.5, align="right",
                      color=teal if on < off else rust, bold=True)
    rule(143)
    label(34, 175, "2× density   /   716 flights in 150 seconds", 16, bold=True)
    label(966, 175, "forward_long   /   seed 0", 11.5, color=muted, align="right")
    label(34, 207, "Spatial search stays on in both tests below. Each step adds a delayed departure option.",
          11.5, color=muted)
    for x, title in [(34, "Steps"), (153, "Flights denied"), (603, "Served"),
                     (778, "Total cost"), (966, "Solve time")]:
        label(x, 242, title, 11, color=muted, bold=True, align="left" if x < 500 else "right")
    for i, steps in enumerate((10, 15, 20)):
        r = rows["w150_d2", "forward_long", 0, steps, "br"]
        y = 277 + i * 36
        denied = int(r["flights"]) - int(r["served"])
        label(34, y, steps, 13, bold=True)
        ax.barh(y, denied * 14, left=153, height=21, color=teal if steps == 20 else "#6689a5")
        label(165 + denied * 14, y, denied, 12, bold=True)
        label(603, y, r["served"], 13, align="right", bold=steps == 20)
        label(778, y, f'{float(r["total_cost"]):,.0f}', 13, align="right")
        label(966, y, f'{float(r["solve_s"])/60:.1f} min', 13, align="right")
    label(34, 389, "Each denial cost 10,000. All three final integer solves hit the 600 s limit "
          "without proving optimality.", 11.5, color=muted)
    rule(416)
    label(34, 451, "2× density   /   60-second windows", 16, bold=True)
    label(966, 451, "All flights served in 27 of 27 runs", 11.5, color=teal, bold=True, align="right")
    label(34, 487, "Change from 20 steps on the same walk and seed. Negative values mean less time "
          "or lower cost.", 11.5, color=muted)
    centers = (449, 588, 752, 891)
    label(518, 530, "Total cost", 12, bold=True, align="center")
    label(821, 530, "Solve time", 12, bold=True, align="center")
    label(34, 562, "Walk", 11, color=muted, bold=True)
    for x, name in zip((232, 319, *centers), ("Seed", "Flights", "10 steps", "15 steps",
                                             "10 steps", "15 steps")):
        label(x, 562, name, 11, color=muted, align="center", bold=True)
    # Use a separate colour scale per metric. All percentages use the matching 20-step run.
    scales = np.repeat(np.max(abs(changes).reshape(-1, 2, 2), axis=(0, 2)), 2)
    for i, (walk, seed) in enumerate(pairs):
        y = 598 + 36 * i + 10 * (i // 3)
        if seed == 0:
            label(34, y + 36, walk, 12, bold=True)
        label(232, y, seed, align="center")
        label(319, y, rows["w60_d2", walk, seed, 20, "br"]["flights"], align="center")
        for j, (x, value) in enumerate(zip(centers, changes[i])):
            color = teal if value < 0 else rust
            ax.add_patch(Rectangle((x - 68, y - 17), 136, 34, color=color,
                                   alpha=.06 + .24 * abs(value) / scales[j], lw=0))
            label(x, y, format(value / 100, "+.2%" if j < 2 else "+.1%"),
                  color=color, align="center")
    rule(936)
    label(34, 964, "Mean of nine comparisons", 12, bold=True)
    for j, (x, value) in enumerate(zip(centers, changes.mean(axis=0))):
        label(x, 964, format(value / 100, "+.2%" if j < 2 else "+.1%"), 13,
              bold=True, align="center", color=teal if value < 0 else rust)
    rule(994)
    label(34, 1027, "MIT SuperCloud   /   Dec 2026   /   Before rebase onto PR #182   /   "
          "Zero collisions or capacity violations", 10.5, color=muted)
    _save(fig, "zeta_spatial_density")


def fig_zeta_boolean_ls_vs_ip_mechanism() -> None:
    """Contrast branch-and-cut MIP against cardinality-CDCL + CSR tabu local search.

    Parameters
    ------------
    - None. Uses schematic workflow boxes alongside audited 716-flight 2x-density checkpoints.

    Return
    --------
    - output (None): writes ``context/figures/zeta_boolean_ls_vs_ip_mechanism.png``.
    """
    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")
    ink, muted, border = "#152f42", "#4b6274", "#cfdbe3"
    teal, blue, rust, bg_soft, bg_teal, bg_rust = (
        "#016b67", "#1d5fa7", "#b03e14", "#f5f8fa", "#eef8f7", "#fdf3ef",
    )

    fig.text(0.032, 0.945, "ZETA* FINAL INTEGER STAGE   •   BRANCH-AND-CUT MIP  VS.  BOOLEAN CDCL + CSR TABU LOCAL SEARCH",
             fontsize=10, color=teal, weight="bold")
    fig.text(0.032, 0.892, "Decoupling combinatorial full-service feasibility from fast CSR route swaps",
             fontsize=18.5, color=ink, weight="bold")
    fig.text(0.032, 0.848, "Both methods take the identical RestrictedMaster CSR column pool after Zeta* column generation; "
             "boolean_ls avoids LP branch-and-bound entirely.", fontsize=10.8, color=muted)

    # Left panel: architectural comparison diagram.
    ax_flow = fig.add_axes([0.028, 0.09, 0.535, 0.72])
    ax_flow.set_xlim(-1.5, 101.5)
    ax_flow.set_ylim(0, 101)
    ax_flow.axis("off")

    def card(x: float, y: float, w: float, h: float, title: str, lines: tuple[str, ...],
             *, fc: str = bg_soft, ec: str = border, tc: str = ink) -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2.0",
                               facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=2)
        ax_flow.add_patch(patch)
        ax_flow.text(x + 2.2, y + h - 3.6, title, fontsize=9.5, weight="bold", color=tc, va="top", zorder=3)
        body = "\n".join(lines)
        ax_flow.text(x + 2.2, y + h - 8.3, body, fontsize=8.5, color=ink, va="top", linespacing=1.35, zorder=3)

    card(8, 82, 84, 16, "Shared Input: RestrictedMaster CSR Pool",
         ("• 36k–38k priced columns, ~180k capacity rows (cell + terminal)",
          "• Final LP has 2,839 fractional weights (597/716 split even after crossover)"),
         fc=bg_soft, ec="#94aebf", tc=ink)

    # Arrow down-left to MIP, down-right to Boolean + LS
    ax_flow.annotate("", xy=(24, 73), xytext=(38, 81.2),
                     arrowprops=dict(arrowstyle="->,head_width=0.35", lw=1.6, color=rust))
    ax_flow.annotate("", xy=(76, 73), xytext=(62, 81.2),
                     arrowprops=dict(arrowstyle="->,head_width=0.35", lw=1.6, color=teal))

    # Branch A: Standard MIP
    card(0.5, 41, 47, 31, "Path A: Final MIP  (final_mode = ip)",
         ("1. BC rounding heuristic drops contested",
          "   flights when fractional routes collide",
          "   (696–704 / 716 served; $10k/denial).",
          "2. Branch-and-cut re-solves large LPs at",
          "   symmetric 50/50 nodes + cutting planes.",
          "3. Hits 600 s limit with 11–20 denials."),
         fc=bg_rust, ec=rust, tc=rust)

    card(0.5, 5, 47, 28, "Where MIP Spends Time",
         ("• Continuous LP relaxations cannot break",
          "  half-integral cycles quickly at 2x density.",
          "• Proves lower bounds (restricted_ip_lb),",
          "  but struggles to pack all 716 flights",
          "  into tight space-time corridors."),
         fc="white", ec="#e2b4a3", tc=rust)
    ax_flow.annotate("", xy=(24, 34), xytext=(24, 40.3),
                     arrowprops=dict(arrowstyle="->,head_width=0.3", lw=1.4, color=rust))

    # Branch B: Boolean CDCL + CSR Tabu LS
    card(52.5, 44, 47, 28, "Stage 1: Implicit CSR Cardinality-CDCL",
         ("• Watched literals + FLIGHT_AMO & ROW_CAP",
          "  directly on CSR (no O(N²) conflict graph).",
          "• LP weights + BC hints seed VSIDS phases.",
          "• Phase 1 full_sat (716/716 in 0.7–3.7 s);",
          "  Phase 2 OLL core-guided max coverage."),
         fc=bg_teal, ec=teal, tc=teal)

    card(52.5, 5, 47, 32, "Stage 2: CSR + occ1 Tabu Local Search",
         ("• Hybrid cap=1 flight-conflict table (occ1)",
          "  + general cap>1 CSR (~645k trials / s).",
          "• Delay-reducing 1-move & 2-flight swaps,",
          "  (1,1)/(1,2) augment_service chains & kicks.",
          "• Early stop on plateau or lp_optimal;",
          "  zero MIP solver calls (final_ip_s = 0)."),
         fc=bg_teal, ec=teal, tc=teal)
    ax_flow.annotate("", xy=(76, 38), xytext=(76, 43.3),
                     arrowprops=dict(arrowstyle="->,head_width=0.3", lw=1.6, color=teal))

    # Right panel: audited 716-flight 2x-density trajectory & SuperCloud comparison.
    ax_plot = fig.add_axes([0.61, 0.43, 0.355, 0.36])
    # Audited trajectory checkpoints from feas716 PR #184 pool (716/716 served throughout).
    t_ls = np.array([0.74, 0.84, 1.29, 2.19, 3.55, 5.89, 7.73, 10.96, 16.51, 23.89])
    c_ls = np.array([26800.0, 11347.7, 11089.3, 10844.5, 10658.5, 10479.8, 10355.5, 10300.4, 10281.9, 10281.9])
    ax_plot.plot(t_ls, c_ls / 1000.0, color=teal, lw=2.3, marker="o", ms=4.2,
                 label="boolean_ls (716/716 served)")
    ax_plot.axhline(4.629, color=blue, lw=1.3, ls="--", label="Final LP lower bound (4.63k)")
    ax_plot.scatter([0.74], [26.8], color=teal, s=46, zorder=5)
    ax_plot.annotate("CDCL full_sat\n0.74 s (716/716)", (0.74, 26.8), xytext=(3.2, 23.8),
                     fontsize=8.8, color=teal, weight="bold",
                     arrowprops=dict(arrowstyle="->", color=teal, lw=1.0))
    ax_plot.annotate("Tabu LS plateau\n10.28k @ 16.5 s", (16.51, 10.28), xytext=(11.5, 15.6),
                     fontsize=8.8, color=teal, weight="bold",
                     arrowprops=dict(arrowstyle="->", color=teal, lw=1.0))
    ax_plot.set_title("716-flight 2× pool: anytime cost after full_sat", loc="left",
                      fontsize=11, weight="bold", color=ink, pad=8)
    ax_plot.set_xlabel("Final-stage wall time (seconds)", fontsize=9.5, color=ink)
    ax_plot.set_ylabel("Objective cost (×1,000)", fontsize=9.5, color=ink)
    ax_plot.set_xlim(0, 25.5)
    ax_plot.set_ylim(3.0, 29.5)
    ax_plot.grid(axis="y", color="#dfe7ec", lw=0.9)
    ax_plot.spines["top"].set_visible(False)
    ax_plot.spines["right"].set_visible(False)
    ax_plot.tick_params(colors=muted, labelsize=9)
    ax_plot.legend(loc="upper right", frameon=False, fontsize=8.7, labelcolor=ink)

    # Bottom-right table: matched audited SuperCloud end-to-end comparison (w150_d2 base, 716 flights).
    ax_tbl = fig.add_axes([0.60, 0.08, 0.37, 0.25])
    ax_tbl.set_xlim(-2, 102)
    ax_tbl.set_ylim(-2, 100)
    ax_tbl.axis("off")
    ax_tbl.add_patch(FancyBboxPatch((0, 0), 100, 96, boxstyle="round,pad=0.5,rounding_size=2.5",
                                    facecolor=bg_soft, edgecolor=border, lw=1.2))
    ax_tbl.text(3.5, 84, "Audited SuperCloud Pair  (w150_d2, 716 flights, 36,385 cols)",
                fontsize=8.7, weight="bold", color=ink)
    headers = ((4, "Mode"), (34, "Served"), (57, "Obj. cost"), (81, "Final opt"))
    for hx, htxt in headers:
        ax_tbl.text(hx, 64, htxt, fontsize=8.7, weight="bold", color=muted)
    ax_tbl.plot([4, 96], [57, 57], color=border, lw=1.0)
    ax_tbl.text(4, 41, "ip (Gurobi 32T)", fontsize=9.0, color=rust, weight="bold")
    ax_tbl.text(34, 41, "696 / 716", fontsize=9.0, color=rust)
    ax_tbl.text(57, 41, "212,201", fontsize=9.0, color=rust)
    ax_tbl.text(81, 41, "601.5 s", fontsize=9.0, color=rust)
    ax_tbl.text(4, 19, "boolean_ls", fontsize=9.0, color=teal, weight="bold")
    ax_tbl.text(34, 19, "716 / 716", fontsize=9.0, color=teal, weight="bold")
    ax_tbl.text(57, 19, "11,297", fontsize=9.0, color=teal, weight="bold")
    ax_tbl.text(81, 19, "55.2 s", fontsize=9.0, color=teal, weight="bold")

    fig.text(0.032, 0.025,
             "Sources: SuperCloud runs 20261217T050414Z-bls-base-d2w150-s0-fl-ip-7f1a08 & "
             "20261217T050414Z-bls-base-d2w150-s0-fl-ls-bc5d03; PR #184 716-flight pool replay "
             "(0 collisions, 0 capacity violations).",
             fontsize=8.6, color=muted)
    _save(fig, "zeta_boolean_ls_vs_ip_mechanism")


def fig_zeta_boolean_ls_profile() -> None:
    """Plot the 58-run matched SuperCloud benchmark comparing ip and boolean_ls.

    Parameters
    ------------
    - None. Reads ``zeta_boolean_ls_profile.csv`` (29 matched pairs, 58 audited runs).

    Return
    --------
    - output (None): writes ``zeta_boolean_ls_profile.png`` beside the source CSV.
    """
    import csv
    from pathlib import Path

    with Path(__file__).with_name("zeta_boolean_ls_profile.csv").open() as source:
        all_rows = list(csv.DictReader(source))

    pairs_by_id: dict[str, dict[str, dict[str, str]]] = {}
    pair_order: list[str] = []
    for r in all_rows:
        pid = r["pair_id"]
        if pid not in pairs_by_id:
            pairs_by_id[pid] = {}
            pair_order.append(pid)
        pairs_by_id[pid][r["final_mode"]] = r

    w150_pids = [pid for pid in pair_order if pairs_by_id[pid]["ip"]["suite"] == "w150_d2"]
    opt_pids = [pid for pid in pair_order if pairs_by_id[pid]["ip"]["suite"] != "w150_d2"]

    fig = plt.figure(figsize=(13.6, 13.8), facecolor="white")
    ink, muted, border, bg_soft = "#152f42", "#476073", "#cfdbe2", "#f5f8fa"
    teal, rust, slate = "#016b67", "#b84418", "#5b778c"

    fig.text(0.032, 0.968,
             "ZETA* FINAL INTEGER STAGE   •   58 AUDITED SUPERCLOUD RUNS   •   29 MATCHED PAIRS",
             fontsize=10.0, weight="bold", color=teal)
    fig.text(0.032, 0.937,
             "boolean_ls eliminates denials under 2× stress; Gurobi IP saves 2–15% delay when optimal",
             fontsize=18.2, weight="bold", color=ink)
    fig.text(0.032, 0.912,
             "All 58 runs audited with 0 collisions, 0 capacity violations, and valid lower bounds. "
             "On 2× w150_d2 (8 pairs, 716–790 flights), IP hits the 600 s cap while boolean_ls serves 7/8 cases at 100%.",
             fontsize=10.3, color=muted)

    # Top panel: w150_d2 detailed 8-pair table + paired denied-flight bars.
    ax_top = fig.add_axes([0.032, 0.495, 0.936, 0.395])
    ax_top.set_xlim(0, 1000)
    ax_top.set_ylim(0, 420)
    ax_top.axis("off")

    ax_top.text(0, 405, "Regime 1: Extreme 2× Congestion (w150_d2, 2 nodes, 600 s IP time limit)",
                fontsize=12.8, weight="bold", color=ink, va="center")
    ax_top.text(1000, 405, "8 matched pairs  •  IP fails 600 s optimality in 8/8",
                fontsize=9.8, color=muted, ha="right", va="center")
    ax_top.plot([0, 1000], [386, 386], color=border, lw=1.0)

    col_x = {
        "case": 0, "flights": 215, "bar0": 265,
        "denied": 495, "cost_ip": 592, "cost_ls": 698,
        "cost_chg": 788, "opt_t": 898, "solve_chg": 1000,
    }
    headers = (
        (col_x["case"], "Case (seed • walk • arm)", "left"),
        (col_x["flights"], "Flights", "right"),
        (col_x["bar0"], "IP vs. BLS denied", "left"),
        (col_x["denied"], "Denied", "right"),
        (col_x["cost_ip"], "IP cost", "right"),
        (col_x["cost_ls"], "BLS cost", "right"),
        (col_x["cost_chg"], "Cost Δ", "right"),
        (col_x["opt_t"], "Opt time (s)", "right"),
        (col_x["solve_chg"], "Total Δ", "right"),
    )
    for hx, htxt, ha in headers:
        ax_top.text(hx, 365, htxt, fontsize=9.2, weight="bold", color=muted, ha=ha, va="center")
    ax_top.plot([0, 1000], [349, 349], color=border, lw=0.9)

    walk_short = {"forward_long": "fl", "prim433": "p433", "prim520": "p520"}
    max_denied = max(int(pairs_by_id[pid]["ip"]["denied"]) for pid in w150_pids)
    bar_scale = 148.0 / max(max_denied, 1)

    for idx, pid in enumerate(w150_pids):
        rip, rls = pairs_by_id[pid]["ip"], pairs_by_id[pid]["boolean_ls"]
        y = 323 - idx * 39
        if idx % 2 == 1:
            ax_top.add_patch(Rectangle((0, y - 18), 1000, 36, facecolor=bg_soft, edgecolor="none", zorder=0))

        lbl = f"s{rip['seed']}  {walk_short[rip['walk']]}  {rip['arm']}"
        dip, dls = int(rip["denied"]), int(rls["denied"])
        cip, cls = float(rip["objective_cost"]), float(rls["objective_cost"])
        fip, fls = float(rip["final_opt_wall_s"]), float(rls["final_opt_wall_s"])
        sip, sls = float(rip["solve_s"]), float(rls["solve_s"])

        ax_top.text(col_x["case"] + 4, y, lbl, fontsize=9.6, weight="bold", color=ink, va="center")
        ax_top.text(col_x["flights"], y, rip["flights"], fontsize=9.5, color=muted, ha="right", va="center")

        # Paired horizontal bars for denied counts.
        ax_top.barh(y + 6.5, dip * bar_scale, left=col_x["bar0"], height=10.0, color=rust, zorder=2)
        if dls > 0:
            ax_top.barh(y - 6.5, dls * bar_scale, left=col_x["bar0"], height=10.0, color=teal, zorder=2)
            ax_top.text(col_x["bar0"] + dls * bar_scale + 5, y - 6.5, f"{dls}",
                        fontsize=8.2, weight="bold", color=teal, va="center")
        else:
            ax_top.text(col_x["bar0"] + 3, y - 6.5, "0  (100% served)",
                        fontsize=8.2, weight="bold", color=teal, va="center")
        ax_top.text(col_x["bar0"] + dip * bar_scale + 5, y + 6.5, f"{dip}",
                    fontsize=8.2, color=rust, va="center")

        ax_top.text(col_x["denied"], y, f"{dip} → {dls}", fontsize=9.4, weight="bold",
                    color=teal, ha="right", va="center")
        ax_top.text(col_x["cost_ip"], y, f"{cip:,.0f}", fontsize=9.4, color=rust, ha="right", va="center")
        ax_top.text(col_x["cost_ls"], y, f"{cls:,.0f}", fontsize=9.4, weight="bold", color=teal,
                    ha="right", va="center")
        ax_top.text(col_x["cost_chg"], y, f"{cls / cip - 1:+.1%}", fontsize=9.4, weight="bold",
                    color=teal, ha="right", va="center")
        ax_top.text(col_x["opt_t"], y, f"{fip:.0f}s → {fls:.0f}s", fontsize=9.2, color=ink,
                    ha="right", va="center")
        ax_top.text(col_x["solve_chg"], y, f"{sls / sip - 1:+.1%}", fontsize=9.4, weight="bold",
                    color=teal, ha="right", va="center")

    w150_cost_pcts = [
        100.0 * (float(pairs_by_id[p]["boolean_ls"]["objective_cost"]) /
                 float(pairs_by_id[p]["ip"]["objective_cost"]) - 1.0)
        for p in w150_pids
    ]
    w150_solve_pcts = [
        100.0 * (float(pairs_by_id[p]["boolean_ls"]["solve_s"]) /
                 float(pairs_by_id[p]["ip"]["solve_s"]) - 1.0)
        for p in w150_pids
    ]
    w150_opt_ls_s = [float(pairs_by_id[p]["boolean_ls"]["final_opt_wall_s"]) for p in w150_pids]
    w150_opt_ip_s = [float(pairs_by_id[p]["ip"]["final_opt_wall_s"]) for p in w150_pids]
    w150_full_cnt = sum(1 for p in w150_pids if int(pairs_by_id[p]["boolean_ls"]["denied"]) == 0)
    ax_top.text(
        0, 11,
        f"w150_d2 summary: boolean_ls beats IP on service and cost in {len(w150_pids)}/{len(w150_pids)} pairs "
        f"({max(w150_cost_pcts):+.1f}% to {min(w150_cost_pcts):+.1f}% cost; "
        f"{max(w150_solve_pcts):+.1f}% to {min(w150_solve_pcts):+.1f}% total wall), "
        f"opt {min(w150_opt_ls_s):.0f}–{max(w150_opt_ls_s):.0f} s vs {min(w150_opt_ip_s):.0f}–{max(w150_opt_ip_s):.0f} s.",
        fontsize=9.1, color=teal, weight="bold", va="center",
    )

    # Bottom-left panel: Cost penalty on all 21 optimal-IP pairs (w60_d2, steady2p5m, legacy400).
    ax_cost = fig.add_axes([0.068, 0.095, 0.425, 0.345])
    opt_sorted = sorted(
        opt_pids,
        key=lambda pid: (float(pairs_by_id[pid]["boolean_ls"]["objective_cost"]) /
                         float(pairs_by_id[pid]["ip"]["objective_cost"]) - 1.0),
    )
    pct_gaps = [
        100.0 * (float(pairs_by_id[pid]["boolean_ls"]["objective_cost"]) /
                 float(pairs_by_id[pid]["ip"]["objective_cost"]) - 1.0)
        for pid in opt_sorted
    ]
    abs_deltas = [
        float(pairs_by_id[pid]["boolean_ls"]["objective_cost"]) -
        float(pairs_by_id[pid]["ip"]["objective_cost"])
        for pid in opt_sorted
    ]
    y_pos = np.arange(len(opt_sorted))
    bar_colors = [
        slate if pairs_by_id[pid]["ip"]["suite"] == "w60_d2" else
        ("#2a6f97" if pairs_by_id[pid]["ip"]["suite"] == "steady2p5m" else teal)
        for pid in opt_sorted
    ]
    ax_cost.barh(y_pos, pct_gaps, height=0.68, color=bar_colors, alpha=0.92)
    labels_left = []
    for pid in opt_sorted:
        r = pairs_by_id[pid]["ip"]
        suite_tag = {"w60_d2": "w60", "steady2p5m": "s25", "legacy400": "leg"}[r["suite"]]
        arm_tag = "" if r["arm"] == "pr184_br" else f" {r['arm']}"
        labels_left.append(f"{suite_tag} s{r['seed']} {walk_short[r['walk']]}{arm_tag}")
    ax_cost.set_yticks(y_pos, labels_left, fontsize=7.9, color=ink)
    for yi, pct, dc in zip(y_pos, pct_gaps, abs_deltas):
        ax_cost.text(pct + 0.35, yi, f"+{pct:.1f}% (+{dc:,.0f})",
                     va="center", ha="left", fontsize=7.4, color=muted)
    ax_cost.set_xlim(0, max(pct_gaps) * 1.46)
    ax_cost.set_xlabel("Objective cost above proved-optimal IP (%)", fontsize=9.3, color=ink)
    ax_cost.set_title("Regime 2: Optimal-IP pairs (21/21 served 100% in both)", loc="left",
                      fontsize=11.5, weight="bold", color=ink, pad=8)
    ax_cost.grid(axis="x", color="#e4ecf0", lw=0.8)
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)
    ax_cost.tick_params(axis="x", colors=muted, labelsize=8.8)
    from matplotlib.patches import Patch
    ax_cost.legend(
        handles=[
            Patch(facecolor="#2a6f97", label="steady2p5m (15)"),
            Patch(facecolor=teal, label="legacy400 (3)"),
            Patch(facecolor=slate, label="w60_d2 (3)"),
        ],
        loc="lower right", frameon=False, fontsize=8.0, labelcolor=ink,
    )

    # Bottom-right panel: Final-stage wall time comparison + regime summary card.
    ax_time = fig.add_axes([0.585, 0.250, 0.382, 0.190])
    suite_groups = (
        ("w60_d2 (3 pairs)", [pid for pid in opt_pids if pairs_by_id[pid]["ip"]["suite"] == "w60_d2"]),
        ("steady2p5m (15 pairs)", [pid for pid in opt_pids if pairs_by_id[pid]["ip"]["suite"] == "steady2p5m"]),
        ("legacy400 (3 pairs)", [pid for pid in opt_pids if pairs_by_id[pid]["ip"]["suite"] == "legacy400"]),
        ("w150_d2 (8 pairs)", w150_pids),
    )
    gx = np.arange(len(suite_groups))
    mean_ip_t = [np.mean([float(pairs_by_id[p]["ip"]["final_opt_wall_s"]) for p in grp])
                 for _, grp in suite_groups]
    mean_ls_t = [np.mean([float(pairs_by_id[p]["boolean_ls"]["final_opt_wall_s"]) for p in grp])
                 for _, grp in suite_groups]
    w = 0.34
    ax_time.bar(gx - w / 2, mean_ip_t, width=w, color=rust, label="ip (Gurobi 32T)")
    ax_time.bar(gx + w / 2, mean_ls_t, width=w, color=teal, label="boolean_ls")
    for xi, tip, tls in zip(gx, mean_ip_t, mean_ls_t):
        ax_time.text(xi - w / 2, tip * 1.08 + 1.0, f"{tip:.1f}s", ha="center", va="bottom",
                     fontsize=8.0, color=rust, weight="bold")
        ax_time.text(xi + w / 2, tls * 1.08 + 1.0, f"{tls:.1f}s", ha="center", va="bottom",
                     fontsize=8.0, color=teal, weight="bold")
    ax_time.set_yscale("log")
    ax_time.set_ylim(1.5, 1600)
    ax_time.set_xticks(gx, [g for g, _ in suite_groups], fontsize=8.3, color=ink)
    ax_time.set_ylabel("Mean final-opt time (s, log)", fontsize=9.0, color=ink)
    ax_time.set_title("Final-stage wall time by benchmark suite", loc="left",
                      fontsize=11.3, weight="bold", color=ink, pad=8)
    ax_time.grid(axis="y", color="#e4ecf0", lw=0.8)
    ax_time.spines["top"].set_visible(False)
    ax_time.spines["right"].set_visible(False)
    ax_time.tick_params(axis="y", colors=muted, labelsize=8.5)
    ax_time.legend(loc="upper left", frameon=False, fontsize=8.6, labelcolor=ink)

    ax_note = fig.add_axes([0.545, 0.064, 0.425, 0.136])
    ax_note.set_xlim(0, 100)
    ax_note.set_ylim(0, 100)
    ax_note.axis("off")
    ax_note.add_patch(FancyBboxPatch((0, 0), 100, 98, boxstyle="round,pad=0.6,rounding_size=3.0",
                                     facecolor=bg_soft, edgecolor=border, lw=1.1))
    min_gap, max_gap = min(pct_gaps), max(pct_gaps)
    min_rev_gap = min(
        100.0 * (float(pairs_by_id[p]["ip"]["revenue"]) -
                 float(pairs_by_id[p]["boolean_ls"]["revenue"])) /
        float(pairs_by_id[p]["ip"]["revenue"])
        for p in opt_pids
    )
    max_rev_gap = max(
        100.0 * (float(pairs_by_id[p]["ip"]["revenue"]) -
                 float(pairs_by_id[p]["boolean_ls"]["revenue"])) /
        float(pairs_by_id[p]["ip"]["revenue"])
        for p in opt_pids
    )
    ax_note.text(3.2, 82, "Takeaway across both operating regimes", fontsize=9.6, weight="bold", color=ink)
    ax_note.text(3.2, 62, f"• Optimal-IP cases (21/21): boolean_ls adds +{min_gap:.1f}% to +{max_gap:.1f}% delay cost",
                 fontsize=8.3, color=ink)
    ax_note.text(5.2, 46, f"({min_rev_gap:.3f}%–{max_rev_gap:.3f}% of total flight revenue).",
                 fontsize=8.3, color=muted)
    ax_note.text(
        3.2, 27,
        f"• Extreme 2× stress ({len(w150_pids)}/{len(w150_pids)} w150_d2, 600 s MIP cap): boolean_ls serves",
        fontsize=8.3, color=teal, weight="bold",
    )
    ax_note.text(
        5.2, 11,
        f"100% on {w150_full_cnt}/{len(w150_pids)} cases & cuts cost "
        f"{-max(w150_cost_pcts):.1f}%–{-min(w150_cost_pcts):.1f}% in "
        f"{min(w150_opt_ls_s):.0f}–{max(w150_opt_ls_s):.0f} s (vs. {min(w150_opt_ip_s):.0f}–{max(w150_opt_ip_s):.0f} s IP).",
        fontsize=8.3, color=teal, weight="bold",
    )

    fig.text(0.032, 0.022,
             "Source: context/figures/zeta_boolean_ls_profile.csv (58 audited SuperCloud runs; PR #187 stacked on PR #184; "
             "0 collisions, 0 capacity violations, valid lower bounds).",
             fontsize=8.5, color=muted)
    _save(fig, "zeta_boolean_ls_profile")


FIGURES = (
    fig_enroute_rulers, fig_corridor_box_extension, fig_exit_radius, fig_segment_overlaps_column,
    fig_fold_corners, fig_altitude_ladder, fig_segment_frame, fig_hub_placement,
    fig_hex_lattice_overhead, fig_read_envelope,
    fig_search_window, fig_hex_layout, fig_rasterisation_coverage, fig_cell_blocking,
    fig_takeoff_fan, fig_batched_turns, fig_hover_tail_steps,
    fig_sipp_safe_intervals, fig_itinerary_reservation,
    fig_lns_anytime_loop, fig_lns_destroy_operators, fig_lns_drop_vs_sync,
    fig_od_hop_ellipse, fig_pricing_dag, fig_label_dp_dominance, fig_completion_envelope,
    fig_cg_loop, fig_pricing_pool_schedule, fig_pricing_pool_tail_stealing,
    fig_colgen_certificate_reuse,
    fig_zeta_spatial_density,
    fig_zeta_boolean_ls_vs_ip_mechanism,
    fig_zeta_boolean_ls_profile,
    fig_fix_own_column_interior, fig_fix_parked_aircraft_pad, fig_fix_return_ground_hold,
)


def main() -> None:
    """Render every figure in :data:`FIGURES` to ``context/figures/``."""
    for fig_fn in FIGURES:
        fig_fn()


if __name__ == "__main__":
    main()
