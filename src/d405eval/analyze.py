"""Plots for choosing a camera mounting distance.

    d405-analyze theory  [--out docs/theory.png] [--band 120 230]
    d405-analyze results captures/session_*/snapshots.csv [more.csv ...] [--out report.png]

``theory``  : stereo noise / lateral resolution / field of view vs depth for 848x480 and 1280x720.
``results`` : measured fill rate, temporal noise and point density vs distance, one line per CSV.
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import footprint_mm_per_px, min_z_mm, theoretical_noise_mm  # noqa: E402

# Validated categorical palette, fixed order (slot 1 blue, 2 orange, 3 aqua) — see README "Figures".
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID, BAND, SURFACE = "#191919", "#666666", "#e6e6e6", "#f1f1f1", "#ffffff"

# Typical D405 factory intrinsics (fx scales with width) and stereo baseline.
D405_FX_848 = 429.2
D405_BASELINE_MM = 18.0
MODES = [("848x480", 848, D405_FX_848), ("1280x720", 1280, D405_FX_848 * 1280 / 848)]


def _style(ax, title, ylabel, xlabel="Depth Z [mm]"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)


def _band(ax, band):
    if band:
        ax.axvspan(band[0], band[1], color=BAND, zorder=0)
        ax.text((band[0] + band[1]) / 2, 0.98, "candidate\nmount range", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=INK_2)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)


def plot_theory(out, band=(120, 230), baseline=D405_BASELINE_MM, zmax=300):
    z = np.linspace(40, zmax, 400)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), dpi=150, facecolor=SURFACE)
    panels = [
        ("Depth noise (theory)", "σz [mm]", lambda fx: theoretical_noise_mm(z, fx, baseline)),
        ("Lateral resolution", "mm per pixel", lambda fx: footprint_mm_per_px(z, fx)),
        ("Field of view width", "FOV width [mm]", None),
    ]
    for ax, (title, ylabel, fn) in zip(axes, panels, strict=False):
        _style(ax, title, ylabel)
        _band(ax, band)
        if fn is None:  # FOV depends on the lens, not the resolution → one line
            _, width, fx = MODES[0]
            y = z * width / fx
            ax.plot(z, y, color=INK, linewidth=2)
            _end_label(ax, z[-1], y[-1], "both modes")
            for color, (mname, mw, mfx) in zip(SERIES, MODES, strict=False):
                zmin = min_z_mm(mfx, baseline)
                ax.plot([zmin], [zmin * mw / mfx], "o", color=color, markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=2)
                ax.annotate(f"min Z {mname}", (zmin, zmin * mw / mfx), xytext=(8, -4), textcoords="offset points",
                            fontsize=7.5, color=INK, va="top")
            ax.set_xlim(40, zmax + 45)
            ax.set_ylim(bottom=0)
            continue
        for color, (name, _width, fx) in zip(SERIES, MODES, strict=False):
            zmin = min_z_mm(fx, baseline)
            y = fn(fx)
            ok = z >= zmin
            ax.plot(z[~ok], y[~ok], color=color, linewidth=2, linestyle=(0, (2, 2)), alpha=0.6)
            ax.plot(z[ok], y[ok], color=color, linewidth=2, label=name, solid_capstyle="round")
            ax.plot([zmin], [np.interp(zmin, z, y)], "o", color=color, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=2)
            _end_label(ax, z[-1], y[-1], name)
        ax.set_xlim(40, zmax + 45)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.85), labelcolor=INK)
    fig.text(0.01, 0.01, f"D405 stereo baseline {baseline:.0f} mm, subpixel RMS 0.08 px. "
             "Dot = minimum measurable depth (126 px disparity range); dashed = below it.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(f"saved {out}")


def _read(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    xkey = "mount_mm" if "mount_mm" in rows[0] else "target_mm"
    tkey = "temp_std_mm"
    zkey = "roi_z_mm" if "roi_z_mm" in rows[0] else "z_med_mm"
    # several snapshots per distance → average them
    by_x = {}
    for r in rows:
        by_x.setdefault(float(r[xkey]), []).append(r)

    def col(key):
        out = []
        for x in sorted(by_x):
            v = [float(r[key]) for r in by_x[x] if r.get(key) not in (None, "", "nan")]
            out.append(np.nanmean(v) if v else np.nan)
        return np.array(out)

    data = dict(x=np.array(sorted(by_x)), xkey=xkey, fill=col("fill_pct"), tstd=col(tkey), z=col(zkey))
    data["density"] = col("pts_per_cm2") if "pts_per_cm2" in rows[0] else np.full(len(data["x"]), np.nan)
    data["label"] = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return data


def plot_results(paths, out, band=(120, 230)):
    sets = [d for d in (_read(p) for p in paths) if d is not None][:3]  # cap: 3 series validate all-pairs
    if not sets:
        raise SystemExit("no rows found")
    xlabel = "Mount distance: camera → tool tip [mm]" if sets[0]["xkey"] == "mount_mm" else "Target distance [mm]"
    panels = [("ROI fill rate", "fill [%]", "fill", 95.0, "95 % goal"),
              ("Temporal noise", "median per-pixel std [mm]", "tstd", 0.5, "0.5 mm goal"),
              ("Point density in ROI", "points / cm²", "density", None, None)]
    if all(np.all(np.isnan(d["density"])) for d in sets):
        panels = panels[:2]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.0), dpi=150, facecolor=SURFACE)
    for ax, (title, ylabel, key, goal, goal_label) in zip(np.atleast_1d(axes), panels, strict=False):
        _style(ax, title, ylabel, xlabel)
        if band and (min(d["x"].min() for d in sets) < band[0] or max(d["x"].max() for d in sets) > band[1]):
            _band(ax, band)  # only useful when data extends beyond the candidate range
        if goal is not None:
            ax.axhline(goal, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(goal_label, (1, goal), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
        for color, d in zip(SERIES, sets, strict=False):
            ax.plot(d["x"], d[key], color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=d["label"])
            if len(sets) <= 3 and np.isfinite(d[key][-1]):
                _end_label(ax, d["x"][-1], d[key][-1], d["label"] if len(sets) > 1 else f"{d[key][-1]:.3g}")
        if key == "fill":
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(bottom=0)
    if len(sets) > 1:
        np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    print(f"saved {out}")

    # markdown table for notes / PR descriptions
    for d in sets:
        print(f"\n### {d['label']}\n")
        print(f"| {d['xkey']} | ROI Z [mm] | fill % | temporal std [mm] | pts/cm² |\n|---|---|---|---|---|")
        for i, x in enumerate(d["x"]):
            print(f"| {x:.0f} | {d['z'][i]:.1f} | {d['fill'][i]:.1f} | {d['tstd'][i]:.3f} | {d['density'][i]:.0f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("theory")
    t.add_argument("--out", default="docs/theory.png")
    t.add_argument("--band", type=float, nargs=2, default=(120, 230))
    t.add_argument("--baseline", type=float, default=D405_BASELINE_MM)
    r = sub.add_parser("results")
    r.add_argument("csv", nargs="+")
    r.add_argument("--out", default="report.png")
    r.add_argument("--band", type=float, nargs=2, default=(120, 230))
    a = ap.parse_args()
    if a.cmd == "theory":
        plot_theory(a.out, tuple(a.band), a.baseline)
    else:
        plot_results(a.csv, a.out, tuple(a.band))


if __name__ == "__main__":
    main()
