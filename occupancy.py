#!/usr/bin/env python3
"""
Occupancy heatmap and trajectory figure for the three-chamber assay.

Draws two sessions side by side on a shared colour scale: a binned occupancy
map in seconds per bin, with the animal's path overlaid. Saves each panel
separately plus a standalone colourbar, so they can be arranged freely in a
figure.

Panels are placed in raw video coordinates taken from each session's
metadata.json, so the two share a coordinate frame without any manual
alignment. If metadata.json is absent, the shared extent is taken from the
data.

Run:
    python heatmap.py \
        --a /path/to/sessionA/per_frame_data.csv --label-a "Halo OFF" \
        --b /path/to/sessionB/per_frame_data.csv --label-b "Halo ON" \
        --out-dir /path/to/figures
"""
import os, json, argparse, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import Normalize


# ----------------------------------------------------------------- loading
def load_session(csv_path, start_frame, z_thresh, max_jump):
    """Read one session's tracking, trimmed and cleaned of tracking failures."""
    if not os.path.exists(csv_path):
        sys.exit(f"ERROR: not found -> {csv_path}")
    df = pd.read_csv(csv_path)
    n0 = len(df)

    if start_frame:
        df = df[df["frame"] >= start_frame]

    # Drop frames the animal could not physically have reached. A mouse moves
    # a couple of pixels between frames at 13 fps; a 400 px step in one frame
    # is the model losing the animal and guessing. These are dropped rather
    # than kept, because the coordinate is not a position the mouse occupied.
    n_jump = 0
    if max_jump:
        step = np.hypot(df["x"].diff(), df["y"].diff())
        bad = step > max_jump
        n_jump = int(bad.sum())
        df = df[~bad]

    # Reject remaining spatial outliers. z_thresh=3 removes ~0.3% of a normal
    # distribution. Lower values bite into real chamber visits, because the
    # side chambers are exactly the positions furthest from the mean.
    n_out = 0
    if z_thresh is not None:
        xz = (df["x"] - df["x"].mean()) / df["x"].std()
        yz = (df["y"] - df["y"].mean()) / df["y"].std()
        keep = (np.abs(xz) < z_thresh) & (np.abs(yz) < z_thresh)
        n_out = int((~keep).sum())
        df = df[keep]

    print(f"  {os.path.basename(os.path.dirname(csv_path))}: "
          f"{n0} frames -> {len(df)} used ({100*len(df)/n0:.1f}%)"
          f"  [{n_jump} jumps, {n_out} outliers dropped]")
    return df


def path_with_gaps(df):
    """
    Trajectory x, y with NaN inserted wherever frames are missing.

    matplotlib skips NaN, so the line breaks instead of being drawn straight
    across a gap left by dropped frames.
    """
    x = df["x"].to_numpy(float).copy()
    y = df["y"].to_numpy(float).copy()
    f = df["frame"].to_numpy()
    brk = np.flatnonzero(np.diff(f) > 1) + 1
    if len(brk):
        x = np.insert(x, brk, np.nan)
        y = np.insert(y, brk, np.nan)
    return x, y


def canvas_from_metadata(csv_path):
    """(width, height) from the session's metadata.json, or None."""
    meta = os.path.join(os.path.dirname(csv_path), "metadata.json")
    if not os.path.exists(meta):
        return None
    try:
        m = json.load(open(meta))
        return int(m["width"]), int(m["height"])
    except Exception:
        return None


# -------------------------------------------------------------- occupancy
def binned_occupancy(df, bins, fps, x_range, y_range, blur=5):
    """Seconds spent per spatial bin. Rows ascend in y."""
    h, _, _ = np.histogram2d(df["x"], df["y"], bins=bins,
                             range=[x_range, y_range])
    h = h.T / fps                       # frames -> seconds, rows = y
    if blur:
        h = cv2.GaussianBlur(h, (blur, blur), 0)
    return h


def soft_turbo():
    """Turbo with the bottom end faded to light grey rather than dark blue."""
    turbo = matplotlib.colormaps["turbo"].resampled(256)
    cols = turbo(np.linspace(0, 1, 256))
    cols[:10] = np.linspace([0.9, 0.9, 0.9, 1], cols[10], 10)
    return mcolors.ListedColormap(cols)


# ------------------------------------------------------------------ figure
def plot_panel(df, occ, extent, cmap, norm, out_file, title=None,
               show_path=True):
    x_min, x_max, y_min, y_max = extent
    fig, ax = plt.subplots(figsize=(5, 2.2), facecolor="white")
    ax.set_facecolor("#F5F5F5")

    # origin="lower" puts the first row of the histogram (lowest y) at the
    # bottom, matching the video. The trajectory then needs no flipping.
    ax.imshow(occ, extent=[x_min, x_max, y_min, y_max],
              cmap=cmap, norm=norm, origin="lower",
              interpolation="bilinear", aspect="auto")

    if show_path:
        px, py = path_with_gaps(df)
        ax.plot(px, py, color="black", linewidth=0.4, alpha=0.25)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    if title:
        ax.set_title(title, fontsize=13, weight="bold")
    ax.axis("off")

    fig.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_file}")


def plot_colorbar(cmap, norm, out_file):
    fig, ax = plt.subplots(figsize=(0.6, 2.5), facecolor="white")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax)
    cb.set_label("Time spent (s per bin)", fontsize=11)
    cb.ax.tick_params(labelsize=10)
    fig.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_file}")


# -------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="first session's per_frame_data.csv")
    p.add_argument("--b", required=True, help="second session's per_frame_data.csv")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fps", type=float, default=13.0,
                   help="frame rate, for converting frames to seconds (default 13)")
    p.add_argument("--bins", type=int, default=50,
                   help="bins along each axis (default 50)")
    p.add_argument("--start-frame", type=int, default=0,
                   help="skip frames before this (default 0, use everything)")
    p.add_argument("--z-thresh", type=float, default=3.0,
                   help="outlier rejection in SDs (default 3; values near 1 "
                        "discard real chamber visits)")
    p.add_argument("--max-jump", type=float, default=100.0,
                   help="drop frames that move more than this many pixels "
                        "from the previous frame (default 100; these are "
                        "tracking failures, not movement). 0 disables.")
    p.add_argument("--extent", choices=["data", "canvas"], default="data",
                   help="'data' (default) crops to the two animals' combined "
                        "range; 'canvas' uses the full video frame from "
                        "metadata.json. Either way both panels share one window.")
    p.add_argument("--no-path", action="store_true",
                   help="omit the trajectory overlay")
    p.add_argument("--titles", action="store_true",
                   help="draw the labels on the panels")
    args = p.parse_args()

    if os.path.abspath(args.a) == os.path.abspath(args.b):
        sys.exit("ERROR: --a and --b are the same file. The two panels would "
                 "show the same animal.")

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading:")
    da = load_session(args.a, args.start_frame, args.z_thresh, args.max_jump)
    db = load_session(args.b, args.start_frame, args.z_thresh, args.max_jump)
    if not len(da) or not len(db):
        sys.exit("ERROR: a session has no frames left after filtering.")

    # --- shared coordinate frame, identical for both panels, no nudging
    ca, cb_ = canvas_from_metadata(args.a), canvas_from_metadata(args.b)
    if ca and cb_ and ca != cb_:
        print(f"!! videos differ in size ({ca} vs {cb_}) — the two panels are "
              f"not strictly comparable in absolute coordinates")

    if args.extent == "canvas":
        if not ca:
            sys.exit("ERROR: --extent canvas needs metadata.json beside the CSV")
        x_min, y_min = 0.0, 0.0
        x_max, y_max = float(ca[0]), float(ca[1])
        print(f"Extent: full video canvas, {ca[0]} x {ca[1]} px")
    else:
        # Union of both animals' positions, so the window is shared. This
        # crops away empty arena but never moves either animal's coordinates.
        x_min = min(da.x.min(), db.x.min()); x_max = max(da.x.max(), db.x.max())
        y_min = min(da.y.min(), db.y.min()); y_max = max(da.y.max(), db.y.max())
        xp, yp = (x_max - x_min) * 0.05, (y_max - y_min) * 0.05
        x_min -= xp; x_max += xp; y_min -= yp; y_max += yp
        print(f"Extent: shared data range, x {x_min:.0f}-{x_max:.0f}, "
              f"y {y_min:.0f}-{y_max:.0f} px")

    extent = (x_min, x_max, y_min, y_max)
    xr, yr = [x_min, x_max], [y_min, y_max]

    occ_a = binned_occupancy(da, args.bins, args.fps, xr, yr)
    occ_b = binned_occupancy(db, args.bins, args.fps, xr, yr)

    norm = Normalize(vmin=0, vmax=max(occ_a.max(), occ_b.max()))
    cmap = soft_turbo()
    print(f"Shared colour scale: 0 to {norm.vmax:.2f} s per bin")

    def safe(s):
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in s).strip()

    print("Saving:")
    plot_panel(da, occ_a, extent, cmap, norm,
               os.path.join(args.out_dir, f"heatmap_{safe(args.label_a)}.png"),
               args.label_a if args.titles else None, not args.no_path)
    plot_panel(db, occ_b, extent, cmap, norm,
               os.path.join(args.out_dir, f"heatmap_{safe(args.label_b)}.png"),
               args.label_b if args.titles else None, not args.no_path)
    plot_colorbar(cmap, norm, os.path.join(args.out_dir, "heatmap_colorbar.png"))


if __name__ == "__main__":
    main()
