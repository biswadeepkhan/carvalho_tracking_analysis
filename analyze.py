#!/usr/bin/env python3
"""
Preference analysis for the three-chamber observation assay.

For each tracked video, measures how long the observer spent on the fight side
versus the other side, and how much of that time it was oriented toward the
chamber it occupied ("observing" rather than merely present). Reports a
preference index per animal and tests it across the group.

The fight side is taken from the filename:
    "_b" in the name  -> fight on the LEFT
    "_v" in the name  -> fight on the RIGHT

Run:
    python analyze_prefs.py --results /path/to/results --videos /path/to/videos
"""
import os, glob, argparse, sys
import cv2
import numpy as np, pandas as pd
from scipy import stats

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")

# Fraction of the video's frames that must be tracked for a session to be
# analysed. Sessions below this stopped early and are excluded.
MIN_PCT_COMPLETE = 99.0


# ----------------------------------------------------------------- helpers
def fight_side_from_name(name):
    """Left / Right / None. Raises if the filename matches both markers."""
    has_b, has_v = "_b" in name, "_v" in name
    if has_b and has_v:
        raise ValueError(
            f"{name}: filename contains both '_b' and '_v' — side is ambiguous"
        )
    if has_b:
        return "Left"
    if has_v:
        return "Right"
    return None


def find_video(videos_dir, name):
    """Full path to the video for this session, or None."""
    for ext in VIDEO_EXTS:
        p = os.path.join(videos_dir, name + ext)
        if os.path.exists(p):
            return p
    return None


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="folder of per-video result subfolders")
    ap.add_argument("--videos", required=True,
                    help="folder of source video files")
    ap.add_argument("--fps", type=float, default=13.0,
                    help="acquisition frame rate used to convert frames to "
                         "seconds (default 13; the value in the video header "
                         "is reported for comparison but not used)")
    ap.add_argument("--out", default=None,
                    help="output CSV (default: preference_summary.csv inside "
                         "--results)")
    args = ap.parse_args()

    out_csv = args.out or os.path.join(args.results, "preference_summary.csv")
    FPS = args.fps

    rows, missing, ambiguous, unlabelled = [], [], [], []

    for d in sorted(glob.glob(os.path.join(args.results, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        csv = os.path.join(d, "per_frame_data.csv")
        if not os.path.exists(csv):
            continue

        # --- which side is the fight on
        try:
            fight = fight_side_from_name(name)
        except ValueError as e:
            ambiguous.append(str(e))
            continue
        if fight is None:
            unlabelled.append(name)
            continue
        other = "Right" if fight == "Left" else "Left"

        df = pd.read_csv(csv)

        # --- frame count and header fps from the video itself
        vid = find_video(args.videos, name)
        if vid is None:
            missing.append(name)
            continue
        cap = cv2.VideoCapture(vid)
        hdr_fps = cap.get(cv2.CAP_PROP_FPS)
        n_hdr   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        pct = 100.0 * len(df) / n_hdr if n_hdr else np.nan

        # --- occupancy and observing, in seconds
        in_fight = (df.zone == fight)
        in_other = (df.zone == other)
        # facing is already zone-conditional: it is 1 only when the animal is
        # inside a side chamber and oriented toward that chamber.
        occ_f = in_fight.sum() / FPS
        occ_o = in_other.sum() / FPS
        obs_f = (in_fight & (df.facing == 1)).sum() / FPS
        obs_o = (in_other & (df.facing == 1)).sum() / FPS

        rows.append(dict(
            video=name, fight_side=fight,
            fps_used=FPS, fps_header=hdr_fps,
            frames_tracked=len(df), frames_in_video=n_hdr, pct_complete=pct,
            occ_fight=occ_f, occ_other=occ_o,
            obs_fight=obs_f, obs_other=obs_o,
            PI_occ=(occ_f - occ_o) / (occ_f + occ_o) if occ_f + occ_o else np.nan,
            PI_obs=(obs_f - obs_o) / (obs_f + obs_o) if obs_f + obs_o else np.nan,
        ))

    # ------------------------------------------------------- what was skipped
    for m in ambiguous:
        print(f"!! {m}")
    if unlabelled:
        print(f"!! no '_b' or '_v' in the name, side unknown: {unlabelled}")
    if missing:
        print(f"!! video file not found (checked {', '.join(VIDEO_EXTS)}): "
              f"{missing}")
        print("   These are excluded. This is a missing FILE, not failed "
              "tracking.")

    r = pd.DataFrame(rows)
    if not len(r):
        sys.exit("No sessions analysed — check --results and --videos.")

    pd.set_option("display.width", 200)
    print()
    print(r[["video", "fight_side", "fps_header", "frames_tracked",
             "pct_complete", "occ_fight", "occ_other", "PI_occ", "PI_obs"]]
          .round(2).to_string(index=False))

    # --- sanity check on the frame rate
    hdrs = r.fps_header.round(2).unique()
    if len(hdrs) > 1:
        print(f"\n!! videos report different frame rates in their headers: "
              f"{list(hdrs)}")
        print(f"   All times were computed with --fps {FPS}. If the rate truly "
              f"varies between videos, the seconds are not comparable across "
              f"animals and you must set it per video.")
    elif not np.isclose(hdrs[0], FPS):
        print(f"\nNote: video headers report {hdrs[0]} fps; times computed "
              f"with {FPS} fps (pass --fps to change).")
        print("   Group statistics are unaffected by this — both sides are "
              "scaled identically — but the seconds printed above are not.")

    # ------------------------------------------------------------- exclusions
    bad = r[~(r.pct_complete >= MIN_PCT_COMPLETE)]
    if len(bad):
        print(f"\n!! tracking stopped early (< {MIN_PCT_COMPLETE}% of frames), "
              f"excluded: {list(bad.video)}")

    g = r[r.pct_complete >= MIN_PCT_COMPLETE]

    # ------------------------------------------------------------------ stats
    # Primary test: Wilcoxon signed-rank on fight vs other, chosen in advance
    # because n is small and the distributions are not assumed normal.
    # The paired t-test is reported alongside as a secondary check only.
    if len(g) >= 3:
        for lab, a, b, pi in [("occupancy", "occ_fight", "occ_other", "PI_occ"),
                              ("observing (facing)", "obs_fight", "obs_other", "PI_obs")]:
            print(f"\n--- {lab} (n={len(g)}) ---")
            print(f"fight  {g[a].mean():7.1f} +/- {g[a].sem():.1f} s")
            print(f"other  {g[b].mean():7.1f} +/- {g[b].sem():.1f} s")
            print(f"PI     {g[pi].mean():+7.3f} +/- {g[pi].sem():.3f}   "
                  f"(descriptive)")

            try:
                w, pw = stats.wilcoxon(g[a], g[b])
                print(f"PRIMARY   Wilcoxon signed-rank: W={w:.1f}, p={pw:.4f}")
            except ValueError as e:
                print(f"PRIMARY   Wilcoxon could not run: {e}")
            if len(g) < 6:
                print("          n < 6: two-sided Wilcoxon cannot reach "
                      "p < 0.05 regardless of effect size.")

            t, p = stats.ttest_rel(g[a], g[b])
            print(f"secondary paired t: t={t:.3f}, p={p:.4f}")
    else:
        print(f"\nOnly {len(g)} complete sessions — too few for group stats.")

    r.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
