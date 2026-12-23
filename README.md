# carvalho_tracking_analysis

Keypoint tracking for a mouse in a three-chamber arena, using a U-Net with a
ResNet34 encoder.

The tracker locates three points on the animal in every video frame — body
centre, nose and tail base — assigns it to one of three chambers, and records
whether its head is oriented toward the chamber it occupies. Output is one CSV
per video.

It was written for a three-chamber assay in which a test mouse can move freely
between two side chambers and a neutral centre, observing social stimuli
through the chamber walls.

Two scripts:

- **`track.py`** — runs the model over the videos and writes one CSV per video
- **`analyze.py`** — reads those CSVs and tests side preference across the group
- **`occupancy.py`** — occupancy heatmap and trajectory figure for two sessions

---

## Installation

```bash
git clone https://github.com/biswadeepkhan/carvalho_tracking_analysis.git
cd carvalho_tracking_analysis
pip install -r requirements.txt
```

Runs on CPU, CUDA, or Apple Silicon (MPS). The device is selected
automatically.

## Model weights

The trained weights are not in the repository. Download them from the
[v1.0 release](https://github.com/biswadeepkhan/carvalho_tracking_analysis/releases/tag/v1.0):

```bash
curl -L -o best_model_rtpp3.pth \
  https://github.com/biswadeepkhan/carvalho_tracking_analysis/releases/download/v1.0/best_model_rtpp3.pth
```

93 MB. `UNetKeypoint3`, three output channels.

---

## Usage

Two passes. Run setup once per batch of videos, then track.

### 1. Setup — define the chambers

```bash
python track.py --mode setup --videos /path/to/videos --out /path/to/results
```

For each video this opens a still frame and asks you to:

1. Drag a box around the **left** chamber, then press Enter
2. Drag a box around the **right** chamber, then press Enter
3. Click **two points** marking the vertical dividing lines, then press Enter

It writes `metadata.json` into a per-video folder under `--out`.

### 2. Track

```bash
python track.py --mode track \
  --videos /path/to/videos \
  --out /path/to/results \
  --model best_model_rtpp3.pth
```

Add `--live` to watch an overlay as it runs — useful for checking that the
keypoints and zone boundaries look right, but much slower.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | required | `setup` or `track` |
| `--videos` | `./videos` | folder of `.avi` files |
| `--out` | `./results` | where per-video folders are written |
| `--model` | `./best_model_rtpp3.pth` | trained weights |
| `--fps` | `13` | acquisition frame rate |
| `--live` | off | show tracking overlay during `--mode track` |

**The frame rate is a setting, not read from the video.** The header value on
the original footage was unreliable, so `FPS` is a constant, used for `time_s`,
`speed` and `acceleration`. If your recordings are not 13 fps, pass `--fps`.

---

## Output

One folder per video, each containing:

**`metadata.json`** — the chamber boxes and dividing lines from setup.

**`per_frame_data.csv`** — one row per frame:

| Column | Meaning |
|---|---|
| `video_id`, `frame`, `time_s` | source video, frame index, seconds |
| `x`, `y` | body centre, pixels |
| `nose_x`, `nose_y`, `tail_x`, `tail_y` | nose and tail base |
| `dir_x`, `dir_y` | unit heading vector, nose minus tail |
| `zone` | `Left`, `Center` or `Right` |
| `prior_zone` | zone on the previous frame |
| `facing` | 1 if oriented toward the occupied chamber, else 0 |
| `attack_flag` | unused, always `False` — see below |
| `aggressor_zone` | unused, always `Left` — see below |
| `dx`, `dy` | per-frame displacement |
| `speed` | pixels/second |
| `acceleration` | change in speed per second |
| `cumdist` | cumulative distance travelled, pixels |

---

## Preference analysis

`analyze.py` takes the tracking output and asks whether the observer preferred
the fight side over the other side, both in time spent there and in time spent
oriented toward it.

```bash
python analyze.py \
  --results /path/to/results \
  --videos  /path/to/videos
```

### Naming convention

The script reads the fight side from the video filename:

| Marker in filename | Fight chamber |
|---|---|
| `_b` | Left |
| `_v` | Right |

A name containing both markers is rejected rather than guessed at, and a name
containing neither is reported and skipped.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--results` | required | folder of per-video result subfolders |
| `--videos` | required | folder of source videos |
| `--fps` | `13` | frame rate used to convert frames to seconds |
| `--out` | `preference_summary.csv` in `--results` | output file |

### What it reports

Per session: seconds on each side, seconds observing each side, and a
preference index running from −1 (all time on the other side) through 0 (even)
to +1 (all time on the fight side).

Across the group: a Wilcoxon signed-rank test comparing the two sides, with a
paired t-test reported alongside as a secondary check. The preference index is
reported descriptively, not tested separately, to avoid testing one hypothesis
three ways.

Sessions whose tracking covers less than 99% of the video's frames are
excluded and listed. Sessions whose video file cannot be found are reported
separately — a missing file is not the same as failed tracking.

---

## Occupancy figures

`occupancy.py` draws two sessions side by side: a binned occupancy map in
seconds per bin, with the animal's path overlaid.

```bash
python occupancy.py \
  --a /path/to/sessionA/per_frame_data.csv --label-a "Halo OFF" \
  --b /path/to/sessionB/per_frame_data.csv --label-b "Halo ON" \
  --out-dir /path/to/figures
```

Writes one PNG per panel plus a standalone colourbar, so the pieces can be
arranged freely in a figure. Both panels share a colour scale and a coordinate
window, computed from the two animals together — neither animal's coordinates
are moved.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--a`, `--b` | required | the two sessions' CSVs (must differ) |
| `--label-a`, `--label-b` | `A`, `B` | panel names, used in the filenames |
| `--out-dir` | required | where the PNGs go |
| `--fps` | `13` | frame rate, for seconds per bin |
| `--bins` | `50` | bins along each axis |
| `--start-frame` | `0` | skip frames before this |
| `--z-thresh` | `3` | outlier rejection, in SDs |
| `--max-jump` | `100` | drop frames moving more than this many pixels in one frame |
| `--extent` | `data` | `data` crops to the animals' range, `canvas` uses the full video frame |
| `--no-path` | off | heatmap only, no trajectory |
| `--titles` | off | draw the labels on the panels |

### Cleaning

Two filters run before anything is plotted, and the counts are printed.

`--max-jump` removes frames whose position moved further than a mouse
physically can between frames. At 13 fps the animal typically moves about
2 px per frame, and the 95th percentile is around 12 px, so a 100 px step is
the model having lost the animal and returned a coordinate anyway. These are
roughly 0.5% of frames. The trajectory is broken wherever frames are removed,
rather than drawn straight across the gap.

`--z-thresh` rejects remaining spatial outliers. Keep it at 3. At 1 it
discards about 63% of frames, and discards them selectively: the side
chambers are the positions furthest from the mean, so they are removed first
and the heatmap collapses toward the centre.

---

## Known limitations

Read this before using the output.

**`attack_flag` and `aggressor_zone` are not populated.** Both are written with
fixed values on every row. Behavioural events and the side assignment were
handled downstream in the original analysis, not by the tracker. Ignore both
columns.

**`facing` is a wide cone.** `TOLERANCE_DEG = 140` means the heading counts as
facing the chamber unless it points almost directly away. This was chosen to
approximate the mouse visual field, which spans roughly 300°. It therefore
measures whether the chamber *could* fall in view, not whether the animal is
attending to it, and a randomly oriented animal scores "facing" about 78% of
the time. Narrow the constant if you want a stricter criterion. The value can
also be recomputed offline at any angle from the saved `dir_x`, `dir_y`, `x`,
`y` and the ROI centres in `metadata.json`, without re-running the tracker.

**`facing` is zero in the centre chamber** by construction, so the output
cannot describe an animal observing a side chamber from the middle.

**Keypoints carry no confidence value.** The decoder takes the argmax of each
heatmap and always returns a coordinate, so a failed frame is
indistinguishable from a good one. Screening on implausible nose-to-tail
distance catches most failures.

**No training code is included.** The architecture is in `track.py`, but the
dataset, labelling and training loop that produced the weights are not part of
this repository, so the model cannot currently be retrained on a different
arena.

---

## Citation

If you use this code, please cite the repository and the accompanying paper.
