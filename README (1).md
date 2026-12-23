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
---

## Citation

If you use this code, please cite the repository and the accompanying paper.

If you use this code, please cite the repository and the accompanying paper.

