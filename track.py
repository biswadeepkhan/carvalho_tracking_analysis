#!/usr/bin/env python3
"""
Full Keypoint-Based U-Net Tracking & Analysis Pipeline with Three Zones,
Per-Video Aggressor Specification, and TRACK_ONLY Mode.

Two modes:
  • --mode setup : click ROIs + zone lines for each video → saves metadata.json
  • --mode track : batch-process all videos headless (or with --live overlay)

Usage:
    python track.py --mode setup  --videos VIDEOS --out RESULTS
    python track.py --mode track  --videos VIDEOS --out RESULTS \
                                     --model best_model_rtpp3.pth [--live]

All paths default to ./videos, ./results and ./best_model_rtpp3.pth, and the
frame rate defaults to 13 fps; override any of them with --videos, --out,
--model and --fps.
"""
import os, sys, glob, json, time, math, argparse
from tqdm import tqdm
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torchvision.models as models

# =============================================================================
# 1) CONFIGURATION (edit these paths/params)
# =============================================================================

# Defaults. All three can be overridden on the command line with
# --videos, --out and --model, so there is no need to edit this file.
VIDEO_FOLDER = 'videos'                   # folder of .avi files
RESULTS_DIR  = 'results'                  # one subfolder written per video
MODEL_PATH   = 'best_model_rtpp3.pth'     # trained weights (see README)

IMG_SIZE         = (256, 256)
MAX_SPEED        = 500.0
GRID_NX, GRID_NY = 4, 4
TOLERANCE_DEG    = 140

# -----------------------------------------------------------------------------
# FRAME RATE
# -----------------------------------------------------------------------------
# The acquisition rate of the videos, in frames per second.
#
# This is the single source of truth for the frame rate. It is used for:
#   - time_s          (frame index -> seconds)
#   - speed           (pixels/frame -> pixels/second)
#   - acceleration
#   - the frame chosen for drawing ROIs during setup
#
# It is deliberately NOT read from the video header with
# cv2.CAP_PROP_FPS, because the header value on this dataset is unreliable.
# Override at the command line with --fps if your footage differs.
FPS = 13.0

# Seconds into the video at which setup grabs the still frame used for
# drawing the chamber ROIs and the two zone lines.
ROI_FRAME_SEC = 550

# per-video aggressor zone mapping:
AGGRESSOR_ZONE   = {
    'mouseA_session1': 'Left',
    'mouseB_session2': 'Right',
    # add more
}
ZONE_TO_INT      = {'Left': 0, 'Center': 1, 'Right': 2}
TRACK_ONLY       = True   # if False → run downstream HMM/GLM later

# =============================================================================
# 2) MODEL DEFINITION (must match your training)
# =============================================================================
class UNetKeypoint3(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        resnet = models.resnet34(pretrained=True)
        if in_channels != 3:
            resnet.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.enc1, self.enc2, self.enc3, self.enc4 = \
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        def dblconv(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1, bias=False),
                nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
                nn.Conv2d(oc, oc, 3, padding=1, bias=False),
                nn.BatchNorm2d(oc), nn.ReLU(inplace=True)
            )
        self.up4, self.dec4 = nn.ConvTranspose2d(512,256,2,2), dblconv(512,256)
        self.up3, self.dec3 = nn.ConvTranspose2d(256,128,2,2), dblconv(256,128)
        self.up2, self.dec2 = nn.ConvTranspose2d(128,64,2,2), dblconv(128,64)
        self.up1, self.dec1 = nn.ConvTranspose2d(64,64,2,2),  dblconv(64+64,64)
        self.up0, self.dec0 = nn.ConvTranspose2d(64,32,2,2),  dblconv(32+in_channels,32)
        self.out_conv     = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(e0)
        e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        u4 = self.up4(e4); d4 = self.dec4(torch.cat([u4,e3],1))
        u3 = self.up3(d4); d3 = self.dec3(torch.cat([u3,e2],1))
        u2 = self.up2(d3); d2 = self.dec2(torch.cat([u2,e1],1))
        u1 = self.up1(d2)
        e0r = nn.functional.interpolate(e0, size=u1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([u1,e0r],1))
        u0 = self.up0(d1); d0 = self.dec0(torch.cat([u0,x],1))
        return self.out_conv(d0)

def infer_keypoints(model, frame):
    H,W = frame.shape[:2]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inp = cv2.resize(img, IMG_SIZE).astype(np.float32)/255.0
    t   = torch.from_numpy(inp).permute(2,0,1).unsqueeze(0).to(next(model.parameters()).device)
    with torch.no_grad():
        preds = model(t)[0].cpu().numpy()
    pts=[]
    for k in range(3):
        f = np.argmax(preds[k])
        y,x = divmod(f, preds.shape[2])
        pts.append((int(x*W/preds.shape[2]), int(y*H/preds.shape[1])))
    return pts  # returns [(cx,cy),(nx,ny),(tx,ty)]

# =============================================================================
# 3) GUI SELECTORS (setup mode)
# =============================================================================
def select_chamber_rois(img):
    cv2.namedWindow("Draw LEFT chamber", cv2.WINDOW_NORMAL)
    left = cv2.selectROI("Draw LEFT chamber", img, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Draw LEFT chamber")
    cv2.namedWindow("Draw RIGHT chamber", cv2.WINDOW_NORMAL)
    right= cv2.selectROI("Draw RIGHT chamber", img, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Draw RIGHT chamber")
    return tuple(map(int,left)), tuple(map(int,right))

def select_zone_bounds(img):
    pts, disp = [], img.copy()
    def onclick(evt,x,y,flags,param):
        if evt==cv2.EVENT_LBUTTONDOWN and len(pts)<2:
            pts.append(x); cv2.circle(disp,(x,y),5,(0,255,255),-1)
    cv2.namedWindow("Click TWO vertical lines", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Click TWO vertical lines", onclick)
    while True:
        cv2.imshow("Click TWO vertical lines", disp)
        if cv2.waitKey(1) in (13,10): break
    cv2.destroyAllWindows()
    if len(pts)<2:
        w=img.shape[1]; return w//3, 2*w//3
    return tuple(sorted(pts))

# =============================================================================
# 4) SETUP PASS
# =============================================================================
def setup_all(videos):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for vp in videos:
        name  = os.path.splitext(os.path.basename(vp))[0]
        outd  = os.path.join(RESULTS_DIR,name)
        os.makedirs(outd, exist_ok=True)

        cap = cv2.VideoCapture(vp)
        start_frame = int(ROI_FRAME_SEC * FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        ret, frm = cap.read()
        if not ret:
            print(f"[setup] cannot read frame {start_frame} for {name}, trying frame 0 instead")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frm = cap.read()
        cap.release()
        if not ret:
            print(f"[setup] can't read {name}, skip"); continue

        left_roi, right_roi = select_chamber_rois(frm)
        x1,x2               = select_zone_bounds(frm)
        meta = {
            "video_id":      name,
            "left_roi":      left_roi,
            "right_roi":     right_roi,
            "zone_bounds":   [x1,x2],
            "FPS":           FPS,
            "width":         frm.shape[1],
            "height":        frm.shape[0]
        }
        with open(os.path.join(outd,"metadata.json"),"w") as f:
            json.dump(meta, f, indent=2)
        print(f"[setup] saved metadata for {name} (FPS={FPS}, ROI frame={start_frame})")

# =============================================================================
# 5) TRACK PASS
# =============================================================================
def track_all(videos, live=False):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model  = UNetKeypoint3().to(device)
    if not os.path.exists(MODEL_PATH):
        sys.exit("ERROR: model not found → "+MODEL_PATH)
    model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
    model.eval()
    cos_tol = math.cos(math.radians(TOLERANCE_DEG))

    for vp in videos:
        name = os.path.splitext(os.path.basename(vp))[0]
        outd = os.path.join(RESULTS_DIR,name)
        meta_f = os.path.join(outd,"metadata.json")
        if not os.path.exists(meta_f):
            print(f"[track] no metadata for {name}, skip"); continue
        with open(meta_f,"r") as f: meta = json.load(f)

        left_roi       = tuple(meta["left_roi"])
        right_roi      = tuple(meta["right_roi"])
        x1,x2          = meta["zone_bounds"]
        aggressor_zone = AGGRESSOR_ZONE.get(name, "Left")

        # Use the configured FPS, not the value stored in metadata.json.
        # Older metadata files were written with an unreliable header read
        # and may contain a wrong frame rate.
        meta_fps = meta.get("FPS")
        if meta_fps is not None and abs(float(meta_fps) - FPS) > 1e-6:
            print(f"[track] {name}: metadata.json says FPS={meta_fps}, using configured FPS={FPS}")

        cap   = cv2.VideoCapture(vp)
        total= int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        recs  = []

        if live:
            cv2.namedWindow("Live Tracking", cv2.WINDOW_NORMAL)

        for idx in tqdm(range(total), desc=name, unit='f'):
            ret,frm = cap.read()
            if not ret: break
            (cx,cy),(nx,ny),(tx,ty) = infer_keypoints(model, frm)

            # head‐dir unit
            v   = np.array([nx-tx, ny-ty],float)
            mag = np.linalg.norm(v)
            du  = v/mag if mag>1e-6 else np.array([0.0,0.0])

            # zone & select ROI for facing
            if cx<x1:
                zone,roi="Left", left_roi
            elif cx<x2:
                zone,roi="Center", None
            else:
                zone,roi="Right", right_roi

            # prior zone
            prior = recs[-1]["zone"] if recs else zone

            # facing?
            if roi:
                rx,ry,rw,rh = roi
                tgt = np.array([rx+rw/2, ry+rh/2])
                to_ch = tgt - np.array([cx,cy])
                to_ch_u = to_ch/np.linalg.norm(to_ch)
                facing = float(du.dot(to_ch_u) >= cos_tol)
            else:
                facing = 0.0

            recs.append({
                "video_id":      name,
                "frame":         idx,
                "time_s":        idx/FPS,
                "x":             cx, "y": cy,
                "nose_x":        nx,"nose_y": ny,
                "tail_x":        tx,"tail_y": ty,
                "dir_x":         float(du[0]), "dir_y": float(du[1]),
                "zone":          zone,
                "prior_zone":    prior,
                "facing":        facing,
                "attack_flag":   False,
                "aggressor_zone":aggressor_zone
            })

            if live:
                vis = frm.copy()
                xl,yl,wl,hl = left_roi
                xr,yr,wr,hr = right_roi
                cv2.rectangle(vis,(xl,yl),(xl+wl,yl+hl),(0,255,255),2)
                cv2.rectangle(vis,(xr,yr),(xr+wr,yr+hr),(0,255,255),2)
                hF,wF = frm.shape[:2]
                cv2.line(vis,(x1,0),(x1,hF),(0,255,0),2)
                cv2.line(vis,(x2,0),(x2,hF),(0,255,0),2)
                cv2.circle(vis,(cx,cy),5,(0,255,0),-1)
                cv2.arrowedLine(vis,(cx,cy),(nx,ny),(0,0,255),2,tipLength=0.3)
                txt = f"{zone}|{idx+1}/{total}|{'F' if facing else 'A'}"
                cv2.putText(vis,txt,(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)
                cv2.imshow("Live Tracking", vis)
                if cv2.waitKey(1)&0xFF in (27,ord('q')): break

        cap.release()
        if live:
            cv2.destroyAllWindows()

        df = pd.DataFrame(recs)
        # kinematics
        df["dx"]      = df["x"].diff().fillna(0)
        df["dy"]      = df["y"].diff().fillna(0)
        df["speed"]   = np.clip(np.hypot(df["dx"],df["dy"])*FPS, 0, MAX_SPEED)
        df["acceleration"] = df["speed"].diff().fillna(0)*FPS
        df["cumdist"] = np.hypot(df["dx"],df["dy"]).cumsum()

        df.to_csv(os.path.join(outd,"per_frame_data.csv"), index=False)
        print(f"[track] wrote {len(df)} rows → {name}/per_frame_data.csv")

# =============================================================================
# 6) MAIN
# =============================================================================
if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",  choices=["setup","track"], required=True)
    p.add_argument("--live",  action="store_true",
                   help="during track: show live overlay")
    p.add_argument("--videos", default=VIDEO_FOLDER,
                   help="folder of .avi files to process")
    p.add_argument("--out", default=RESULTS_DIR,
                   help="folder to write per-video results into")
    p.add_argument("--model", default=MODEL_PATH,
                   help="path to the trained .pth weights")
    p.add_argument("--fps", type=float, default=None,
                   help=f"acquisition frame rate (default {FPS})")
    args = p.parse_args()

    if args.fps is not None:
        FPS = args.fps
    RESULTS_DIR = args.out
    MODEL_PATH  = args.model

    print(f"[config] FPS    = {FPS}")
    print(f"[config] videos = {args.videos}")
    print(f"[config] out    = {RESULTS_DIR}")
    print(f"[config] model  = {MODEL_PATH}")

    if not os.path.isdir(args.videos):
        sys.exit(f"ERROR: video folder not found → {args.videos}")

    vids = sorted(glob.glob(os.path.join(args.videos,"*.avi")))
    if not vids:
        sys.exit("No .avi files in "+args.videos)

    if args.mode=="setup":
        setup_all(vids)
    else:
        track_all(vids, live=args.live)
