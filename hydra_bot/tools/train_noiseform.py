"""Auto-label Noiseform reel recordings and train the "Noiseform.pt" YOLO model.

    python tools/train_noiseform.py VIDEO [VIDEO ...] [--out DIR] [--epochs N] [--no-train]

Needs ``ultralytics`` + ``opencv-python``. Recordings should be full-screen
(any 16:9 resolution; the Roblox UI scales with screen height) and show the
reel minigame of the Noiseform rod.

How the labels are made (no hand labelling):

* the reel track sits bottom-centre at a fixed spot (1080p: x 568..1351,
  outline rows 866 and 902)
* ``icon`` - the fish: a thick dark line that pokes out above and below the
  track (the only dark thing there)
* ``bar``  - the player bar: two thin dark outline lines a fixed width apart.
  The widths are learned per video from the common pair spacings - the bar
  can shrink mid-fish (seen after a zone event), so each frame takes the
  width that fits it best, and the rare short-bar frames are oversampled
* ``warn`` / ``grey`` / ``green`` - the three hazard zones of the Noiseform
  special, template-matched with ``Detection/noiseform_*.png`` (frames with the
  fish right next to a zone edge are oversampled - it's easily taken for one)

Frames where any of those is ambiguous (fading zones, jumps, the end flash)
are skipped rather than labelled wrong. The kept frames are cut into reel
strips with random margins - like a fish box the user might draw - and each
strip is scaled to 640 px wide, the size the bot's 640 px inference sees.
Strips are stacked into 640x640 training images.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLASSES = ["icon", "bar", "warn", "grey", "green"]
ZONES = ("warn", "grey", "green")

# 1080p geometry of the reel track
TRACK_X1, TRACK_X2 = 568, 1351
TRACK_Y1, TRACK_Y2 = 866, 902
STRIP_W = 640
ZONE_ON, ZONE_OFF = 0.85, 0.68  # template scores
BAND_X, BAND_Y = 400, 780  # only this band of each frame is kept (1120x210)


def load_templates(k):
    out = {}
    for z in ZONES:
        t = cv2.imread(os.path.join(ROOT, "Detection", f"noiseform_{z}.png"))
        if t is None:
            sys.exit(f"missing Detection/noiseform_{z}.png")
        if abs(k - 1) > 0.02:
            t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        out[z] = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
    return out


def thin_line_response(col):
    """How much darker each column is than both its neighbours 3-6 px away."""
    pad = np.pad(col, 6, mode="edge")
    left = np.minimum(pad[2:-10], pad[3:-9])
    right = np.minimum(pad[10:-2], pad[9:-3])
    return np.minimum(left, right) - np.minimum(col, np.roll(col, -1))


def analyse(frame, k, templates):
    """Raw per-frame measurements in 1080p screen coordinates."""
    if abs(k - 1) > 0.02:
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0 = TRACK_X1 - 108, TRACK_Y1 - 86  # same crop the tuning was done on
    crop = frame[y0:y0 + 200, x0:x0 + 1000]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    col = g[90:118].mean(0)
    resp = thin_line_response(col)
    edges = min(resp[106:112].max(), resp[887:894].max())
    border = edges > 30

    above, below = g[72:80].mean(0), g[126:132].mean(0)
    fish = np.where((below < 35) & (above < 70))[0]
    fish = fish[(fish > 112) & (fish < 888)]
    fish_x = None
    if len(fish) and fish.max() - fish.min() < 14:
        fish_x = float(fish.mean())

    gz = cv2.cvtColor(crop[84:126, 100:900], cv2.COLOR_BGR2GRAY)
    zones = {}
    for z, t in templates.items():
        r = cv2.matchTemplate(gz, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(r)
        zones[z] = (float(score), loc[0] + 100 + x0, loc[1] + 84 + y0, t.shape[1], t.shape[0])
    band = frame[BAND_Y:BAND_Y + 210, BAND_X:BAND_X + 1120].copy()
    return dict(frame=band, border=border, edges=float(edges), resp=resp, fish=None if fish_x is None else fish_x + x0,
                zones=zones, x0=x0)


def bar_at(resp, width):
    near = np.maximum.reduce([np.roll(resp, -width + d) for d in (-2, -1, 0, 1, 2)])
    score = resp + near
    score[:112] = -1
    score[888 - width + 2:] = -1
    x = int(score.argmax())
    return x, float(score[x])


def label_video(path, step, templates_cache):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    k = h / 1080.0
    templates = templates_cache.setdefault(k, load_templates(1.0))
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            rows.append(analyse(frame, k, templates))
        i += 1
    cap.release()

    # bar widths: the common pair gaps (normally one; a shrunk bar adds another)
    gaps = Counter()
    for r in rows[::3]:
        if not r["border"] or any(r["zones"][z][0] > ZONE_OFF for z in ZONES):
            continue  # the zones' own edges look like a ~90 px bar
        resp = r["resp"]
        xs = [x for x in range(112, 888) if resp[x] > 30 and resp[x] >= resp[x - 1] and resp[x] >= resp[x + 1]]
        for a in xs:
            for b in xs:
                if 80 < b - a < 600:
                    gaps[b - a] += 1
    widths = []
    top = None
    for w, _n in gaps.most_common():
        n = sum(gaps[w + d] for d in range(-3, 4))  # count near-equal gaps together
        top = top or n
        if n < max(8, 0.1 * top):
            break
        if all(abs(w - v) > 20 for v in widths):
            widths.append(w)
    widths = widths or [250]
    for r in rows:
        r["bar"], r["bar_score"], r["width"] = max(
            (bar_at(r["resp"], w) + (w,) for w in widths), key=lambda b: b[1])
    print(f"{os.path.basename(path)}: {len(rows)} frames, bar widths {widths}px")

    # background never matches a zone template above ~0.65, real zones are 0.9+
    on = [any(r["zones"][z][0] >= ZONE_ON for z in ZONES) for r in rows]
    active = [r["fish"] is not None or r["edges"] >= 12 or r["bar_score"] >= 25 or o
              for r, o in zip(rows, on)]
    labelled = []
    for n, r in enumerate(rows):
        zs = r["zones"]
        if any(ZONE_OFF < zs[z][0] < ZONE_ON for z in ZONES):
            continue  # zones fading in/out or flashing
        if len(set(on[max(0, n - 2):n + 3])) > 1:
            continue  # right next to zones appearing/vanishing: may be half-faded
        zones_on = [z for z in ZONES if zs[z][0] >= ZONE_ON]
        if not r["border"]:
            # background only when nothing of the minigame shows (it fades in/out)
            if not any(active[max(0, n - 6):n + 7]):
                labelled.append((r["frame"], [], False))
            continue
        if r["fish"] is None or r["bar_score"] < 50:
            continue
        near = [rows[j] for j in range(max(0, n - 2), min(len(rows), n + 3)) if j != n]
        if not near or abs(r["bar"] - float(np.median([q["bar"] for q in near]))) > 20:
            continue
        if any(q["width"] != r["width"] for q in near):
            continue  # around a width change: may be mid-shrink
        x0 = r["x0"]
        bl = r["bar"] + x0
        width = r["width"]
        boxes = [
            ("icon", r["fish"] - 6, 851, r["fish"] + 6, 916),
            ("bar", bl - 1, 864, bl + width + 2, 905),
        ]
        for z in zones_on:
            _, zx, zy, zw, zh = zs[z]
            boxes.append((z, zx, zy, zx + zw, zy + zh))
        labelled.append((r["frame"], boxes, True))
        if width < 0.7 * max(widths):
            labelled.extend([(r["frame"], boxes, True)] * 3)  # short bars are rare
        elif any(abs(r["fish"] - zs[z][1]) < 24 or abs(r["fish"] - zs[z][1] - zs[z][3]) < 24
                 for z in zones_on):
            # the fish right next to a zone's edge is easily taken for the edge
            labelled.extend([(r["frame"], boxes, True)] * 2)
    return labelled


def strip(frame, boxes, rng):
    """A random fish-box-like crop around the track, scaled to STRIP_W wide."""
    x1 = TRACK_X1 + rng.randint(-40, 15)
    x2 = TRACK_X2 + rng.randint(-15, 40)
    y1 = TRACK_Y1 - rng.choice([rng.randint(-3, 6), rng.randint(6, 70)])
    y2 = TRACK_Y2 + rng.choice([rng.randint(-3, 6), rng.randint(6, 70)])
    img = frame[y1 - BAND_Y:y2 - BAND_Y, x1 - BAND_X:x2 - BAND_X]
    s = STRIP_W / img.shape[1]
    img = cv2.resize(img, (STRIP_W, max(8, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = []
    for name, bx1, by1, bx2, by2 in boxes:
        cx1, cy1 = max(bx1, x1), max(by1, y1)
        cx2, cy2 = min(bx2, x2), min(by2, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if (cx2 - cx1) < 0.5 * (bx2 - bx1):
            continue  # mostly off the side of the crop
        out.append((CLASSES.index(name), (cx1 - x1) * s, (cy1 - y1) * s, (cx2 - x1) * s, (cy2 - y1) * s))
    return img, out


def write_set(samples, out_dir, split, rng, copies):
    img_dir = os.path.join(out_dir, "images", split)
    lbl_dir = os.path.join(out_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    strips = [strip(f, b, rng) for f, b, _ in samples for _ in range(copies)]
    rng.shuffle(strips)
    n = 0
    while strips:
        canvas = np.full((STRIP_W, STRIP_W, 3), 114, np.uint8)
        y, labels = 0, []
        while strips and y + strips[-1][0].shape[0] <= STRIP_W:
            img, boxes = strips.pop()
            canvas[y:y + img.shape[0]] = img
            for c, a, b, cc, d in boxes:
                labels.append(f"{c} {(a + cc) / 2 / STRIP_W:.6f} {(y + (b + d) / 2) / STRIP_W:.6f} "
                              f"{(cc - a) / STRIP_W:.6f} {(d - b) / STRIP_W:.6f}")
            y += img.shape[0] + rng.randint(4, 16)
        cv2.imwrite(os.path.join(img_dir, f"{split}_{n:05d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(lbl_dir, f"{split}_{n:05d}.txt"), "w") as fh:
            fh.write("\n".join(labels))
        n += 1
    return n


def preview(samples, path, rng, count=24):
    colours = [(0, 0, 255), (255, 128, 0), (0, 255, 255), (200, 200, 200), (0, 255, 0)]
    picks = rng.sample(samples, min(count, len(samples)))
    rows = []
    for f, b, _ in picks:
        img, boxes = strip(f, b, rng)
        img = img.copy()
        for c, a, bb, cc, d in boxes:
            cv2.rectangle(img, (int(a), int(bb)), (int(cc), int(d)), colours[c], 1)
            cv2.putText(img, CLASSES[c], (int(a), int(bb) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, colours[c], 1)
        rows.append(img)
        rows.append(np.zeros((4, STRIP_W, 3), np.uint8))
    cv2.imwrite(path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="noiseform_dataset")
    ap.add_argument("--step", type=int, default=3, help="use every Nth video frame")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--weights", default="yolov8n.pt",
                    help="start from these weights (e.g. the current Noiseform.pt to fine-tune)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cache = {}
    train, val = [], []
    for v in args.videos:
        frames = label_video(v, args.step, cache)
        # hold out every 5th 2-second block so val frames aren't neighbours of train frames
        block = max(1, 120 // args.step)
        for n, s in enumerate(frames):
            (val if (n // block) % 5 == 4 else train).append(s)
    for name, s in (("train", train), ("val", val)):
        pos = sum(1 for _, _, p in s if p)
        counts = Counter(CLASSES[CLASSES.index(b[0])] for _, bs, _ in s for b in bs)
        print(f"{name}: {len(s)} frames ({pos} reel, {len(s) - pos} background) {dict(counts)}")

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    n_train = write_set(train, args.out, "train", rng, copies=3)
    n_val = write_set(val, args.out, "val", rng, copies=1)
    preview(train, os.path.join(args.out, "preview.jpg"), rng)
    yaml = os.path.join(os.path.abspath(args.out), "data.yaml")
    with open(yaml, "w") as fh:
        fh.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\n")
        fh.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(f"wrote {n_train} train / {n_val} val images -> {args.out} (check preview.jpg)")
    if args.no_train:
        return

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(data=yaml, epochs=args.epochs, imgsz=STRIP_W, batch=16, mosaic=0.0, scale=0.15,
                translate=0.05, degrees=0.0, fliplr=0.5, hsv_h=0.02, hsv_s=0.5, hsv_v=0.35,
                project=os.path.abspath(args.out), name="run", exist_ok=True, plots=False,
                patience=15, workers=4)
    best = os.path.join(os.path.abspath(args.out), "run", "weights", "best.pt")
    dest = os.path.join(ROOT, "YOLO rods", "Noiseform.pt")
    shutil.copy(best, dest)
    print(f"model -> {dest}")


if __name__ == "__main__":
    main()
