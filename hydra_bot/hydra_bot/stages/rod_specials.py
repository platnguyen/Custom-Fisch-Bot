"""Rod-specific minigame mechanics, worked out from gameplay recordings.

Some rods add something on top of the normal "keep the bar on the fish" reel.
Each special hooks into the reel loop in ``stages/fish.py``:

* ``filter_target(frame, target_x, now)`` - clean up the perceived target line
* ``tick(now, is_holding)``               - side actions (extra captures/clicks)
* ``adjust_target(target_x, bar_left, bar_right, now)`` - steer the bar

All x values handed to/returned from the hooks are relative to the fish box,
like the rest of the reel loop.

Pinions Aria
    Music notes fall straight down onto the reel bar (fixed x, ~1.4 s from
    spawn to landing). Catching a note with the player bar raises progress
    speed. While a note is falling the bar is steered under it, but never so
    far that the fish line leaves the bar.

Halibut Harpoon
    Harpoon volleys (black arrows) and red slash effects fly across the bar.
    The arrows match the dark target-line colour and drag the target away;
    the slashes briefly hide the line. Only full-height vertical runs count as
    the target line, and the last good position is held through short gaps.

Stellarwave Melody
    The 12 zodiac signs are shown in order above the bar, with a star under
    each. Signs scroll through the bar in a shuffled order; touching the next
    sign in sequence lights its star. The next sign's glyph is cut from the top
    row, found in the bar by template matching, and the cursor is moved onto it
    (with a click) while the reel keeps running.

Noiseform
    Every so often three hazard zones appear inside the reel bar for ~2.25 s: a
    dark one with a warning triangle, a grey hatched one and a green hatched
    one (each ~92 px wide at 1080p, at random spots). Then they flash away and
    progress jumps by ~13%. In every recorded resolution the player bar fully
    covered a zone (the warning one 3 times out of 4), so shortly before the
    zones resolve the bar is moved over the chosen zone, as close to the fish
    as that allows while keeping off the other zones (once the bar ended on
    two zones and shrank to under half its width). Zones come from the
    Noiseform YOLO model, or template matching (``Detection/noiseform_*.png``)
    with the other track styles.

Duskwire
    No extra mechanic, but its reel defeats colour matching: the track is
    see-through (its grey follows the scenery), the bar is black with a
    faded left side, the fish is a white line, and a white note blinks inside
    the bar. Fixed colours put the bar 25+ px off in 59% of a recording's
    frames, and the white scenery above the track counted as the fish. Here
    the fish is the thin white line through the whole track height and the
    bar is the wide run clearly darker than the track - right in every reel
    frame of the recording.

Record Breaker
    A minute 3 s into each reel (then every ~8.5 s) a vinyl record pops up
    over the middle of the screen. A white marker runs round its rim
    clockwise from 12 o'clock (one turn a second, sometimes half that) and a
    pink zone with a yellow centre sits at a random angle. Pressing F
    (the key hint under the record) judges where the marker is: within ~5 deg
    of the yellow centre is CRIT!, within ~19 deg (the pink zone) HIT!, else
    MISS (44 recorded presses, no exceptions). Hits fill the 7-step meter
    above the bar ("LOCKED IN"). The marker freezes where the press was
    judged, so the bot learns its own input lag from it. The record is a
    button too: the reel's mouse holds would click it if the cursor sat on
    it, so the cursor is kept off it. The reel itself (salmon bar on a near
    black track, standard grey fish line, red/black splatter art around it)
    is found by shape.

Pure detection helpers are module-level functions so they can be checked
against recorded frames without a live game.
"""
from __future__ import annotations

import os
import re
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from .. import detection as D
from ..capture import Capture, grab_box_once, screen_size

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def color_mask(frame, hex_color, tolerance):
    bgr = D.hex_to_bgr(hex_color)
    if bgr is None:
        return None
    target = np.array(bgr, dtype=np.int16)
    lower = np.clip(target - tolerance, 0, 255).astype(np.uint8)
    upper = np.clip(target + tolerance, 0, 255).astype(np.uint8)
    return cv2.inRange(frame, lower, upper)


def _runs(flags, max_gap=0):
    """Contiguous True runs as (start, end) inclusive, merging gaps <= max_gap."""
    runs: List[Tuple[int, int]] = []
    start = None
    for i, v in enumerate(list(flags) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if runs and start - runs[-1][1] - 1 <= max_gap:
                runs[-1] = (runs[-1][0], i - 1)
            else:
                runs.append((start, i - 1))
            start = None
    return runs


def filter_line_target(frame, hex_color, tolerance, last_x=None, min_height=0.45,
                       max_jump=None):
    """x of a tall vertical line of ``hex_color`` (closest to last_x).

    Diagonal or short shapes of the same colour (projectiles) and the box's own
    left/right borders are ignored. With ``last_x`` and ``max_jump``, a line
    further than ``max_jump`` away doesn't count (returns None).
    """
    mask = color_mask(frame, hex_color, tolerance)
    if mask is None:
        return None
    h, w = mask.shape[:2]
    counts = (mask > 0).sum(axis=0)
    cols = counts >= max(2, int(h * min_height))
    edge = max(3, w // 100)
    runs = [r for r in _runs(cols, max_gap=2) if r[0] >= edge and r[1] < w - edge]
    if not runs:
        return None
    centers = [(a + b) / 2.0 for a, b in runs]
    if last_x is None:
        # strongest line wins when there's no history
        best = max(range(len(runs)), key=lambda i: counts[runs[i][0]:runs[i][1] + 1].sum())
        return centers[best]
    x = min(centers, key=lambda c: abs(c - last_x))
    if max_jump is not None and abs(x - last_x) > max_jump:
        return None
    return x


def find_falling_notes(frame, hex_color, tolerance, min_area):
    """[(center_x, bottom_y, area)] of note-coloured blobs in ``frame``."""
    mask = color_mask(frame, hex_color, tolerance)
    if mask is None:
        return []
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask)
    notes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            notes.append((x + w / 2.0, y + h, int(area)))
    return notes


def find_zodiac_row(region, k=1.0):
    """Locate the top row of 12 zodiac glyphs in ``region``.

    Returns (band_top, band_bottom, [(x1, x2)] * 12) or None.
    """
    bright = region.max(axis=2) > 200
    row_counts = bright.sum(axis=1)
    for top, bottom in _runs(row_counts >= int(20 * k), max_gap=2):
        height = bottom - top + 1
        if not (15 * k <= height <= 50 * k):
            continue
        cols = bright[top:bottom + 1].any(axis=0)
        segs = _runs(cols, max_gap=int(8 * k))
        segs = [s for s in segs if s[1] - s[0] >= 6 * k]
        if len(segs) != 12:
            continue
        centers = np.array([(a + b) / 2.0 for a, b in segs])
        gaps = np.diff(centers)
        if gaps.min() > 0 and gaps.std() < 0.2 * gaps.mean():
            return top, bottom, segs
    return None


def count_lit_stars(region, band_top, band_bottom, segs, k=1.0):
    """Stars sit ~53px (at 1080p) below the glyph row; lit ones are white."""
    star_y = int((band_top + band_bottom) / 2 + 53 * k)
    r = max(2, int(4 * k))
    if star_y + r >= region.shape[0]:
        return None
    lit = 0
    for a, b in segs:
        cx = (a + b) // 2
        win = region[star_y - r:star_y + r + 1, cx - r:cx + r + 1]
        if win.size and (win.min(axis=2) > 215).mean() > 0.5:
            lit += 1
        else:
            break
    return lit


def zodiac_row_box(box, k=1.0):
    """Screen area (unclipped) the Stellarwave zodiac row sits in, from the fish box."""
    cx = (box["x1"] + box["x2"]) / 2.0
    return {"x1": int(cx - 620 * k), "y1": int(box["y1"] - 240 * k),
            "x2": int(cx + 620 * k), "y2": int(box["y1"] - 40 * k)}


class ZodiacRowWatch:
    """``() -> bool``: is the Stellarwave zodiac row on screen?

    The row shows the moment the reel starts, so it tells the reel is up
    whatever the rod's colours are set to. The new-look reel draws no
    target-line colour that the defaults (#434b5b) match - fix.mp4: 0 px in
    every frame - so waiting on the colour never ended and no sign was clicked.
    Grabs at most every INTERVAL s and answers from the last grab in between.
    """

    INTERVAL = 0.1

    def __init__(self, box):
        sw, sh = screen_size()
        self.k = sh / 1080.0
        r = zodiac_row_box(box, self.k)
        self.region = {"x1": max(0, r["x1"]), "y1": max(0, r["y1"]),
                       "x2": min(sw, r["x2"]), "y2": min(sh, r["y2"])}
        if self.region["x2"] <= self.region["x1"] or self.region["y2"] <= self.region["y1"]:
            raise ValueError("fish box leaves no room for the zodiac row above it")
        self._last = 0.0
        self._seen = False

    def __call__(self) -> bool:
        now = time.time()
        if now - self._last >= self.INTERVAL:
            self._last = now
            try:
                frame = grab_box_once(self.region)
            except Exception:
                frame = None
            self._seen = frame is not None and find_zodiac_row(frame, self.k) is not None
        return self._seen


def _grad(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(mag, (5, 5), 0)


def glyph_candidates(search, template, scales, n=6, spacing=None):
    """Up to ``n`` best (score, scale, (cx, cy)) spots for ``template`` in ``search``.

    Spots are at least ``spacing`` px apart in x (default: template width at the
    smallest scale), best first. Flat patches and already-collected (white)
    glyphs are skipped.
    """
    sg = _grad(search)
    tg = _grad(template)
    white = (search.min(axis=2) > 225).astype(np.float32)
    w = sg.shape[1]
    col_score = np.full(w, -1.0, np.float32)
    col_y = np.zeros(w, np.int32)
    col_scale = np.zeros(w, np.float32)
    for sc in scales:
        t = cv2.resize(tg, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        th, tw = t.shape[:2]
        if th >= sg.shape[0] or tw >= sg.shape[1]:
            continue
        res = cv2.matchTemplate(sg, t, cv2.TM_CCOEFF_NORMED)
        rows = slice(th // 2, th // 2 + res.shape[0])
        cols = slice(tw // 2, tw // 2 + res.shape[1])
        # flat patches (e.g. the empty progress bar) give a bogus 1.0
        mean = cv2.boxFilter(sg, -1, (tw, th), normalize=True)
        sq = cv2.boxFilter(sg * sg, -1, (tw, th), normalize=True)
        res[(sq - mean * mean)[rows, cols] < 0.01 * float(t.var())] = -1.0
        # collected signs turn white; never aim at those
        res[cv2.boxFilter(white, -1, (tw, th), normalize=True)[rows, cols] > 0.08] = -1.0
        best_y = res.argmax(axis=0)
        best = res[best_y, np.arange(res.shape[1])]
        xs = np.arange(res.shape[1]) + tw // 2
        better = best > col_score[xs]
        col_score[xs[better]] = best[better]
        col_y[xs[better]] = best_y[better] + th // 2
        col_scale[xs[better]] = sc
    if spacing is None:
        spacing = max(10, int(template.shape[1] * min(scales)))
    out = []
    left = col_score.copy()
    while len(out) < n:
        x = int(left.argmax())
        if left[x] <= -1.0:
            break
        out.append((float(left[x]), float(col_scale[x]), (x, int(col_y[x]))))
        left[max(0, x - spacing):x + spacing + 1] = -1.0
    return out


def find_duskwire(frame, k=1.0):
    """(fish_x, bar_left, bar_right) in the Duskwire reel, any of them None.

    The track's rows are the longest run of dark rows (the scenery around
    the bar is drawn into the fish box too); the fish is a white line at most
    16 px wide through 80% of them, with track or bar on both sides (the note
    blinking inside the bar is half as tall); the bar is the widest run of
    columns darker than the track, bridging the line and the note.
    """
    g = frame.max(axis=2).astype(np.int16)
    rows = _runs(np.median(g, axis=1) < 130)
    if not rows:
        return None, None, None
    top, bottom = max(rows, key=lambda r: r[1] - r[0])
    if bottom - top + 1 < max(6, int(10 * k)):
        return None, None, None
    track_rows = g[top:bottom + 1]
    cols = np.median(track_rows, axis=0)
    dark = cols < 120
    fish, fish_w = None, 0
    side = int(14 * k)
    for a, b in _runs((track_rows > 190).mean(axis=0) >= 0.8):
        if b - a + 1 > 16 * k or b - a + 1 <= fish_w:
            continue
        if dark[max(0, a - side):a].any() and dark[b + 1:b + 1 + side].any():
            fish, fish_w = (a + b) / 2.0, b - a + 1
    track = float(np.median(cols))
    bars = [r for r in _runs(cols < track - max(8.0, 0.18 * track), max_gap=int(18 * k))
            if r[1] - r[0] + 1 >= 30 * k]
    if not bars:
        return fish, None, None
    a, b = max(bars, key=lambda r: r[1] - r[0])
    return fish, float(a), float(b)


def _thin_line(frac, width, k):
    """Centre of the strongest run of columns (<= 14 px at 1080p) where
    ``frac`` >= 0.6, away from the frame's edges; None if there's none."""
    runs = [r for r in _runs(frac >= 0.6, max_gap=1)
            if r[1] - r[0] + 1 <= 14 * k and r[0] > 3 and r[1] < width - 4]
    if not runs:
        return None
    a, b = max(runs, key=lambda r: frac[r[0]:r[1] + 1].sum())
    return (a + b) / 2.0


def find_record_breaker(frame, k=1.0):
    """(fish_x, bar_left, bar_right) in the Record Breaker reel, any of them None.

    The track is near-black (#171717), the bar salmon red (~#d65054) and the
    fish the usual grey-blue line (~#444b5a); the art around the bar is
    saturated red, black, blue and yellow splatter, which a loose colour
    match picks up. The track's rows are the longest run of rows mostly
    track or bar; the bar is the widest run of salmon columns there (bridging
    the fish line and the stripes drawn on it); the fish is the thin grey
    column through those rows - or, while it's faded (~3% of reel frames),
    the thin greyish one. Found both in every reel frame of three recordings.
    """
    f = frame.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    hi, lo = f.max(axis=2), f.min(axis=2)
    track = (hi < 42) & (hi - lo < 14)
    # salmon, not the splatter's saturated red (G ~38) or its dark outlines
    bar = (r >= 150) & (g >= 55) & (g <= 125) & (np.abs(g - b) <= 24) & (r - g >= 90)
    rows = _runs((track | bar).mean(axis=1) >= 0.5)
    if not rows:
        return None, None, None
    top, bottom = max(rows, key=lambda q: q[1] - q[0])
    if bottom - top + 1 < max(6, int(12 * k)):
        return None, None, None
    band = slice(top, bottom + 1)
    w = f.shape[1]
    fish = (r >= 45) & (r <= 110) & (np.abs(r - g) <= 25) & (b - r >= 3) & (b - r <= 45)
    fish_x = _thin_line(fish[band].mean(axis=0), w, k)
    if fish_x is None:
        grey = (np.abs(r - g) <= 35) & (hi >= 55) & (hi <= 170)
        fish_x = _thin_line(grey[band].mean(axis=0), w, k)
    cols = bar[band].mean(axis=0) >= 0.4
    bars = [q for q in _runs(cols, max_gap=int(14 * k)) if q[1] - q[0] + 1 >= 40 * k]
    if not bars:
        return fish_x, None, None
    a, c = max(bars, key=lambda q: q[1] - q[0])
    return fish_x, float(a), float(c)


# Record Breaker's record, at 1080p: its centre sits RECORD_UP px above the
# fish box's centre (the reel's middle), horizontally centred on it
RECORD_UP = 519
RECORD_R = 131  # disk radius
RECORD_KEEP_OUT = 185  # half-size of the square the cursor stays out of (button + glow)


def record_keep_out(box, k=1.0):
    """Screen square (x1, y1, x2, y2) around Record Breaker's record."""
    cx = (box["x1"] + box["x2"]) / 2.0
    cy = (box["y1"] + box["y2"]) / 2.0 - RECORD_UP * k
    h = RECORD_KEEP_OUT * k
    return cx - h, cy - h, cx + h, cy + h


def off_record(x, y, box, k=1.0, screen_w=None):
    """(x, y) moved sideways out of the record's square if it's inside, else as is."""
    x1, y1, x2, y2 = record_keep_out(box, k)
    if not (x1 <= x <= x2 and y1 <= y <= y2):
        return int(x), int(y)
    gap = 40 * k
    left, right = x1 - gap, x2 + gap
    nx = right if (x >= (x1 + x2) / 2.0 or left < 0) else left
    if screen_w is not None and nx >= screen_w:
        nx = left
    return int(nx), int(y)


def _circ_mean(deg):
    rad = np.radians(deg)
    return float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


def _wrap(deg):
    """Angle difference into [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


class RecordDial:
    """Reads Record Breaker's record from a screen grab around it.

    ``read(img)`` -> None while no record is up, else a dict with the disk's
    ``cx, cy, r`` (image px), ``full`` (big enough to read: it pops in with
    an overshoot to ~1.1x and shrinks away after a press - angles hold at any
    scale, as the rings are measured from the disk's own radius), ``marker``
    (angle of the white marker, degrees clockwise from 12 o'clock, or None)
    and ``zone`` (angle of the zone's yellow centre, or its pink middle; None
    if not seen).
    """

    def __init__(self, k=1.0):
        self.k = k
        self._radii = []  # recent disk radii; their median is the full size
        self._grid = {}

    @property
    def r_full(self):
        if len(self._radii) < 20:
            return RECORD_R * self.k
        return float(np.median(self._radii))

    def _polar(self, h, w, cx, cy):
        key = (h, w, round(cx * 2), round(cy * 2))
        g = self._grid.get(key)
        if g is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            g = (np.hypot(dx, dy), np.degrees(np.arctan2(dx, -dy)) % 360.0)
            if len(self._grid) > 8:
                self._grid.clear()
            self._grid[key] = g
        return g

    def find_disk(self, img):
        """(cx, cy, r) of the record's black disk in ``img``, or None."""
        dark = (img.max(axis=2) < 45).astype(np.uint8)[::2, ::2]
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(dark, connectivity=8)
        best = None
        lo, hi = 0.55 * RECORD_R * self.k, 1.35 * RECORD_R * self.k
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            r = (w + h) / 2.0  # diameter in half-res px = radius in full-res px
            if not (lo <= r <= hi) or abs(w - h) > 0.12 * max(w, h):
                continue
            if area < 0.5 * w * h:  # a ring or scenery, not a filled disk
                continue
            if best is None or r > best[2]:
                best = ((x + w / 2.0) * 2.0, (y + h / 2.0) * 2.0, r)
        return best

    def read(self, img):
        disk = self.find_disk(img)
        if disk is None:
            return None
        cx, cy, r = disk
        self._radii.append(r)
        del self._radii[:-300]
        h, w = img.shape[:2]
        x0, x1 = max(0, int(cx - r - 2)), min(w, int(cx + r + 3))
        y0, y1 = max(0, int(cy - r - 2)), min(h, int(cy + r + 3))
        roi = img[y0:y1, x0:x1].astype(np.int16)
        R, A = self._polar(y1 - y0, x1 - x0, cx - x0, cy - y0)
        out = {"cx": cx, "cy": cy, "r": r, "full": r >= 0.75 * self.r_full,
               "marker": None, "zone": None}
        b, g, red = roi[..., 0], roi[..., 1], roi[..., 2]
        white = (roi.min(axis=2) > 200) & (R > 0.72 * r) & (R < 0.99 * r)
        if white.sum() >= 60 * self.k * self.k:
            out["marker"] = _circ_mean(A[white])
        ring = (R > 0.84 * r) & (R < 0.99 * r)
        yellow = ring & (red > 200) & (g > 170) & (b < 130)
        pink = ring & (red > 200) & (g < 120) & (b > 90)
        if yellow.sum() >= 15 * self.k * self.k:
            out["zone"] = _circ_mean(A[yellow])
        elif pink.sum() >= 60 * self.k * self.k:
            out["zone"] = _circ_mean(A[pink])
        return out


class RecordTimer:
    """When to press for Record Breaker's record (no screen or input here).

    ``feed(t, reading)`` takes each ``RecordDial`` reading (None = no record)
    with the time it was grabbed and returns the time to press the key at,
    once that's under ``horizon`` s away (else None). The marker turns at a
    steady rate, so its angle is fitted as a line in time over the grabs
    where it moved (repeated frames are skipped: their grab times only say
    when the bot looked, not when the game drew them), and the press goes in
    ``lead`` s before the line reaches the zone's centre - the next such
    crossing (one at most 8 ms overdue still counts: that's ~3 deg, better
    than a whole turn later). The marker freezes where the
    press was judged, and ``finish()`` turns that angle into the timing
    error; with ``learn`` on, ``lead`` moves by half of it each time.
    """

    HIT_DEG = 19.0  # recorded: <= 18.6 deg from the centre was a HIT, >= 20.8 a MISS
    CRIT_DEG = 5.0  # <= 4.9 was a CRIT, >= 5.4 a plain HIT
    GONE_AFTER = 0.25  # s without the record before the next one counts as new
    JUDGED_WITHIN = 0.3  # the record shrinks away this soon after a press that landed
    RETRY_AFTER = 0.45  # s after a press with the marker still turning: press again
    MAX_PRESSES = 2

    def __init__(self, lead=0.03, learn=True, horizon=0.05):
        self.lead = float(lead)
        self.learn = bool(learn)
        self.horizon = float(horizon)
        self.results = []  # (kind, error deg)
        self.events = []  # ("up",) / ("retry",) / ("result", kind, err deg, err s), drained by the caller
        self.last_seen = None
        self._reset()

    def _reset(self):
        self.samples = []  # (t, unwrapped marker angle), only grabs where it moved
        self.zones = []
        self.zone = None
        self.fit = None  # (deg/s, deg at t = 0)
        self.presses = []
        self.eval_angle = None  # last full-size marker angle after the press
        self.full_seen = None  # last time the record was seen at full size
        self.retried = False
        self._last_m = None

    @property
    def active(self):
        return bool(self.samples or self.presses)

    def new_event(self, t):
        return self.last_seen is None or t - self.last_seen > self.GONE_AFTER

    def _fit(self, now):
        pts = [p for p in self.samples if now - p[0] <= 0.4]
        if len(pts) < 4 or pts[-1][0] - pts[0][0] < 0.05:
            return None
        t0 = pts[-1][0]
        t = np.array([p[0] for p in pts]) - t0
        y = np.array([p[1] for p in pts])
        om, c = np.polyfit(t, y, 1)
        if not (90.0 <= abs(om) <= 1000.0):
            return None
        if np.sqrt(np.mean((y - (om * t + c)) ** 2)) > 6.0:
            return None
        return float(om), float(c - om * t0)

    def finish(self):
        """The record went away: judge the press by the angle the marker
        froze at. Returns (kind, error deg, error s) or None."""
        if not self.active:
            self._reset()
            return None
        res = None
        landed = (self.presses and self.full_seen is not None
                  and self.full_seen - self.presses[-1] <= self.JUDGED_WITHIN)
        if landed and self.eval_angle is not None and self.zone is not None and self.fit:
            err = _wrap(self.eval_angle - self.zone)
            err_s = err / self.fit[0]  # > 0: pressed late
            if abs(err) <= 45.0:
                kind = ("CRIT" if abs(err) <= self.CRIT_DEG else
                        "HIT" if abs(err) <= self.HIT_DEG else "MISS")
                res = (kind, err, err_s)
                self.results.append((kind, err))
                if self.learn:
                    self.lead = min(0.25, max(0.0, self.lead + 0.5 * err_s))
        if res is not None:
            self.events.append(("result",) + res)
        self._reset()
        return res

    def feed(self, t, reading):
        """Returns the key-press time once it's due within ``horizon`` s, else None."""
        if reading is None or not reading.get("full"):
            if self.last_seen is not None and t - self.last_seen > self.GONE_AFTER:
                self.finish()
                self.last_seen = None
            return None
        if self.new_event(t):
            self.finish()
            self.events.append(("up",))
        self.last_seen = self.full_seen = t
        z, m = reading.get("zone"), reading.get("marker")
        if z is not None and (m is None or abs(_wrap(m - z)) > 30.0 or self.zone is None):
            # (the marker passing over the zone hides part of it)
            self.zones.append(z)
            del self.zones[:-15]
            base = self.zones[0]
            self.zone = (base + float(np.median([_wrap(a - base) for a in self.zones]))) % 360.0
        if m is None:
            return None
        moved = self._last_m is not None and abs(_wrap(m - self._last_m)) > 0.5
        if self.presses:
            if t > self.presses[-1] + 0.005:
                self.eval_angle = m
            if not (moved and t - self.presses[-1] > self.RETRY_AFTER
                    and len(self.presses) < self.MAX_PRESSES):
                if moved:
                    self.samples.append((t, self.samples[-1][1] + _wrap(m - self._last_m)))
                    del self.samples[:-60]
                self._last_m = m
                return None
            if not self.retried:  # still turning long after the press: the key didn't land
                self.retried = True
                self.events.append(("retry",))
        if self._last_m is None:
            self.samples.append((t, m))
        elif moved:
            self.samples.append((t, self.samples[-1][1] + _wrap(m - self._last_m)))
            del self.samples[:-60]
        self._last_m = m
        if self.zone is None:
            return None
        fit = self._fit(t)
        if fit is None:
            return None
        self.fit = om, c = fit
        # next time the line reaches the zone centre, far enough ahead to make
        ahead = _wrap(self.zone - (om * t + c))
        if om > 0 and ahead < 0:
            ahead += 360.0
        elif om < 0 and ahead > 0:
            ahead -= 360.0
        cross = t + ahead / om
        while cross - self.lead < t - 0.008:
            cross += 360.0 / abs(om)
        at = cross - self.lead
        return at if at - t <= self.horizon else None

    def pressed(self, t):
        self.presses.append(t)
        self.eval_angle = None


class RecordWatcher:
    """Plays Record Breaker's record on its own thread while the reel runs:
    grabs the area around the record as fast as it can (~2-5 ms a grab),
    times the key press with ``RecordTimer`` and keeps the cursor off the
    record whenever one shows up."""

    def __init__(self, bot, region, box, k, key="f", lead=0.03, learn=True):
        self.bot, self.region, self.box, self.k = bot, region, box, k
        self.key = key
        self.dial = RecordDial(k)
        self.timer = RecordTimer(lead, learn)
        self.screen_w = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="record-breaker")
        self._thread.start()

    def _cursor_off(self):
        """The reel holds the mouse; with the cursor on the record that's a click on it."""
        inp = self.bot.input
        try:
            x, y = inp.get_cursor()
        except Exception:
            return
        nx, ny = off_record(x, y, self.box, self.k, self.screen_w)
        if (nx, ny) != (x, y):
            inp.set_cursor(nx, ny)
            print(f"[Record Breaker] cursor moved off the record ({x}, {y}) -> ({nx}, {ny})")

    def _press(self, at):
        while True:
            left = at - time.time()
            if left <= 0:
                break
            time.sleep(left if left > 0.003 else 0)  # spin the last few ms
        t = time.time()
        self.timer.pressed(t)
        self.bot.input.send_key_press(self.key)
        return t

    def _run(self):
        try:
            import mss
            from ..capture import region_to_monitor
            sct = mss.mss()
            mon = region_to_monitor(self.region)
            self.screen_w = screen_size()[0]
        except Exception as e:
            print(f"[Record Breaker] record watcher unavailable ({e})")
            return
        print(f"[Record Breaker] watching for the record at {self.region}, "
              f"key '{self.key}', lead {self.timer.lead * 1000:.0f} ms")
        timer = self.timer
        try:
            while not self._stop.is_set() and self.bot.running():
                try:
                    img = np.asarray(sct.grab(mon))[:, :, :3]
                except Exception:
                    time.sleep(0.01)
                    continue
                t = time.time()
                at = timer.feed(t, self.dial.read(img))
                while timer.events:
                    ev = timer.events.pop(0)
                    if ev[0] == "up":
                        print("[Record Breaker] record up")
                        self._cursor_off()
                    elif ev[0] == "retry":
                        print(f"[Record Breaker] marker still turning {timer.RETRY_AFTER}s after "
                              f"pressing '{self.key}' - pressing again (is that the right key?)")
                    else:
                        self._report(ev[1:])
                if at is not None:
                    pressed = self._press(at)
                    om = timer.fit[0] if timer.fit else 0.0
                    print(f"[Record Breaker] pressed '{self.key}' (zone {timer.zone:.0f} deg, "
                          f"{om:.0f} deg/s, lead {timer.lead * 1000:.0f} ms, "
                          f"{(pressed - at) * 1000:+.1f} ms late)")
                elif timer.last_seen is None:
                    # no record: ~60 looks a second are plenty (the first press
                    # comes >= 0.28 s after it pops up) and leave the CPU to Roblox
                    time.sleep(0.015)
                else:
                    time.sleep(0.001)
        finally:
            sct.close()

    def _report(self, res):
        kind, err, err_s = res
        print(f"[Record Breaker] {kind} - marker stopped {err:+.1f} deg from the centre "
              f"({err_s * 1000:+.0f} ms {'late' if err_s > 0 else 'early'}); "
              f"lead now {self.timer.lead * 1000:.0f} ms")
        try:
            self.bot._record_lead = self.timer.lead  # next fish starts from it
        except Exception:
            pass

    def close(self):
        self._stop.set()


class ZodiacYolo:
    """YOLO model for the zodiac signs in the Stellarwave reel bar.

    Trained on the bar strip (1240x124 at 1080p: fish-box centre +-620 px wide,
    fish box y1-45 .. y2+45 tall); classes are ZODIAC in order.
    """

    MODEL = "Stellarwave Signs.pt"
    _shared = None
    _lock = threading.Lock()

    @classmethod
    def shared(cls) -> "ZodiacYolo":
        """One model per session (loading + the first inference cost ~0.5 s+)."""
        with cls._lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    def __init__(self):
        import warnings
        from ultralytics import YOLO  # raises if not installed
        from ..perception import _resource_dir

        path = os.path.join(_resource_dir("YOLO rods"), self.MODEL)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = YOLO(path, verbose=False)
            self.model.predict(np.zeros((128, 1280, 3), np.uint8), verbose=False)  # set-up
        from ..perception import limit_torch_threads
        limit_torch_threads()

    def detect(self, band, confidence, k=1.0):
        """[(class index, confidence, cx, cy)] in ``band`` pixel coordinates."""
        img = band
        if abs(k - 1.0) > 0.02:  # the model was trained on 1080p strips
            img = cv2.resize(band, None, fx=1.0 / k, fy=1.0 / k, interpolation=cv2.INTER_AREA)
        res = self.model.predict(img, conf=confidence, imgsz=640, verbose=False)
        out = []
        if res:
            for box in res[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                out.append((int(box.cls[0]), float(box.conf[0]),
                            float(x1 + x2) / 2 * k, float(y1 + y2) / 2 * k))
        return out


# ---------------------------------------------------------------------------
# Specials
# ---------------------------------------------------------------------------
class RodSpecial:
    name = ""
    enable_key = ""

    def __init__(self, bot, box):
        self.bot = bot
        self.cfg = bot.cfg
        self.box = box
        try:
            self.screen_w, self.screen_h = screen_size()
        except Exception:
            self.screen_w, self.screen_h = 1920, getattr(bot, "screen_height", 1080)
        self.k = self.screen_h / 1080.0  # Roblox UI scales with screen height
        self._caps: list = []

    def _capture(self, region):
        cap = Capture(region, use_mss=True)
        self._caps.append(cap)
        return cap

    def _clip(self, x1, y1, x2, y2):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(self.screen_w, int(x2)), min(self.screen_h, int(y2))
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    def perceive(self, frame):
        """(target_x, bar_left, bar_right) in place of the track style's own
        colour/line detection, or None to keep it."""
        return None

    def filter_target(self, frame, target_x, now):
        return target_x

    def tick(self, now, is_holding):
        pass

    def adjust_target(self, target_x, bar_left, bar_right, now):
        return target_x

    def see(self, frame, now, yolo=None):
        """Every reel frame (all track styles); ``yolo`` is the detector if any."""

    def close(self):
        for cap in self._caps:
            cap.close()


class PinionsAria(RodSpecial):
    name = "Pinions Aria"
    enable_key = "pinions_note_chase_enabled"
    SCAN_INTERVAL = 0.03
    NOTE_MEMORY = 0.25  # keep chasing this long after the note was last seen

    def __init__(self, bot, box):
        super().__init__(bot, box)
        s = self.cfg
        self.color = s.get("pinions_note_color_1", "#b2cfff")
        self.tol = int(s.get("pinions_note_tolerance", 10))
        self.max_dist = float(s.get("pinions_note_threshold", 800)) * self.k
        self.min_area = int(s.get("pinions_note_min_area", 60)) * self.k * self.k
        # everything above the bar, where notes fall
        self.region = self._clip(box["x1"] - 40 * self.k, box["y1"] - 830 * self.k,
                                 box["x2"] + 40 * self.k, box["y1"] - 6 * self.k)
        self.cap = self._capture(self.region)
        self.fish_x = None
        self.note_x = None
        self.note_seen = 0.0
        self._last_scan = 0.0

    def tick(self, now, is_holding):
        if now - self._last_scan < self.SCAN_INTERVAL:
            return
        self._last_scan = now
        try:
            frame = self.cap.grab()
        except Exception:
            return
        if frame is None:
            return
        notes = find_falling_notes(frame, self.color, self.tol, self.min_area)
        offset = self.region["x1"] - self.box["x1"]
        best = None
        for cx, bottom, _area in notes:
            x = cx + offset
            if self.fish_x is not None and abs(x - self.fish_x) > self.max_dist:
                continue
            if best is None or bottom > best[1]:  # the one closest to landing
                best = (x, bottom)
        if best is not None:
            if self.note_x is None:
                print(f"[Pinions] note falling at x={best[0]:.0f}")
            self.note_x = best[0]
            self.note_seen = now

    def filter_target(self, frame, target_x, now):
        if target_x is not None:
            self.fish_x = target_x
        return target_x

    def adjust_target(self, target_x, bar_left, bar_right, now):
        if self.note_x is None:
            return target_x
        if now - self.note_seen > self.NOTE_MEMORY:
            self.note_x = None  # landed (or missed)
            return target_x
        if bar_left is None or bar_right is None:
            return target_x
        half = abs(bar_right - bar_left) / 2.0
        reach = max(0.0, half - max(6.0, 0.2 * half))  # keep the fish inside the bar
        return min(max(self.note_x, target_x - reach), target_x + reach)


class HalibutHarpoon(RodSpecial):
    name = "Halibut Harpoon"
    enable_key = "halibut_harpoon_filter_enabled"

    def __init__(self, bot, box):
        super().__init__(bot, box)
        s = self.cfg
        self.color = s.rod_color("fish_target_line_color")
        self.tol = s.rod_tolerance("fish_target_line_tolerance")
        self.min_height = float(s.get("halibut_line_min_height", 0.45))
        self.hold = float(s.get("halibut_target_hold", 0.35))
        self.max_jump = float(s.get("halibut_max_jump", 60)) * self.k
        self.last_x = None
        self.last_seen = 0.0
        self.line_hidden = False

    def filter_target(self, frame, target_x, now):
        recent = self.last_x is not None and now - self.last_seen <= self.hold
        # while the line is recent, ignore far-away candidates; after that, re-acquire
        x = filter_line_target(frame, self.color, self.tol,
                               self.last_x if recent else None, self.min_height,
                               self.max_jump if recent else None)
        if x is not None:
            self.last_x = x
            self.last_seen = now
            self.line_hidden = False
            return x
        if recent:
            self.line_hidden = True
            return self.last_x  # line hidden by a slash / harpoon flash
        return None


ZODIAC = ("Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio",
          "Sagittarius", "Capricorn", "Aquarius", "Pisces")


class StellarwaveMelody(RodSpecial):
    name = "Stellarwave Melody"
    enable_key = "stellarwave_zodiac_enabled"
    SCAN_INTERVAL = 0.12
    RETRY_AFTER = 0.8  # re-aim if the star didn't light
    SIGNS_ONLY_RETRY = 0.5  # signs-only mode keeps re-aiming until it lights
    ROW_GONE_AFTER = 2.0  # signs-only: minigame counts as over once the row is gone this long
    TOUCH_TIME = 0.08
    HOVER_TIME = 0.04  # signs-only: wait after moving onto a sign before pressing
    PRESS_TIME = 0.05  # signs-only: how long the button is held down
    MISS_MEMORY = 3.0  # signs-only: skip a spot that didn't light the star for this long
    MISS_RADIUS = 30  # px (1080p) around a missed spot that's skipped
    SIGNS_ONLY_MIN_SCORE = 0.35  # misses get retried elsewhere, so accept weaker matches  # stay on the sign this long so the game registers it
    # YOLO: signs sit still while they're up, but the fish icon passing over one
    # drops its score (fix.mp4: Leo 0.29-0.6 under it, 0.85+ otherwise). A weaker
    # hit counts where the same sign scored >= the confidence setting before.
    YOLO_FLOOR = 0.2
    SIGHT_MEMORY = 1.5  # s a confident sighting vouches for weaker hits at that spot
    SIGHT_RADIUS = 20  # px (1080p)

    def __init__(self, bot, box):
        super().__init__(bot, box)
        s = self.cfg
        k = self.k
        cx = (box["x1"] + box["x2"]) / 2.0
        self.region = self._clip(cx - 620 * k, box["y1"] - 240 * k,
                                 cx + 620 * k, box["y2"] + 60 * k)
        self.cap = self._capture(self.region)
        self.click = bool(s.get("stellarwave_click_signs", True))
        self.threshold = float(s.get("stellarwave_match_threshold", 0.55))
        # clicks allowed per sign (1 = click once, never retry the same sign)
        self.max_clicks = max(1, int(s.get("stellarwave_max_clicks", 1)))
        # skip the bar steering in the reel loop and only click signs
        self.signs_only = bool(s.get("stellarwave_signs_only", True))
        self._clicks = {}  # sign index -> clicks sent
        self._scales = list(np.arange(1.3, 2.31, 0.05))
        self._scale = None
        self._last_scan = 0.0
        self._aimed = None  # (sign index, time)
        self._aim_pos = None  # screen (x, y) of the last aim
        self._misses = []  # [(sign index, x, y, time)] spots that didn't light the star
        self.yolo = None
        self.yolo_conf = float(s.get("stellarwave_yolo_confidence", 0.35))
        self._sightings = []  # [(sign index, x, y, time)] in search-band pixels
        if s.get("stellarwave_use_yolo", True):
            try:
                self.yolo = ZodiacYolo.shared()
                print("[Stellarwave] using YOLO sign detector")
            except Exception as e:
                print(f"[Stellarwave] YOLO sign detector unavailable ({e}); "
                      "using template matching")
        self._parked = False
        self._last_lit = None
        self._last_why = 0.0
        self.row_seen = time.time()  # last time the zodiac row was on screen
        print(f"[Stellarwave] signs_only={self.signs_only} click={self.click} "
              f"threshold={self.threshold} region={self.region} k={self.k:.2f}")
        self.park = bot.park_point()

    def close(self):
        # the cursor may still be resting on a sign near the bottom of the
        # screen; the next cast clicks wherever it is, which can hit the hotbar
        try:
            self.bot.input.set_cursor(*self.park)
        except Exception:
            pass
        super().close()

    def minigame_visible(self, now):
        """True while the zodiac row was seen recently (the minigame is still up)."""
        return now - self.row_seen < self.ROW_GONE_AFTER

    def _why(self, now, msg):
        """Say why no click happened, at most once a second."""
        if now - self._last_why >= 1.0:
            self._last_why = now
            print(f"[Stellarwave] {msg}")

    def _steady(self, dets, now):
        """YOLO hits worth acting on: confident ones, and weaker ones at a spot
        where the same sign was seen recently (they keep it vouched for)."""
        self._sightings = [s for s in self._sightings if now - s[3] < self.SIGHT_MEMORY]
        r = self.SIGHT_RADIUS * self.k
        out, seen = [], []
        for cls, c, cx, cy in dets:
            if c < self.yolo_conf:
                if not any(s[0] == cls and abs(s[1] - cx) < r and abs(s[2] - cy) < r
                           for s in self._sightings):
                    continue
                c = self.yolo_conf
            out.append((cls, c, cx, cy))
            seen.append((cls, cx, cy, now))
        self._sightings += seen
        return out

    def tick(self, now, is_holding):
        if now - self._last_scan < self.SCAN_INTERVAL:
            return
        self._last_scan = now
        try:
            region = self.cap.grab()
        except Exception as e:
            self._why(now, f"capture failed: {e}")
            return
        if region is None:
            self._why(now, "capture returned nothing")
            return
        k = self.k
        row = find_zodiac_row(region[: int(200 * k)], k)
        if row is None:
            self._why(now, "zodiac row not found")
            return
        top, bottom, segs = row
        self.row_seen = now
        lit = count_lit_stars(region, top, bottom, segs, k)
        if lit is None or lit >= 12:
            self._why(now, f"lit stars = {lit}")
            return
        if lit != self._last_lit:
            if self._last_lit is not None:
                print(f"[Stellarwave] {ZODIAC[lit - 1]} collected ({lit}/12)")
            self._last_lit = lit
        if not self.signs_only and self._clicks.get(lit, 0) >= self.max_clicks:
            return  # already clicked this sign as many times as allowed
        if self._aimed and self._aimed[0] == lit:
            retry = self.SIGNS_ONLY_RETRY if self.signs_only else self.RETRY_AFTER
            if now - self._aimed[1] < retry:
                return
            if not self._parked:
                if self.signs_only and self._aim_pos is not None:
                    # wrong spot: try the next-best candidate for this sign
                    self._misses.append((lit, *self._aim_pos, now))
                    print(f"[Stellarwave] {ZODIAC[lit]} didn't light at {self._aim_pos}, "
                          "trying another spot")
                # our own cursor may be covering the sign; move it off and look again
                self.bot.input.set_cursor(*self.park)
                self._parked = True
                return

        a, b = segs[lit]
        pad = max(2, int(4 * k))
        template = region[max(0, top - 2):bottom + 3, max(0, a - pad):b + pad + 1]
        # only the reel bar's height: the progress bar below it confuses matching
        y0 = max(0, int(self.box["y1"] - self.region["y1"] - 45 * k))
        y1 = int(self.box["y2"] - self.region["y1"] + 45 * k)
        search = region[y0:y1]
        scales = self._scales if self._scale is None else [
            s for s in self._scales if abs(s - self._scale) <= 0.101]
        if self.yolo is not None:
            try:
                dets = self.yolo.detect(search, min(self.yolo_conf, self.YOLO_FLOOR), k)
            except Exception as e:
                self._why(now, f"YOLO failed: {e}")
                return
            dets = self._steady(dets, now)
            found = sorted(((c, None, (int(cx), int(cy))) for cls, c, cx, cy in dets
                            if cls == lit), reverse=True)
        else:
            found = glyph_candidates(search, template, scales)
        if self.signs_only:
            self._misses = [m for m in self._misses if now - m[3] < self.MISS_MEMORY]
            r = self.MISS_RADIUS * k
            ox, oy = self.region["x1"], self.region["y1"] + y0
            found = [c for c in found if not any(
                m[0] == lit and abs(ox + c[2][0] - m[1]) < r and abs(oy + c[2][1] - m[2]) < r
                for m in self._misses)]
            min_score = min(self.threshold, self.SIGNS_ONLY_MIN_SCORE)
        else:
            min_score = self.threshold
        if self.yolo is not None:
            min_score = self.yolo_conf  # already filtered by the model
        score, scale, pos = found[0] if found else (-1.0, None, None)
        if pos is None or score < min_score:
            self._why(now, f"{ZODIAC[lit]} not found (best score {score:.2f})")
            return
        if scale is not None and score >= 0.6:
            self._scale = scale
        x = self.region["x1"] + pos[0]
        y = self.region["y1"] + y0 + pos[1]
        print(f"[Stellarwave] aiming at {ZODIAC[lit]} ({x}, {y}) score {score:.2f}")
        inp = self.bot.input
        inp.set_cursor(int(x), int(y))
        if self.signs_only:
            # Roblox reads input once a frame: let it see the cursor over the sign
            # (hover) for a couple of frames before pressing, and hold the press
            # long enough to span a frame, or the click is missed
            time.sleep(self.HOVER_TIME)
            inp.set_cursor(int(x), int(y))
            time.sleep(self.HOVER_TIME)
            if self.click:
                if is_holding:
                    inp.left_up()
                    time.sleep(self.PRESS_TIME)
                inp.left_down()
                time.sleep(self.PRESS_TIME)
                inp.left_up()
            time.sleep(self.TOUCH_TIME)
        elif self.click:
            # a quick click that leaves the reel's hold state as it was
            if is_holding:
                inp.left_up()
                time.sleep(0.02)
                inp.left_down()
            else:
                inp.left_down()
                time.sleep(0.02)
                inp.left_up()
            # move off the sign straight away so the reel's own holds/taps
            # ("Click & Hold Anywhere") don't keep clicking it
            inp.set_cursor(*self.park)
        self._clicks[lit] = self._clicks.get(lit, 0) + 1
        self._aimed = (lit, now)
        self._aim_pos = (int(x), int(y))
        self._parked = False
        overlay = getattr(self.bot, "overlay", None)
        if overlay is not None:
            overlay["zodiac"] = {"t": time.time(), "x": int(x), "y": int(y),
                                 "sign": ZODIAC[lit], "n": lit}


class ZoneIndicatorWatcher:
    """Reads Noiseform's zone indicator: shortly before the zones appear, the
    symbol to match flashes three times (~0.9, 0.6 and 0.3 s before, ~0.15 s
    each) over the middle of the screen - a dark triangle (warning), a white
    rounded square (grey) or a green circle (green).

    Watches that area on its own thread (~40 Hz, 4x downscaled) against a
    running background - the camera doesn't move while reeling - and labels
    each flash by how the area changed: darker = warning, brighter = grey,
    greener / less red = green. Right on 13 of 13 recorded events.
    """

    INTERVAL = 0.025

    def __init__(self, region):
        self.region = region
        self.flashes = []  # (time, kind)
        self._bg = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="noiseform-indicator")
        self._thread.start()

    def _run(self):
        try:
            import mss
            from ..capture import region_to_monitor
            sct = mss.mss()
            mon = region_to_monitor(self.region)
        except Exception as e:
            print(f"[Noiseform] indicator watcher unavailable ({e}) - zones will default to warning")
            return
        print(f"[Noiseform] watching the zone indicator at {self.region}")
        try:
            while not self._stop.is_set():
                t = time.time()
                try:
                    shot = np.asarray(sct.grab(mon))[:, :, :3]
                    self.feed(t, shot)
                except Exception:
                    pass
                self._stop.wait(max(0.0, self.INTERVAL - (time.time() - t)))
        finally:
            sct.close()

    def feed(self, t, roi):
        """One look at the indicator area (BGR); returns the flash kind, if any."""
        small = cv2.resize(roi, (90, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._bg is None:
            self._bg = small
            return None
        diff = small - self._bg
        if np.abs(diff).mean() <= 12:
            self._bg = 0.85 * self._bg + 0.15 * small  # follow slow scenery changes
            return None
        changed = np.abs(diff).max(axis=2) > 25
        if changed.sum() <= 1500:  # a big shape, not a fish name drifting past
            return None
        d_b, d_g, d_r = diff[changed].mean(axis=0)
        bright = (d_b + d_g + d_r) / 3.0
        if d_g - d_r > 25 and d_g - d_b > 0:
            kind = "green"
        elif bright > 25:
            kind = "grey"
        elif bright < -20:
            kind = "warn"
        else:
            return None
        self.flashes.append((t, kind))
        del self.flashes[:-200]
        return kind

    def kind_before(self, t, window=1.6):
        """The symbol flashed in the ``window`` s before ``t`` (majority), or None."""
        kinds = [k for ft, k in list(self.flashes) if t - window <= ft <= t + 0.15]
        if not kinds:
            return None
        return max(set(kinds), key=kinds.count)

    def close(self):
        self._stop.set()


class Noiseform(RodSpecial):
    name = "Noiseform"
    enable_key = "noiseform_zones_enabled"
    KINDS = ("warn", "grey", "green")
    # the indicator's middle, from the fish box (1080p): centred over the bar,
    # ~317 px above its top edge, ~270 px across while it pulses
    INDICATOR_UP = 317
    INDICATOR_HALF = 180
    GONE_AFTER = 0.3  # zones count as resolved once unseen this long
    MATCH_INTERVAL = 0.04

    def __init__(self, bot, box):
        super().__init__(bot, box)
        s = self.cfg
        choice = s.get("noiseform_zone_target", "Auto")
        # the game wants the flashed symbol matched; a fixed zone (older
        # settings: Warning / Grey / Green) is wrong 2 times in 3, so only
        # "Off" opts out of reading the indicator
        self.auto = choice != "Off"
        # "Auto" covers the zone the indicator showed; the warning zone if it was missed
        self.target_kind = "warn" if self.auto else None
        self.watcher = None
        if self.auto:
            k = self.k
            cx = (box["x1"] + box["x2"]) / 2.0
            cy = box["y1"] - self.INDICATOR_UP * k
            h = self.INDICATOR_HALF * k
            self.watcher = ZoneIndicatorWatcher(self._clip(cx - h, cy - h, cx + h, cy + h))
        self.duration = float(s.get("noiseform_zone_duration", 2.25))
        self.lead = float(s.get("noiseform_zone_lead", 0.8))
        self.threshold = float(s.get("noiseform_match_threshold", 0.8))
        self.templates = self._load_templates()
        self.zones = {}  # kind -> (x1, x2) relative to the fish box
        self.event_start = None
        self._prev_start = None  # start of the zones that just went unseen
        self.last_seen = 0.0
        self.aiming = False
        self._aim_event = None  # the zone event the bar is committed to
        self._last_match = 0.0
        print(f"[Noiseform] cover zone: {'auto (indicator)' if self.auto else self.target_kind or 'off'}, "
              f"lead {self.lead}s")

    def _load_templates(self):
        from ..perception import _resource_dir
        out = {}
        for kind in self.KINDS:
            t = cv2.imread(os.path.join(_resource_dir("Detection"), f"noiseform_{kind}.png"))
            if t is None:
                continue
            if abs(self.k - 1.0) > 0.02:
                t = cv2.resize(t, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)
            out[kind] = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
        return out

    def _match(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = {}
        for kind, t in self.templates.items():
            if t.shape[0] >= g.shape[0]:  # a tight fish box cuts the zones' edges
                cut = (t.shape[0] - g.shape[0]) // 2 + 1
                t = t[cut:t.shape[0] - cut]
            if t.shape[0] < 8 or t.shape[1] >= g.shape[1]:
                continue
            res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score >= self.threshold:
                found[kind] = (float(loc[0]), float(loc[0] + t.shape[1]))
        return found

    def see(self, frame, now, yolo=None):
        if yolo is not None and "warn" in getattr(yolo, "classes", ()):
            found = {}
            for name, _conf, x1, _y1, x2, _y2 in yolo.last:
                if name in self.KINDS and name not in found:
                    found[name] = (x1, x2)
        elif self.templates and frame is not None:
            if now - self._last_match < self.MATCH_INTERVAL:
                return
            self._last_match = now
            found = self._match(frame)
        else:
            return
        if found:
            if self.event_start is None:
                prev = self._prev_start
                if prev is not None and now < prev + self.duration:
                    self.event_start = prev  # same zones, only missed for a moment
                else:
                    self.event_start = now
                    self.zones = {}
                    shown = self.watcher.kind_before(now) if self.watcher else None
                    if self.auto:
                        self.target_kind = shown or "warn"
                    print("[Noiseform] zones up: " + ", ".join(
                        f"{k} {a:.0f}-{b:.0f}" for k, (a, b) in sorted(found.items()))
                        + (f" - indicator: {shown or 'missed (covering warn)'}" if self.auto else ""))
            self.zones.update(found)  # zones don't move; keep ones the bar now hides
            self.last_seen = now
        elif self.event_start is not None and now - self.last_seen > self.GONE_AFTER:
            if now >= self.event_start + self.duration - 0.5:
                print(f"[Noiseform] zones resolved after {self.last_seen - self.event_start:.2f}s")
            self._prev_start = self.event_start
            self.event_start = None
            self.zones = {}

    # Rows (1080p, from the fish box's top / bottom edge) where only the fish
    # pokes out of the track as a dark line. The YOLO model can take a zone's
    # or the bar's edge for the fish when the fish sits next to / on a zone
    # (seen in recordings, 55-78 px off) or miss it; this pixel rule found
    # the fish in ~90% of reel frames of six recordings and was right every
    # time the two disagreed, so it goes first and YOLO is the fallback.
    PAD = 22
    ABOVE = (15, 7)  # rows y1-15 .. y1-7
    BELOW = (5, 11)  # rows y2+5 .. y2+11

    @property
    def pad_y(self):
        """Extra rows the reel loop should capture above and below the fish box."""
        return int(round(self.PAD * self.k))

    def fish_x(self, strip, top, height):
        """x of the fish in ``strip`` (the fish box plus ``top`` rows above it),
        or None when it isn't clear-cut (then YOLO decides)."""
        k = self.k
        a0, a1 = top - int(round(self.ABOVE[0] * k)), top - int(round(self.ABOVE[1] * k))
        b0, b1 = top + height + int(round(self.BELOW[0] * k)), top + height + int(round(self.BELOW[1] * k))
        if a0 < 0 or b1 > strip.shape[0] or a1 <= a0 or b1 <= b0:
            return None
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
        above = g[a0:a1].mean(axis=0)
        below = g[b0:b1].mean(axis=0)
        # darker than the scenery 10-16 px either side, above and below the
        # track - so a dark background (zoomed-in camera, the player's own
        # character behind the bar) doesn't count, only a thin dark line
        xs = np.where(self._line_cols(above, k) & self._line_cols(below, k))[0]
        xs = xs[(xs > 4) & (xs < strip.shape[1] - 4)]
        if len(xs) and xs.max() - xs.min() < 14 * k:  # one line, not dark scenery
            return float(xs.mean())
        return None

    @staticmethod
    def _line_cols(p, k, contrast=25.0):
        n = len(p)
        a, b = max(1, int(round(10 * k))), max(2, int(round(16 * k)))
        pad = np.pad(p, b, mode="edge")
        left = np.min([pad[b - d:b - d + n] for d in range(a, b + 1)], axis=0)
        right = np.min([pad[b + d:b + d + n] for d in range(a, b + 1)], axis=0)
        return (np.minimum(left, right) - p >= contrast) & (p < 100)

    def close(self):
        if self.watcher is not None:
            self.watcher.close()
        super().close()

    def time_left(self, now):
        """Seconds until the zones resolve (None when no zones are up)."""
        if self.event_start is None:
            return None
        return self.event_start + self.duration - now

    AIM_SPEED = 350.0  # px/s (1080p) the bar covers on its way to a zone, start to settle

    def adjust_target(self, target_x, bar_left, bar_right, now):
        self.aiming = False
        left = self.time_left(now)
        if self.target_kind is None or left is None:
            return target_x
        zone = self.zones.get(self.target_kind)
        if zone is None or bar_left is None or bar_right is None:
            return target_x
        half = abs(bar_right - bar_left) / 2.0
        margin = max(4.0 * self.k, 0.06 * half)
        lo, hi = zone[1] - half + margin, zone[0] + half - margin
        # start early enough to get there: a zone 350 px away needs ~0.9 s more
        # than one the bar is already on (a recording missed one by starting
        # 0.8 s before the end regardless)
        if self._aim_event != self.event_start:
            centre = (bar_left + bar_right) / 2.0
            dist = 0.0 if lo <= centre <= hi or lo > hi else min(abs(centre - lo), abs(centre - hi))
            need = min(self.duration - 0.2, self.lead + dist / (self.AIM_SPEED * self.k))
            if left > need:
                return target_x
            self._aim_event = self.event_start  # committed: keep aiming until they resolve
        self.aiming = True
        if lo > hi:  # bar narrower than the zone: centre on it
            return (zone[0] + zone[1]) / 2.0
        # any bar centre in [lo, hi] covers the zone. Keep off the other zones
        # too where the gap allows: in a recording the bar ended on the warning
        # and the green zone together, and came out of it less than half as wide
        safe_lo, safe_hi = lo, hi
        for kind, (za, zb) in self.zones.items():
            if kind == self.target_kind:
                continue
            if zb <= zone[0]:
                safe_lo = max(safe_lo, zb + half + margin)
            elif za >= zone[1]:
                safe_hi = min(safe_hi, za - half - margin)
        if safe_lo <= safe_hi:
            lo, hi = safe_lo, safe_hi
        # stay as near the fish as the middle half of that range allows: the
        # bar overshoots a little, and the range's edge is one step from a miss
        inset = 0.25 * (hi - lo)
        return min(max(target_x, lo + inset), hi - inset)


class Duskwire(RodSpecial):
    name = "Duskwire"
    enable_key = "duskwire_detection_enabled"

    def perceive(self, frame):
        return find_duskwire(frame, self.k)


class RecordBreaker(RodSpecial):
    name = "Record Breaker"
    enable_key = "record_breaker_enabled"

    def __init__(self, bot, box):
        super().__init__(bot, box)
        s = self.cfg
        k = self.k
        self.shape = bool(s.get("record_breaker_shape_detection", True))
        self.watcher = None
        # the cursor first: the reel's holds would click the record under it
        try:
            x, y = bot.input.get_cursor()
            nx, ny = off_record(x, y, box, k, self.screen_w)
            if (nx, ny) != (x, y):
                bot.input.set_cursor(nx, ny)
        except Exception:
            pass
        if s.get("record_breaker_hit_records", True):
            cx = (box["x1"] + box["x2"]) / 2.0
            cy = (box["y1"] + box["y2"]) / 2.0 - RECORD_UP * k
            h = (RECORD_R + 75) * k  # room for the fish box being drawn a little off
            region = self._clip(cx - h, cy - h, cx + h, cy + h)
            learn = bool(s.get("record_breaker_learn_lead", True))
            lead = getattr(bot, "_record_lead", None) if learn else None  # learned on the last fish
            if lead is None:
                lead = float(s.get("record_breaker_lead_ms", 30)) / 1000.0
            key = str(s.get("record_breaker_key", "f") or "f").strip().lower()
            self.watcher = RecordWatcher(bot, region, box, k, key, lead, learn)

    def perceive(self, frame):
        return find_record_breaker(frame, self.k) if self.shape else None

    def close(self):
        if self.watcher is not None:
            self.watcher.close()
        super().close()


SPECIALS = (
    (re.compile(r"pinions?aria"), PinionsAria),
    (re.compile(r"halibut"), HalibutHarpoon),
    (re.compile(r"stellarwave"), StellarwaveMelody),
    (re.compile(r"noiseform"), Noiseform),
    (re.compile(r"duskwire"), Duskwire),
    (re.compile(r"recordbreaker"), RecordBreaker),
)


def special_for_rod(rod: str):
    """The RodSpecial class for a rod name (case/spacing-insensitive), or None."""
    key = re.sub(r"[^a-z]", "", (rod or "").lower())
    for pattern, cls in SPECIALS:
        if pattern.search(key):
            return cls
    return None


def create(bot, box) -> Optional[RodSpecial]:
    cls = special_for_rod(bot.cfg.current_rod())
    if cls is None or not bot.cfg.get(cls.enable_key, True):
        return None
    try:
        special = cls(bot, box)
    except Exception as e:
        print(f" {cls.name} special unavailable: {e}")
        return None
    print(f" Rod special active: {cls.name}")
    return special
