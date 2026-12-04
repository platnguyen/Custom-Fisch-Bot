"""Shake stage (Pixel / Navigation) + the "fish hooked" exit check.

Reconstruction of ``_execute_shake_pixel_mode`` and
``_check_shake_exit_condition``, plus Navigation mode: with Roblox's UI
navigation on, the shake button is already selected, so instead of clicking
it the bot just presses Enter while shake circles are on screen. Returns one of:

* ``"fish_stage"`` - fish detected, proceed to reeling
* ``"restart"``    - timed out with no shake prompt, restart the cycle
* ``None``         - stopped / inconclusive

The Circle shake style from the original is not reconstructed here.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np

from .. import constants as C
from .. import detection as D
from ..capture import Capture, grab_box_once, screen_size

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def execute_shake(bot) -> Optional[str]:
    style = bot.cfg.get("shake_style", "Pixel")
    if style == "Disabled":
        return None
    if style == "Pixel":
        return _shake_pixel(bot)
    if style == "Navigation":
        return _shake_navigation(bot)
    # Circle omitted in the core rewrite.
    print(f"[shake] style {style!r} not implemented in core rewrite; using Pixel")
    return _shake_pixel(bot)


class _ReelWatch:
    """Notices the reel minigame starting while the shake loop is running.

    The hooked-fish probe only runs while no white pixel is in the shake area,
    but some reels draw white into it (Noiseform's leaves, "Click & Hold
    Anywhere!" text and zone icons sit well above the bar), so without this the
    shake loop never ends once the reel is up. Looks at the fish area a few
    times a second and needs a few hits in a row so a stray colour match during
    the shake doesn't cut it short.
    """
    INTERVAL = 0.15
    HITS = 3

    def __init__(self, bot):
        self.box = bot.cfg.fish_box
        track = bot.cfg.rod_setting("fish_track_style", "Color")
        self.seen = None
        if self.box and track != "Disabled" and bot._enabled("Fish"):
            self.seen = bot.reel_detector()
        self._last = 0.0
        self._hits = 0

    def __call__(self, now) -> bool:
        if self.seen is None or now - self._last < self.INTERVAL:
            return False
        self._last = now
        # one-shot MSS grab: a second DXcam camera would share/release the shake one
        frame = grab_box_once(self.box)
        self._hits = self._hits + 1 if frame is not None and self.seen(frame) else 0
        if self._hits >= self.HITS:
            print("     Reel minigame is up - leaving shake")
            return True
        return False


def _shake_pixel(bot) -> Optional[str]:
    s = bot.cfg
    click_count = s.get("shake_click_count", 1)
    color_tolerance = s.get("shake_color_tolerance", 0)
    pixel_tol_base = s.get("shake_pixel_distance_tolerance", 0)
    scan_fps = s.get("shake_scan_fps", 60)
    duplicate_timeout = s.get("shake_duplicate_timeout", 0.3)
    fail_cast_timeout = s.get("shake_fail_cast_timeout", 15)
    scan_delay = (1.0 / scan_fps) if scan_fps > 0 else 0.005

    box = bot.cfg.shake_box
    if not box:
        return "restart"
    shake_width = box["x2"] - box["x1"]
    pixel_distance_tolerance = pixel_tol_base / 1500.0 * shake_width

    use_mss = bot.cfg.get("shake_capture_mode", "MSS") == "MSS"
    cam = Capture(box, use_mss=use_mss)
    reel_up = _ReelWatch(bot)

    last_pixel = None
    duplicate_timer = 0.0
    no_pixel_timer = 0.0
    last_scan = time.time()
    start = time.time()
    GRACE = 2.0

    try:
        while bot.running():
            now = time.time()
            if reel_up(now):
                return "fish_stage"
            frame = None
            try:
                frame = cam.grab()
            except Exception as e:
                print(f"    Frame capture error: {e}")
                time.sleep(0.05)
                continue
            if frame is None:
                time.sleep(scan_delay)
                continue

            white = D.find_white_pixel(frame, color_tolerance)
            if white is not None:
                px, py = white
                screen_x = box["x1"] + px
                screen_y = box["y1"] + py

                is_duplicate = False
                if last_pixel is not None:
                    dist = ((screen_x - last_pixel[0]) ** 2
                            + (screen_y - last_pixel[1]) ** 2) ** 0.5
                    is_duplicate = dist <= pixel_distance_tolerance

                if is_duplicate:
                    duplicate_timer += now - last_scan
                    if duplicate_timer >= duplicate_timeout:
                        bot.input.click_at(screen_x, screen_y, click_count)
                        duplicate_timer = 0.0
                        last_pixel = None
                else:
                    bot.input.click_at(screen_x, screen_y, click_count)
                    last_pixel = (screen_x, screen_y)
                    duplicate_timer = 0.0
                no_pixel_timer = 0.0
            else:
                no_pixel_timer += now - last_scan
                duplicate_timer = 0.0
                last_pixel = None

                # after the grace period, poll the hooked-fish exit probe
                if now - start >= GRACE:
                    if _check_shake_exit_condition(bot) == "fish_stage":
                        return "fish_stage"

                if no_pixel_timer >= fail_cast_timeout:
                    print(f"     No shake prompt for {fail_cast_timeout}s - restarting")
                    return "restart"

            last_scan = now
            time.sleep(scan_delay)
        return None
    finally:
        cam.close()


def _shake_navigation(bot) -> Optional[str]:
    """Press Enter while shake buttons show in the shake area.

    Needs Roblox UI navigation turned on in-game so Enter activates the
    selected shake button. Presses are spaced ``nav_enter_spam_rate`` apart.
    "Shake Button" detection looks for the buttons' "SHAKE" label (see
    ``ShakeButtonFinder``), so chat text, name labels, the cursor or the
    reel's own text don't keep the stage pressing Enter; "Any White" counts
    any white pixel, as before.
    """
    s = bot.cfg
    color_tolerance = s.get("nav_color_tolerance", 0)
    scan_fps = s.get("nav_scan_fps", 150)
    fail_cast_timeout = s.get("nav_fail_cast_timeout", 10)
    stuck_timeout = s.get("shake_stuck_timeout", 10)
    spam_rate = max(0.0, float(s.get("nav_enter_spam_rate", 0.05)))
    scan_delay = (1.0 / scan_fps) if scan_fps > 0 else 0.005

    box = bot.cfg.shake_box
    if not box:
        return "restart"
    finder = None
    if s.get("nav_detect_mode", "Shake Button") != "Any White":
        finder = _shake_button_finder(s)
    cap_box = box
    if finder is not None:
        # a button on the edge of the shake area still needs its whole label in view
        try:
            sw, sh = screen_size()
        except Exception:
            sw, sh = box["x2"], box["y2"]
        m = finder.tw // 2 + 4
        cap_box = {"x1": max(0, box["x1"] - m), "y1": max(0, box["y1"] - m),
                   "x2": min(sw, box["x2"] + m), "y2": min(sh, box["y2"] + m)}
    ox, oy = box["x1"] - cap_box["x1"], box["y1"] - cap_box["y1"]
    bw, bh = box["x2"] - box["x1"], box["y2"] - box["y1"]

    def circles_up(frame) -> bool:
        if finder is None:
            return D.find_white_pixel(frame, color_tolerance) is not None
        return any(0 <= x - ox < bw and 0 <= y - oy < bh for x, y, _score in finder.find(frame))

    use_mss = bot.cfg.get("shake_capture_mode", "MSS") == "MSS"
    cam = Capture(cap_box, use_mss=use_mss)
    reel_up = _ReelWatch(bot)

    start = time.time()
    last_seen = start  # last time circles were on screen (or the stage began)
    circles_since = None  # start of the current run of visible circles
    last_enter = 0.0
    presses = 0
    GRACE = 2.0

    try:
        while bot.running():
            now = time.time()
            if reel_up(now):
                return "fish_stage"
            try:
                frame = cam.grab()
            except Exception as e:
                print(f"    Frame capture error: {e}")
                time.sleep(0.05)
                continue
            if frame is None:
                time.sleep(scan_delay)
                continue

            if circles_up(frame):
                last_seen = now
                if circles_since is None:
                    circles_since = now
                if stuck_timeout and now - circles_since >= stuck_timeout:
                    print(f"     Shake circles stayed up {stuck_timeout}s after {presses} Enter "
                          "presses - is UI navigation on in Roblox? Restarting")
                    return "restart"
                if now - last_enter >= spam_rate:
                    bot.input.send_key_press("enter")
                    last_enter = time.time()
                    presses += 1
                    bot.status("Shake", f"Enter x{presses}", "green")
            else:
                circles_since = None
                if now - start >= GRACE:
                    if _check_shake_exit_condition(bot) == "fish_stage":
                        return "fish_stage"
                if now - last_seen >= fail_cast_timeout:
                    print(f"     No shake circles for {fail_cast_timeout}s - restarting")
                    return "restart"
            time.sleep(scan_delay)
        return None
    finally:
        cam.close()


_FINDERS: dict = {}


def _shake_button_finder(cfg) -> Optional[D.ShakeButtonFinder]:
    """The shake button finder for the current settings (built once), or None
    without its template (then any white pixel counts)."""
    from ..perception import _resource_dir
    try:
        k = screen_size()[1] / 1080.0  # the template is from a 1080p screen
    except Exception:
        k = 1.0
    scale = round(k * float(cfg.get("nav_button_scale", 1.0)), 3)
    threshold = float(cfg.get("nav_match_threshold", 0.6))
    key = (scale, threshold)
    if key not in _FINDERS:
        path = os.path.join(_resource_dir("Detection"), "shake_text.png")
        t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if t is None:
            print(f"     {path} missing - detecting shakes by any white pixel")
            _FINDERS[key] = None
        else:
            _FINDERS[key] = D.ShakeButtonFinder(t, scale, threshold)
    return _FINDERS[key]


def _check_shake_exit_condition(bot) -> Optional[str]:
    """Detect the bottom-left green 'reeling' bar; its disappearance (or
    presence per the original's history logic) signals the fish is hooked."""
    try:
        sw, sh = screen_size()
    except Exception:
        return None
    probe = {
        "x1": 0,
        "y1": int(0.8333333333333334 * sh),
        "x2": int(0.1953125 * sw),
        "y2": sh,
    }
    frame = grab_box_once(probe)
    if frame is None:
        return None
    target = C.SHAKE_EXIT_GREEN_BGR
    tolerance = 60
    lower = np.clip(target - tolerance, 0, 255).astype(np.uint8)
    upper = np.clip(target + tolerance, 0, 255).astype(np.uint8)
    mask = cv2.inRange(frame, lower, upper)
    matching = cv2.countNonZero(mask)

    hist = bot._shake_green_history
    hist.append(matching)
    if len(hist) > 5:
        hist.pop(0)
    # Original: once the green reel bar has been seen and then reads 0, the
    # fishing minigame has begun.
    if matching == 0 and any(h > 0 for h in hist[:-1]):
        return "fish_stage"
    return None
