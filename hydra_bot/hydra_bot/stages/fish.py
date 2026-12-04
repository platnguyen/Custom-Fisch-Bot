"""Fish (reel) stage: hold/release the mouse to keep the bar on the target.

Reconstruction of ``_execute_fish_stage`` + ``_execute_fish_stage_color`` and
its Line/YOLO siblings. All three modes share one PD control loop and differ
only in how the *target line* and *bar centre* are perceived each frame:

* Color - colour masks for the target line and left/right bar edges
* Line  - vertical-edge detection
* YOLO  - an Ultralytics model emitting ``icon`` (target) and ``bar`` boxes

Control law (recovered):
    error         = target_x - bar_center_x
    bar_velocity  = (bar_center_x - last_bar_x) / dt
    damping       = 2.0 if (|err| shrinking and bar moving toward target) else 0.5
    control       = clamp(kp*error + kd*bar_velocity*damping, -pd_clamp, +pd_clamp)
    hold_mouse    = control > 0           # holding reels the bar one way
Edge overrides force release at the far-left / hold at the far-right.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .. import perception as P
from ..capture import Capture, grab_box_once, screen_size
from .. import constants as C
from . import rod_specials

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


class SteadyTapper:
    """"Steady" control: feather the mouse with quick taps instead of long
    hold/release swings.

    Holding pushes the bar one way and releasing lets it fall back, so a long
    hold or release always overshoots. Players keep the bar still by tapping:
    the fraction of each short period spent holding (the duty) sets the net
    push, and a balance duty (``hover``, ~50%) keeps it still. Here the bar is
    driven by speed rather than position:

        wanted_speed = clamp(approach * error, +-max_speed)
        duty         = hover + gain * (wanted_speed - bar_speed)

    Far from the fish the duty saturates (a full hold / release, so long moves
    stay fast); as the bar closes in, the wanted speed drops and the taps brake
    it to a stop on the fish. ``hover`` is learned from any
    persistent speed shortfall (an integral term), since the balance point
    differs per rod.
    """

    def __init__(self, period=0.033, min_tap=0.017, hover=0.5, gain=0.0025,
                 approach=4.5, max_speed=600.0, adapt=0.0004):
        self.period = max(0.02, float(period))
        self.min_tap = max(0.0, float(min_tap))
        self.hover = min(0.85, max(0.15, float(hover)))
        self.gain = float(gain)
        self.approach = float(approach)
        self.max_speed = float(max_speed)
        self.adapt = float(adapt)
        self._cycle_start = None
        self._on = 0.0
        self._velocity = 0.0
        self._ref = None  # (time, x) the velocity is measured from
        self._last_t = None
        self.tapping = False

    def _measure(self, now, x):
        # the game redraws at ~60 Hz, so measure over >= 30 ms to avoid 0/spike aliasing
        if self._ref is None:
            self._ref = (now, x)
            return
        dt = now - self._ref[0]
        if dt >= 0.03:
            v = (x - self._ref[1]) / dt
            self._velocity = 0.5 * self._velocity + 0.5 * v
            self._ref = (now, x)

    def update(self, now, control, error, bar_center, bar_half_width=None) -> bool:
        self._measure(now, bar_center)
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now

        if self._cycle_start is None or now - self._cycle_start >= self.period:
            self._cycle_start = now
            wanted = max(-self.max_speed, min(self.max_speed, self.approach * error))
            duty = self.hover + self.gain * (wanted - self._velocity)
            # learn the balance duty: a persistent speed shortfall means the
            # bar needs more (or less) hold than ``hover`` assumes
            if 0 < dt < 0.2:
                shortfall = max(-300.0, min(300.0, wanted - self._velocity))
                self.hover = min(0.85, max(0.15, self.hover + self.adapt * shortfall * self.period))
            duty = min(1.0, max(0.0, duty))
            self.tapping = 0.0 < duty < 1.0
            on = duty * self.period
            # taps shorter than a game frame get lost; snap to nothing / one frame
            if on < self.min_tap:
                on = 0.0 if on < self.min_tap / 2 else self.min_tap
            elif self.period - on < self.min_tap:
                on = self.period if self.period - on < self.min_tap / 2 else self.period - self.min_tap
            self._on = on
        return (now - self._cycle_start) < self._on


class SmoothTapper:
    """"Smooth" control: like Steady (feathered taps), but steered with a
    model of the bar that it keeps learning, corrected for lag, and tapped on
    its own clock.

    What the bot sees is 60-150 ms old by the time its input lands (capture,
    detection, Roblox's input frame), and Steady reacts to that old picture
    and only taps when a detection comes in - so the bar weaves around the
    fish, worse the slower detection runs. Here:

    * the bar's speed is a line fit over the last ~0.1 s of positions
      (robust to repeated frames and detection jitter)
    * the bar's response to the mouse is learned while fishing:
      ``accel = A * duty + B`` (duty = share of time held), tracked slowly by
      a Kalman filter on the measured speed changes against the duty played
      ``latency`` s earlier, starting from a confident prior so a few noisy
      samples can't swing it. Recordings showed a hold pushing ~2.5x harder
      than a release pulls. Holding always pushes right, so A stays positive
    * position and speed are carried forward through the lag using the push
      the bot's own taps gave the bar since that frame
    * the wanted acceleration is a critically damped spring towards the fish
      that also matches the fish's own speed:
      ``accel = w^2 * error + 2 * zeta * w * (fish speed - bar speed)`` - it
      settles without swinging past and doesn't trail a swimming fish (a
      recording showed ~50 px of lag without the speed term) - and the duty is
      solved from the learned model
    * the duty is played out frame by frame by ``holding()`` - a
      sigma-delta pattern on a ~60 Hz clock - from a separate thread
      (``TapDriver``), so slow detection doesn't make the taps coarse
    """

    def __init__(self, hover=0.3, accel=1700.0, latency=0.12, omega=6.0, zeta=1.0,
                 window=0.1, tick=1 / 60, model=None, drift=0.0003, noise=500.0):
        hover = min(0.85, max(0.15, float(hover)))
        accel = max(50.0, float(accel))
        # prior: a full hold vs a full release spans 2 * accel; balance at ``hover``
        self.a_prior = 2.0 * accel
        self.A, self.B = model if model else (self.a_prior, -self.a_prior * hover)
        # Kalman filter on (A, B) / a_prior: prior spread, per-update drift, sample noise
        self._P0 = np.diag([0.09, 0.09])
        self._P = self._P0.copy()
        self._Q = np.diag([drift, drift])
        self._R = (float(noise) / self.a_prior) ** 2

        self.latency = max(0.0, float(latency))
        self.omega = float(omega)
        self.zeta = float(zeta)
        self.window = max(0.03, float(window))
        self.tick = float(tick)
        self.width = None  # fish box width, to skip samples where a wall stops the bar
        self.duty = self.hover
        self._samples = []  # (time, bar centre)
        self._vel_hist = []  # (time, speed)
        self._targets = []  # (time, target x), for the fish's speed
        self._duties = []  # (time, duty) history
        self._velocity = 0.0
        self._acc = 0.0  # sigma-delta accumulator
        self._tick_start = None
        self._hold = False
        self.tapping = False

    @property
    def hover(self):
        """Balance duty of the learned model (the bar keeps its speed)."""
        if abs(self.A) < 1e-6:
            return 0.5
        return min(1.0, max(0.0, -self.B / self.A))

    def model(self):
        """The learned (A, B) to start the next fish from."""
        return (self.A, self.B)

    def _speed(self, now, x):
        self._samples.append((now, x))
        # the last ``window`` s, but at least 4 detections when they come slowly
        while (len(self._samples) > 4 and now - self._samples[0][0] > self.window) \
                or now - self._samples[0][0] > 3 * self.window:
            self._samples.pop(0)
        if len(self._samples) >= 3 and self._samples[-1][0] - self._samples[0][0] >= 0.03:
            t = np.array([p[0] for p in self._samples])
            y = np.array([p[1] for p in self._samples])
            t = t - t.mean()
            self._velocity = float((t * (y - y.mean())).sum() / (t * t).sum())
        return self._velocity

    def _target_speed(self, now, x):
        """Speed of what the bar chases (the fish), from the last ~0.25 s."""
        if self._targets and abs(x - self._targets[-1][1]) > 40:
            self._targets = []  # a jump (e.g. onto a zone), not motion
        self._targets.append((now, x))
        while self._targets and now - self._targets[0][0] > 0.25:
            self._targets.pop(0)
        if len(self._targets) < 3 or self._targets[-1][0] - self._targets[0][0] < 0.08:
            return 0.0
        t = np.array([p[0] for p in self._targets])
        y = np.array([p[1] for p in self._targets])
        t = t - t.mean()
        return float(np.clip((t * (y - y.mean())).sum() / (t * t).sum(), -600.0, 600.0))

    def _mean_duty(self, t0, t1):
        """Time-averaged duty played over [t0, t1]."""
        total = span = 0.0
        for i, (a, duty) in enumerate(self._duties):
            b = self._duties[i + 1][0] if i + 1 < len(self._duties) else t1
            lo, hi = max(a, t0), min(b, t1)
            if hi > lo:
                total += duty * (hi - lo)
                span += hi - lo
        return total / span if span > 0 else None

    def _learn(self, now, v, free):
        """Fit accel = A * duty + B to the latest speed change."""
        self._vel_hist.append((now, v, free))
        while len(self._vel_hist) > 2 and now - self._vel_hist[1][0] > 0.1:
            self._vel_hist.pop(0)
        t0, v0, free0 = self._vel_hist[0]
        if now - t0 < 0.06 or not (free and free0):
            return
        u = self._mean_duty(t0 - self.latency, now - self.latency)
        if u is None:
            return
        # only learn while the tapping varies: with a steady duty the speed
        # changes can't tell push from pull, and the fit drifts towards
        # "the mouse does little" (which then makes the steering overshoot)
        recent = [d for t, d in self._duties if t >= now - self.latency - 0.4]
        if not recent or max(recent) - min(recent) < 0.35:
            return
        a_obs = (v - v0) / (now - t0) / self.a_prior
        phi = np.array([u, 1.0])
        theta = np.array([self.A, self.B]) / self.a_prior
        P = self._P + self._Q
        k = P @ phi / (self._R + phi @ P @ phi)
        theta = theta + k * (a_obs - phi @ theta)
        self._P = P - np.outer(k, phi @ P)
        # a hold always pushes right harder than a release: keep A sensible
        theta[0] = np.clip(theta[0], 0.4, 3.0)
        theta[1] = np.clip(theta[1], -2.0, 0.0)
        self.A, self.B = float(theta[0] * self.a_prior), float(theta[1] * self.a_prior)

    def _pushed(self, now):
        """Speed and distance the bot's own taps added over the last ``latency`` s."""
        dv = dx = 0.0
        start = now - self.latency
        for i, (t0, duty) in enumerate(self._duties):
            t1 = self._duties[i + 1][0] if i + 1 < len(self._duties) else now
            a, b = max(t0, start), min(t1, now)
            if b <= a:
                continue
            acc = self.A * (duty - self.hover)  # push beyond what keeps the speed
            dx += acc * (b - a) * ((b - a) / 2.0 + (now - b))  # carried on to now
            dv += acc * (b - a)
        return dv, dx

    def _set_duty(self, now, duty):
        self.duty = min(1.0, max(0.0, duty))
        self.tapping = 0.0 < self.duty < 1.0
        self._duties.append((now, self.duty))
        while len(self._duties) > 2 and self._duties[1][0] < now - self.latency - 0.3:
            self._duties.pop(0)

    def update(self, now, control, error, bar_center, bar_half_width=None) -> bool:
        """New detection: learn, re-plan the duty. Returns the hold state for now."""
        v = self._speed(now, bar_center)
        free = True  # a wall stops the bar whatever the mouse does
        if self.width and bar_half_width:
            free = 6 < bar_center - bar_half_width and bar_center + bar_half_width < self.width - 6
        self._learn(now, v, free)
        v_fish = self._target_speed(now, bar_center + error)
        dv, dx = self._pushed(now)
        v_now = v + dv
        # carry both forward through the lag: the fish at its speed, the bar
        # at its speed plus what the bot's taps added since
        e_now = error + (v_fish - v) * self.latency - dx
        want = self.omega ** 2 * e_now + 2.0 * self.zeta * self.omega * (v_fish - v_now)
        self._set_duty(now, (want - self.B) / self.A)
        return self.holding(now)

    def coast(self, now) -> bool:
        """No bar/fish this frame: tap at the balance duty so the bar stays put."""
        self._set_duty(now, self.hover)
        return self.holding(now)

    def force(self, now, duty) -> None:
        """Override the planned duty (e.g. a full hold at the bar's edge)."""
        self._set_duty(now, duty)

    def holding(self, now) -> bool:
        """Hold state for this moment: each ~frame-long tick is held or not so
        the running share of held ticks follows ``duty``."""
        if self._tick_start is None or now - self._tick_start >= self.tick:
            self._tick_start = now
            self._acc += self.duty
            self._hold = self._acc >= 0.5
            if self._hold:
                self._acc -= 1.0
        return self._hold


class TapDriver:
    """Applies a SmoothTapper's hold state on its own ~2 ms clock, so taps keep
    their frame-by-frame rhythm however long a detection takes."""

    def __init__(self, bot, tapper):
        import threading
        self.bot, self.tapper = bot, tapper
        self.holding = False
        self.paused = True  # the reel loop un-pauses once it has a target
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="tap-driver")
        self._thread.start()

    def _run(self):
        inp = self.bot.input
        while not self._stop.is_set() and self.bot.running():
            want = False if self.paused else self.tapper.holding(time.time())
            if want != self.holding:
                (inp.left_down if want else inp.left_up)()
                self.holding = want
            time.sleep(0.002)
        if self.holding:
            inp.left_up()
            self.holding = False

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=0.5)


def execute_fish_stage(bot) -> Optional[str]:
    """Returns "caught", "lost", "restart" (no fish area) or None (stopped)."""
    style = bot.cfg.rod_setting("fish_track_style", "Color")
    if style == "Disabled":
        return None
    print(f" === FISH STAGE ({style}) ===")
    try:
        if style == "YOLO":
            return _reel_loop(bot, mode="YOLO")
        if style == "Line":
            return _reel_loop(bot, mode="Line")
        return _reel_loop(bot, mode="Color")
    finally:
        try:
            bot.input.left_up()
        except Exception:
            pass
        # a rod special may have left the cursor on a sign in the reel bar,
        # right above the hotbar; the next cast clicks wherever it is
        bot.park_cursor()


def _reel_loop(bot, mode: str) -> Optional[str]:
    s = bot.cfg
    rod = s.current_rod()

    # per-rod control gains
    if mode == "Line":
        kp = s.get("fish_line_kp", 0.9)
        kd = s.get("fish_line_kd", 0.3)
        pd_clamp = s.get("fish_line_pd_clamp", 1.0)
        scan_fps = s.get("fish_line_scan_fps", 120)
        lost_timeout = s.get("fish_line_lost_timeout", 0.5)
    elif mode == "YOLO":
        kp = s.rod_setting("fish_yolo_kp", 0.9)
        kd = s.rod_setting("fish_yolo_kd", 0.3)
        pd_clamp = s.rod_setting("fish_pd_clamp", 1.0)
        scan_fps = s.rod_setting("fish_scan_fps", 120)
        lost_timeout = s.rod_setting("fish_lost_timeout", 0.5)
    else:  # Color
        kp = s.rod_setting("fish_kp", 0.9)
        kd = s.rod_setting("fish_kd", 0.3)
        pd_clamp = s.rod_setting("fish_pd_clamp", 1.0)
        scan_fps = s.rod_setting("fish_scan_fps", 120)
        lost_timeout = s.rod_setting("fish_lost_timeout", 0.5)

    scan_delay = (1.0 / scan_fps) if scan_fps > 0 else 0.001

    box = bot.cfg.fish_box
    if not box:
        print(" No fish area set - cannot proceed")
        return "restart"
    width = box["x2"] - box["x1"]

    # colour config (Color/Line perception)
    target_color = s.rod_color("fish_target_line_color")
    left_color = s.rod_color("fish_left_bar_color")
    right_color = s.rod_color("fish_right_bar_color")
    arrow_color = s.rod_color("fish_arrow_color")
    target_tol = s.rod_tolerance("fish_target_line_tolerance")
    left_tol = s.rod_tolerance("fish_left_bar_tolerance")
    right_tol = s.rod_tolerance("fish_right_bar_tolerance")
    arrow_tol = s.rod_tolerance("fish_arrow_tolerance")

    yolo = None
    if mode == "YOLO":
        try:
            yolo = P.get_yolo_detector(s.rod_setting("fish_yolo_rod", "Tryhard Rod.pt"))
        except Exception as e:
            print(f" YOLO unavailable ({e}); aborting fish stage")
            return "restart"
    yolo_conf = s.rod_setting("fish_yolo_confidence", 0.25)

    use_mss = bot.cfg.get("shake_capture_mode", "MSS") == "MSS"
    special = rod_specials.create(bot, box) if s.get("rod_specials_enabled", True) else None
    # a special that reads around the bar (Noiseform's fish rule) gets a taller
    # capture; the rest of the loop still sees exactly the fish box
    pad = int(getattr(special, "pad_y", 0) or 0)
    top = min(pad, box["y1"])
    if pad:
        try:
            screen_h = screen_size()[1]
        except Exception:
            screen_h = box["y2"] + pad
        cap_box = dict(box, y1=box["y1"] - top, y2=min(screen_h, box["y2"] + pad))
    else:
        cap_box = box
    box_h = box["y2"] - box["y1"]
    cam = Capture(cap_box, use_mss=use_mss)

    # holds register anywhere on the game view; keep the cursor off the hotbar
    bot.input.set_cursor(*bot.park_point())

    control_mode = (s.get("fish_line_control_mode", "Steady") if mode == "Line"
                    else s.rod_setting("fish_control_mode", "Steady"))
    tapper = driver = None
    if control_mode == "Smooth" and isinstance(special, rod_specials.StellarwaveMelody):
        # its sign clicks press the mouse themselves; a tap thread would fight them
        print(" Smooth control doesn't mix with Stellarwave's sign clicks - using Steady")
        control_mode = "Steady"
    if control_mode == "Smooth":
        try:
            k = screen_size()[1] / 1080.0  # the bar's push was measured at 1080p
        except Exception:
            k = 1.0
        tapper = SmoothTapper(
            hover=s.rod_setting("fish_smooth_balance", 0.26),
            accel=float(s.rod_setting("fish_smooth_accel", 1700)) * k,
            latency=s.rod_setting("fish_smooth_latency", 0.12),
            omega=s.rod_setting("fish_smooth_stiffness", 6.0),
            zeta=s.rod_setting("fish_smooth_damping", 1.0),
            model=getattr(bot, "_smooth_model", {}).get(rod),  # learned on the last fish
        )
        tapper.width = width
        driver = TapDriver(bot, tapper)
    elif control_mode == "Steady":
        tapper = SteadyTapper(
            period=s.get("fish_steady_tap_period", 0.033),
            min_tap=s.get("fish_steady_min_tap", 0.017),
            hover=getattr(bot, "_steady_hover", {}).get(rod, s.get("fish_steady_hover", 0.5)),
            gain=s.get("fish_steady_gain", 0.0025),
            approach=s.get("fish_steady_approach", 4.5),
            max_speed=s.get("fish_steady_max_speed", 600),
        )
    print(f" Control mode: {control_mode}")

    last_bar_x = None
    last_error = None
    last_bar_time = time.time()
    is_holding = False
    target_lost_timer = 0.0
    last_scan = time.time()
    last_exit_check = 0.0  # probe as soon as the minigame has been gone exit_grace
    exit_interval = 0.5
    exit_grace = min(0.15, lost_timeout * 0.5)  # rides out one-frame detection misses
    minigame_seen_at = None  # the probe waits until the bar has been seen once

    try:
        while bot.running():
            now = time.time()
            try:
                strip = cam.grab()
            except Exception:
                time.sleep(0.001)
                continue
            if strip is None:
                time.sleep(0.001)
                continue
            frame = strip[top:top + box_h] if pad else strip

            seen = special.perceive(frame) if special is not None and mode != "YOLO" else None
            if seen is not None:
                target_x, bar_left, bar_right = seen
                bar_center_x = None if bar_left is None else (bar_left + bar_right) / 2.0
            else:
                target_x, bar_center_x, bar_left, bar_right = _perceive(
                    frame, mode, yolo, yolo_conf,
                    target_color, left_color, right_color, arrow_color,
                    target_tol, left_tol, right_tol, arrow_tol,
                )
            if special is not None:
                special.see(frame, now, yolo)
                if mode != "YOLO":
                    target_x = special.filter_target(frame, target_x, now)
                if pad:
                    fx = special.fish_x(strip, top, box_h)
                    if fx is not None:
                        target_x = fx
                special.tick(now, driver.holding if driver is not None else is_holding)

            signs_only = special is not None and getattr(special, "signs_only", False)
            signs_visible = signs_only and special.minigame_visible(now)
            if signs_visible or (target_x is not None and bar_center_x is not None):
                minigame_seen_at = now

            # periodic hooked-fish-ended probe (green bar reappears -> caught).
            # Only once the minigame is gone: the probe is a loose colour match
            # on the bottom-left corner, and greenish scenery there (teal floors)
            # matches it while the bar is still on screen
            if (minigame_seen_at is not None and now - minigame_seen_at >= exit_grace
                    and now - last_exit_check >= exit_interval):
                last_exit_check = now
                if _check_fish_exit_condition(bot) == "fish_stage":
                    print(" Fish caught (exit condition met)")
                    return "caught"

            if signs_visible:
                # the bar isn't steered here, so losing it doesn't mean the fish is gone
                if driver is not None:
                    driver.paused = True
                if is_holding:
                    bot.input.left_up()
                    is_holding = False
                bot.status("Signs Only", f"{special.name}: clicking signs", "green")
                target_lost_timer = 0.0
                last_scan = now
                time.sleep(scan_delay)
                continue

            if target_x is None or bar_center_x is None:
                if driver is not None:
                    tapper.coast(now)  # hold the bar where it is rather than let it run off
                target_lost_timer += now - last_scan
                if target_lost_timer >= lost_timeout:
                    print(f" Target lost for {lost_timeout}s - exiting fish stage")
                    return "lost"
                last_scan = now
                time.sleep(scan_delay)
                continue
            target_lost_timer = 0.0
            raw_target = target_x
            if special is not None:
                target_x = special.adjust_target(target_x, bar_left, bar_right, now)

            # --- PD control -------------------------------------------
            error = target_x - bar_center_x
            p_term = kp * error
            d_term = 0.0
            dt = now - last_bar_time
            if dt > 0.001 and last_bar_x is not None:
                bar_velocity = (bar_center_x - last_bar_x) / dt
                err_shrinking = (last_error is not None
                                 and abs(error) < abs(last_error))
                moving_toward = ((error > 0 and bar_velocity > 0)
                                 or (error < 0 and bar_velocity < 0))
                damping = 2.0 if (err_shrinking and moving_toward) else 0.5
                d_term = kd * bar_velocity * damping
            control = max(-pd_clamp, min(pd_clamp, p_term + d_term))
            if tapper is not None:
                half = (abs(bar_right - bar_left) / 2.0
                        if bar_left is not None and bar_right is not None else None)
                should_hold = tapper.update(now, control / (pd_clamp or 1.0), error,
                                            bar_center_x, half)
            else:
                should_hold = control > 0

            # edge overrides
            edge = max(1.0, width * 0.08)
            if target_x < edge:
                should_hold = False
            elif target_x > width - edge:
                should_hold = True

            if driver is not None:
                # the tap thread plays the duty out; edges force a full hold/release
                if target_x < edge:
                    tapper.force(now, 0.0)
                elif target_x > width - edge:
                    tapper.force(now, 1.0)
                driver.paused = False
                is_holding = driver.holding
            # apply only on state change
            elif should_hold and not is_holding:
                bot.input.left_down()
                is_holding = True
            elif not should_hold and is_holding:
                bot.input.left_up()
                is_holding = False
            if driver is not None:
                bot.status("Smooth", f"Err {error:.0f}px  duty {tapper.duty:.0%}", "green")
            elif tapper is not None and tapper.tapping:
                bot.status("Steady", f"Err {error:.0f}px  duty~{tapper.hover:.0%}", "green")
            elif is_holding:
                bot.status("Holding", f"Err {error:.0f}px", "green")
            else:
                bot.status("Releasing", f"Err {error:.0f}px", "yellow")

            if special is not None:
                note = getattr(special, "note_x", None)
                hidden = getattr(special, "line_hidden", False)
                special_name = special.name
                zones = dict(getattr(special, "zones", None) or {})
                zone_left = special.time_left(now) if zones else None
                zone_aim = special.target_kind if getattr(special, "aiming", False) else None
            else:
                note, hidden, special_name = None, False, None
                zones, zone_left, zone_aim = {}, None, None
            bot.overlay["fish"] = {
                "t": now, "box": box, "target": raw_target, "aim": target_x,
                "bar": (bar_left, bar_right), "holding": is_holding, "err": error,
                "note_x": note, "hidden": hidden, "special": special_name,
                "tapping": bool(tapper and tapper.tapping),
                "zones": zones, "zone_left": zone_left, "zone_aim": zone_aim,
            }

            last_bar_x = bar_center_x
            last_bar_time = now
            last_error = error
            last_scan = now
            time.sleep(scan_delay)
        return None
    finally:
        cam.close()
        if driver is not None:
            driver.stop()
        if driver is not None:
            # remember how the bar answered the mouse for this rod's next fish
            if not hasattr(bot, "_smooth_model"):
                bot._smooth_model = {}
            bot._smooth_model[rod] = tapper.model()
        elif tapper is not None:
            # remember the learned balance point for this rod's next fish
            if not hasattr(bot, "_steady_hover"):
                bot._steady_hover = {}
            bot._steady_hover[rod] = tapper.hover
        if special is not None:
            special.close()


def _perceive(frame, mode, yolo, yolo_conf,
              target_color, left_color, right_color, arrow_color,
              target_tol, left_tol, right_tol, arrow_tol):
    """Return (target_x, bar_center_x, bar_left_x, bar_right_x); any may be None."""
    if mode == "YOLO" and yolo is not None:
        icon_cx, bar_lx, bar_rx, bar_cx = yolo.detect(frame, yolo_conf)
        return icon_cx, bar_cx, bar_lx, bar_rx

    det = P.detect_fish_colors_in_frame(
        frame,
        use_line_detection=(mode == "Line"),
        target_line_color=target_color,
        left_bar_color=left_color,
        right_bar_color=right_color,
        arrow_color=arrow_color,
        target_line_tolerance=target_tol,
        left_bar_tolerance=left_tol,
        right_bar_tolerance=right_tol,
        arrow_tolerance=arrow_tol,
    )
    target_x = det["target_middle_x"]
    bar_left = det["bar_left_x"]
    bar_right = det["bar_right_x"]
    arrow = det["arrow_center_x"]

    bar_center = None
    if bar_left is not None and bar_right is not None:
        if bar_left > bar_right:
            bar_left, bar_right = bar_right, bar_left
        bar_center = (bar_left + bar_right) / 2.0
    elif arrow is not None:
        bar_center = arrow
        bar_left = bar_right = None  # width unknown
    return target_x, bar_center, bar_left, bar_right


def _check_fish_exit_condition(bot) -> Optional[str]:
    """Green reel bar visible at bottom-left again -> minigame finished."""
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
    if cv2.countNonZero(mask) > 0:
        return "fish_stage"
    return None
