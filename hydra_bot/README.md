# hydra_bot — core rewrite

A clean-room Python rewrite of the **core** of the Hydra fishing macro,
reconstructed from the decompiled `HydraBackend.exe`.

> **What this actually is.** Despite the name, `hydra.exe` is **not** the
> THC-Hydra password cracker. It is a game-automation macro for the Roblox
> fishing game *Fisch* — it reads the screen (MSS / DXcam / YOLO) and sends
> mouse/keyboard input to automate casting, shaking, and reeling. Its only
> network use is optional Discord webhook notifications; there is no
> credential/attack code anywhere in it.

## Getting started (new users)

### 1. What you need

- **Windows 10 or 11.** The bot sends real mouse/keyboard input and captures
  the screen through Win32 APIs, so it only runs on Windows (`hydra_bot_mac/`
  is a separate, experimental macOS port).
- **Python 3.13 or 3.14** from [python.org](https://www.python.org/downloads/).
  In the installer, tick **"Add python.exe to PATH"** and keep **tcl/tk**
  (Tkinter) selected, since the GUI needs it.
- **Roblox** with *Fisch* installed.
- **Git** (optional). You can also download the repo as a ZIP from GitHub
  (*Code → Download ZIP*).

### 2. Download and install

Open **Command Prompt** or **PowerShell**:

```bat
git clone https://github.com/platnguyen/Custom-Fisch-Bot.git
cd Custom-Fisch-Bot\hydra_bot
python -m pip install -r requirements.txt
```

The repo root holds several projects. Run everything from inside the
**`hydra_bot`** folder, the one that contains `run_gui.py`.

`requirements.txt` also installs **Ultralytics**, which pulls in PyTorch (a
large download, several GB). You only need it for the YOLO track style (the
Noiseform and Stellarwave rods). To skip it, install just the core packages:

```bat
python -m pip install numpy opencv-python mss pywin32 dxcam
```

### 3. Start the GUI

```bat
python run_gui.py
```

(`python -m hydra_bot` does the same thing.) To get a double-clickable
`HydraGUI.exe` instead, run `build_exe.bat` (or `build_exe.bat full` to bundle
YOLO). The exe is written to `dist\HydraGUI\`.

### 4. First-time setup in the GUI

All settings save automatically to `config.json` in the `hydra_bot` folder.

1. **Set up Roblox.** Run it in fullscreen or maximized. The bot was tuned
   at **1080p**, so other resolutions may need tuning.
2. **Redraw the detection areas** (Main tab, *drag-to-select*). The areas
   in the shipped `config.json` match the author's screen, not yours:
   - **Fish box**: a tight box around the reel bar at the bottom of the
     screen during the catch minigame.
   - **Shake box**: the middle of the screen, where the shake buttons appear.
   - **Totem box**: only needed if you use the totem feature.

   Press **F1** (*Change Area*) at any time to stop the bot and jump back
   to these settings.
3. **Match your hotbar.** On the Main tab, set which hotbar slot holds each
   item. The defaults are rod `1`, equipment bag `2`, aurora totem `3`,
   sundial `4`, potion `5`, mystic mirror `7`.
4. **Choose your rod** on the Fish tab. Some rods have their own settings
   and track style (see *Rod specials* below).
5. **Navigation shake only:** turn on Roblox **UI Navigation** (the `\`
   key by default). Pixel shake mode doesn't need it.
6. **Check the cursor park point** (Main tab → *Cursor Park*). *Auto* works
   for most people. Make sure it isn't over your hotbar.

### 5. Run it

Stand at a fishing spot in-game with your rod in the slot you set, then
press **F3** (or click **Start**). The GUI minimizes and focuses Roblox.

| Hotkey | Action |
|--------|--------|
| **F3** | Start / stop |
| **F1** | Stop and open the detection-area settings |
| **F4** | Exit |

You can rebind all three on the Main tab. They work while Roblox is focused.

### Troubleshooting

- **`python` is not recognized:** Python isn't on PATH. Reinstall it with
  "Add python.exe to PATH" ticked, or use `py` instead of `python`.
- **`No module named tkinter`:** reinstall Python with *tcl/tk* selected.
- **Nothing happens or the bar isn't tracked:** redraw the fish box so it
  tightly covers the reel bar, and check the rod's colours on the Fish tab
  (the eyedropper can pick them off the screen).
- **Shakes or hotbar presses get skipped:** your FPS is probably low. Raise
  the values under *Click Timing* on the Main tab (see below).
- **Fish tab says the YOLO model can't run:** install `ultralytics`
  (`python -m pip install ultralytics`) or use `build_exe.bat full`.
- **Screen capture fails:** change the capture mode (MSS / DXcam) on the
  Main tab.

## How the original is built

| File | What it is |
|------|------------|
| `hydra.exe` (8 MB) | **Tauri** (Rust + WebView) GUI front-end |
| `HydraBackend.exe` (296 MB) | **PyInstaller onefile, Python 3.14** — the entire bot (one ~15k-line module). Bundles PyTorch/Ultralytics, OpenCV, MSS, DXcam, pywin32 |
| `AppraiserXBackend.exe` (32 MB) | PyInstaller OCR helper (Tesseract) |
| `YOLO rods/*.pt` | Ultralytics models for the YOLO fish-track style |
| `Detection/{sun,moon}.png` | templates for totem day/night detection |
| `config.json` | ~490 settings + detection boxes |

The GUI ran the backend with `--headless` and drove it over a localhost HTTP
API. This rewrite reproduces the backend and replaces both with one in-process
Tk GUI.

## What was rebuilt (and what wasn't)

Target language is **Python** — the original already is Python, and the stack
(PyTorch/OpenCV/Tkinter) makes a C++ port pointless. Per the chosen scope this
rewrite covers the **core bot** and **omits the cosmetic layer**:

**Included**
- Main cycle orchestration (`run_bot_cycle`)
- **Cast**: Normal + Perfect, including the Perfect-Cast *Idiotproof* release
  solver (green-bobber tracking + white-fill prediction)
- **Shake**: Pixel mode, Navigation mode (presses Enter while shake buttons show - found by their "SHAKE" label, `Detection/shake_text.png`, so chat, name labels and the cursor don't count; needs Roblox UI navigation on) + the "fish hooked" exit probe. Both modes also leave for the reel as soon as the reel minigame shows in the fish area
- **Fish (reel)**: the PD control loop for **Color / Line / YOLO** tracking
- **Totem** (day/night template match + item use), **Potion**, **Misc** loadout
- `config.json` loading with per-rod overrides (`<key>_<Rod>`)
- **Discord webhook** notifications (`discord.py`)

**Omitted** (cosmetic / out of scope): the Tk starfield GUI, the in-app
shop/rebirth/passive-income meta-game, the HTTP API, auto-reconnect, and the
Circle shake style and Prediction/GigaSigma/Velocity release styles (Pixel + Idiotproof are the
defaults; the others share the same loops and differ only in threshold maths).
Their settings and GUI controls are gone too, so everything left in the GUI
and `config.json` is something the bot actually reads.

## Layout

```
hydra_bot/
  constants.py     Win32 flags, timings, colours (recovered values)
  config.py        Config load/save, per-rod override lookup
  win_input.py     keyboard/mouse via user32 + win32api (Windows only)
  capture.py       MSS / DXcam screen capture -> BGR frames
  detection.py     pixel primitives (green/white/line/colour, velocity)
  perception.py    fish colour/line perception, YOLO, day/night match
  stages/
    cast.py        normal + perfect cast + idiotproof release
    shake.py       pixel / navigation shake + exit check
    fish.py        PD reel controller (Color/Line/YOLO)
    totem.py       day/night totem actions
    potion.py      potion use
  bot.py           HydraBot: state + cycle orchestration
  discord.py       Discord webhook notifier (background thread)
  gui.py           the desktop GUI (HydraGUI.exe)
  overlay.py       on-screen indicators over Roblox
  __main__.py      `python -m hydra_bot` (opens the GUI)
  default_config.json   the recovered defaults
```

Place the `YOLO rods/` and `Detection/` folders next to the `hydra_bot`
package (same layout as the original) if you use YOLO or totem detection.

## GUI / exe (easiest)

```bat
python run_gui.py          :: run the GUI straight from source
build_exe.bat              :: build dist\HydraGUI\HydraGUI.exe (no YOLO)
build_exe.bat full         :: same, but bundles PyTorch/Ultralytics for YOLO
```

The GUI runs the bot in-process and saves every change to `config.json`
(next to the exe). The dark UI mirrors the original Hydra front-end. Tabs:
**Main** (capture mode, hotkey/hotbar Rebind, window prefs, drag-to-select
detection areas, cursor park point, stage toggles, loadout), **Cast** (style + step sequence),
**Shake**, **Fish** (track style, add/delete rods, per-rod colours with a
click-to-pick screen eyedropper, per-rod reel tuning), **Totem** (+ potions),
**Discord** (webhook notifications + test button), **Extra** (reload/reset,
searchable editor for every key, live log). Global hotkeys still work while
Roblox is focused: F3 start/stop, F1 change area, F4 exit (all rebindable).

## Running from source

The bot targets **Windows + Roblox** (it sends OS input and captures the
screen), exactly like the original. On Windows:

```bash
pip install -r requirements.txt
python run_gui.py          # or: python -m hydra_bot
```

The pure-logic layer (config, detection, perception, PD control) imports and
runs on any OS; only `win_input` and live capture require Windows + a display.

## Cursor parking

Casting presses the mouse wherever the cursor is, so a cursor left on the
hotbar selects or unequips items. The bot keeps it on a **park point**
(Main tab → *Cursor Park*) and moves it back there before every cast, before
the Perfect-cast press, after the camera look-drags, and after every fish
stage (all rods). Each move is *verified*: Roblox handles input once a frame
and can put the cursor back where a right-drag started a frame later, so the
bot waits a frame, checks with `GetCursorPos`, and retries.

* **Auto** (default): centred over the shake area, 10% below its top, and
  always at least 12% of the screen height above the reel bar (the hotbar is
  below the reel bar).
* **Custom**: click *Pick* and click anywhere on the game view
  (`cursor_park_x/y`). The area below the reel bar is shaded as a no-go zone.

Totem and potion clicks use the same point. The GUI enables per-monitor DPI
awareness, so display scaling doesn't shift cursor positions.

## Click timing

Roblox reads input once per rendered frame. A click whose press and release
land in the same frame, or that arrives in the frame the cursor jumped onto a
button, can be dropped or go to whatever was hovered before; the same goes for
very short key taps. So every click (shake, totem, potion) moves onto the
target, rests there for a frame, then holds the button across a frame, and key
taps (hotbar, equipment bag) are held too. Tune on the Main tab → *Click
Timing* (`input_click_hover_ms` 17, `input_click_hold_ms` 20,
`input_click_gap_ms` 30, `input_key_hold_ms` 25); raise them if shakes or
hotbar switches get skipped at low FPS.

## Discord webhooks

Turn on in the **Discord** tab and paste a channel webhook URL
(*Channel settings → Integrations → Webhooks*). Messages are embeds with the
rod, loops, fish caught, cycles, runtime, fish/hour and current status; the
*Screenshot* style also attaches a capture of the screen.

| Setting | Effect |
|---------|--------|
| `discord_enabled`, `webhook_url` | on/off and destination |
| `discord_message_style` | `Screenshot` or `Text` |
| `loops_screenshot` / `loops_text` | report every N loops for that style (0 = off) |
| `discord_status_interval_minutes` | periodic status while running (0 = off) |
| `discord_notify_start_stop` | message on start / stop / exit |
| `discord_notify_errors` | message when a cycle crashes (max once a minute) |
| `discord_ping_user_id` | user to @mention on errors |

Sending happens on a background thread, so the bot never waits on the network;
rate limits (HTTP 429) are retried. **Send Test** posts one message and
reports the result. The shipped defaults have no
webhook and notifications off.

## Rod specials (`stages/rod_specials.py`)

Some rods add a mechanic on top of the normal reel. These were worked out from
gameplay recordings and hook into the reel loop (toggle each on the Fish tab
when that rod is selected; `rod_specials_enabled` turns them all off):

| Rod | What happens in-game | What the bot does |
|-----|----------------------|-------------------|
| **Pinions Aria** | Music notes fall straight down onto the bar (~1.4 s); catching one with the bar raises progress speed | Finds notes above the bar by `pinions_note_color_1`, steers the bar under the lowest one while keeping the fish inside the bar (`pinions_note_threshold` = max chase distance) |
| **Halibut Harpoon** | Harpoon volleys (black arrows) and red slashes cross the bar | Only a tall vertical line counts as the fish line; ignores the box borders and big jumps, and holds the last position through slashes (`halibut_*`) |
| **Stellarwave Melody** | Zodiac signs scroll through the bar; touching them in order (♈ ♉ ♊ …) lights the stars above | Reads the lit-star count, cuts the next sign from the top row, finds it in the bar (YOLO `Stellarwave Signs.pt`, or template matching) and moves the cursor onto it (+ click) (`stellarwave_*`). The reel counts as started once the zodiac row shows above the fish box, whatever the rod's colours are set to (the new-look reel has none the defaults match). YOLO hits below the confidence setting still count where the same sign was seen confidently in the last 1.5 s, since the fish icon passing over a sign drops its score |
| **Noiseform** | A symbol flashes three times over the middle of the screen (dark ⚠ triangle, white ! square or green ! circle), then three zones with those symbols appear in the bar for ~2.25 s; the bar must sit on the matching zone when they resolve. A match advances the catch; a wrong one shrinks the bar (to 110-200 px of ~250 in every recorded case) | `ZoneIndicatorWatcher` watches the indicator area (from the fish box: centred over it, ~317 px above, at 1080p) on its own thread against a running background and labels each flash by how the area changed - darker = warning, brighter = grey, greener = green (13/13 recorded events). `noiseform_zone_target` **Auto** (default; older fixed choices count as Auto - a fixed zone is wrong 2 times in 3, only Off opts out): the zones' arrival picks the flashed symbol (warning if it was missed). Zones come from the YOLO model or template matching; `noiseform_zone_lead` s plus the travel time (distance / 350 px/s) before they resolve, the bar is moved onto the target zone and stays committed, keeping off the others where the gap allows and aiming inside the middle half of that range nearest the fish. The fish is found first by a pixel rule - it's the only thin dark line poking out above *and* below the track (darker than the scenery 10-16 px either side, so a dark background doesn't fool it); the reel loop captures ~22 px (1080p) above and below the fish box - and by YOLO only when that isn't clear-cut: on or next to a zone the model missed the fish for 1.2 s or put it on an edge (55-78 px off). The rule found the fish in ~90% of reel frames of six recordings and was right every time the two disagreed. |
| **Duskwire** | No extra mechanic, but the reel beats colour matching: the track is see-through (its grey follows the scenery), the bar is black with a faded left side, the fish is a white line, and a white note blinks inside the bar. With fixed colours the bar was 25+ px off in 59% of a recording's reel frames (median 32 px), the note dragged the fish off, and the white scenery in the fish box counted as a fish when no reel was up | Finds both by shape instead of colour (`find_duskwire`, `duskwire_detection_enabled`): the fish is the thin white line through 80% of the track's rows with track or bar beside it (the note is half that tall); the bar is the widest run of columns darker than the track, bridging the line and note. The auto reel-start check uses it too. Right in all 1374 reel frames of the recording and no false hits outside the reel, at ~0.5 ms a frame - no YOLO model needed. The rod's colour settings are ignored while it's on |
| **Record Breaker** | ~3 s into each reel (then every ~8.5 s) a vinyl record pops up over the middle of the screen. A white marker runs round its rim clockwise from 12 o'clock (one turn a second, sometimes half that) and a pink zone with a yellow centre sits at a random angle; pressing **F** (the key hint under the record) with the marker within ~5° of the yellow centre is CRIT!, within ~19° (the pink zone) HIT!, otherwise MISS (44 recorded presses, no exceptions). Hits fill the 7-step "LOCKED IN" meter above the bar. The record is also a button, so the reel's mouse holds click it whenever the cursor is on it | `RecordWatcher` grabs the area around the record (from the fish box: centred, 519 px above its middle at 1080p) on its own thread, finds the black disk, reads the marker and zone angles, fits the marker's angle against time and presses `record_breaker_key` `record_breaker_lead_ms` (input lag, 30) before it reaches the zone's centre - on the recordings the predicted press was within 1.4° of the centre (the CRIT window is ±5°). The marker stops where a press was judged, so with `record_breaker_learn_lead` the lag is corrected by half the error after every record (logged as `[Record Breaker] CRIT - marker stopped ...`); if the marker keeps turning 0.45 s after a press it presses once more and says so. The cursor never rests on the record: the park point (Auto or Custom) is moved sideways out of a square around it, and the cursor is checked each time a record pops up. The reel is found by shape (`find_record_breaker`, `record_breaker_shape_detection`): the bar is the widest run of salmon columns in the rows of the near-black track, the fish the thin grey line - found in every reel frame of three recordings, where loose colour matching also picks up the red splatter art around the bar |

## Noiseform YOLO model (`YOLO rods/Noiseform.pt`)

Noiseform's fish is a thick dark line and its bar is a dark outline, which the
colour styles can't separate, so the rod uses the **YOLO** track style (set per
rod; picking the rod on the Fish tab switches it). The model has five classes:
`icon` (fish), `bar`, and the zones `warn` / `grey` / `green`. It was trained
from three 1080p recordings with `tools/train_noiseform.py`, which labels frames
automatically (fish = the dark line poking out above and below the track,
bar = two thin outline lines a set width apart - the bar can shrink after a zone
event, so each frame takes the best fitting of the video's common widths and
short-bar frames are oversampled - zones = template matches),
skips anything ambiguous, and trains on fish-box-like strips with random
margins, so any fish box drawn around the bar works. To retrain with more
recordings (needs `pip install ultralytics`):

```bash
python tools/train_noiseform.py rec1.mp4 rec2.mp4 ... --epochs 60
# or fine-tune the current model (much faster):
python tools/train_noiseform.py rec1.mp4 ... --epochs 25 --weights "YOLO rods/Noiseform.pt"
```

It writes `noiseform_dataset/preview.jpg` (check the boxes) and copies the
best weights to `YOLO rods/Noiseform.pt`. YOLO needs the **full** build
(`build_exe.bat full`) or `ultralytics` installed; the Fish tab shows whether
the chosen model can run. Track style, YOLO model, confidence and gains are
all per rod now (`fish_track_style_<Rod>`, `fish_yolo_rod_<Rod>`, ...), and
models are loaded once per session instead of every fish - in the background
right after launch (and when the rod changes), so the first fish doesn't wait
for PyTorch; the log says `Ready: <model> loaded in Ns`.

## Overlays (`overlay.py`)

The three overlay switches on the Main tab (GUI Settings) draw indicators over
Roblox while the bot runs: a **status pill** (stage, hold/release, error,
counts), a **fishing overlay** (bar brackets, fish/bar/steering markers on a
rail under the bar, HOLD/RELEASE, plus Pinions note, Halibut "line hidden",
Stellarwave sign-aim and Noiseform zone/countdown markers) and a **perfect-cast gauge** (fill, predicted
fill, release threshold). The window is click-through and excluded from screen
capture so the bot never sees its own drawings; where capture exclusion isn't
supported only the status pill is shown.

### Recording the overlays in OBS

Capture exclusion hides the overlay from OBS too. Turn on **Recording Mirror**
(Main tab, GUI Settings) and the same indicators are also drawn on a solid
green window named `Hydra Recording Mirror`, kept *behind* every other window
so neither the bot nor OBS Display Capture ever sees it. In OBS:

1. Keep your Display Capture (or Game Capture) source for the game.
2. Add a **Window Capture** source above it, window `[python.exe / HydraGUI.exe]:
   Hydra Recording Mirror`, Capture Method **Windows 10 (1903 and up)** (the
   BitBlt method can't capture a covered window). Untick "Capture Cursor".
3. Right-click it → Filters → Effect Filters → **Color Key**, Key Color Type
   *Green* (or custom `#00FF00`), Similarity ~40-80, Smoothness ~10-30.
4. Make it the same size/position as the game source (Edit Transform → Fit to
   screen). On multi-monitor setups the mirror spans the whole virtual desktop,
   so crop it to the monitor Roblox is on.

The mirror window exists whenever the Recording Mirror switch is on (markers are
only drawn while the bot runs), so OBS can list it. If it's missing from the
Window Capture list: make sure the switch is on, close and reopen the source's
properties to refresh the list, and if you use `HydraGUI.exe` rebuild it after
updating the code. Roblox must cover the area the markers are drawn in
(fullscreen / maximized) - otherwise the green may show through on your desktop.
It never covers the game, so it can't affect detection.

## Reel control law (recovered)

```
error        = target_x - bar_center_x
bar_velocity = (bar_center_x - last_bar_x) / dt
damping      = 2.0 if (|error| shrinking and bar moving toward target) else 0.5
control      = clamp(kp*error + kd*bar_velocity*damping, -pd_clamp, +pd_clamp)
hold_mouse   = control > 0
```
with far-left → force release and far-right → force hold. Gains `kp/kd/pd_clamp`
and scan FPS are per-rod (`fish_kp_<Rod>` etc.).

That's the **Normal** control mode. **Steady** feathers the mouse with quick
taps (`fish.SteadyTapper`). **Smooth** (`fish.SmoothTapper`, the Noiseform
default) is built on the bar physics measured from recordings: a hold pushes
the bar much harder (~2500 px/s² at 1080p) than a release pulls it back
(~900), top speed ~700 px/s, walls bounce it back at ~half speed, and what the
bot sees is 60-150 ms old by the time its input lands. Steady's ±90 px weave
in the recordings is what a simulator with those numbers predicts for it.
Smooth

* fits the bar's speed over the last ~0.1 s (at least 4 detections),
* models the bar's answer to the mouse as `accel = A·duty + B` (duty = share
  of time held), starting from `fish_smooth_accel` / `fish_smooth_balance`
  (1700 / 26% hold) and tracked slowly by a Kalman filter while fishing -
  only while the tapping varies, since a steady duty can't tell push from
  pull and the fit would drift towards "the mouse does little",
* predicts the bar's position *now* from that old frame plus the push of the
  taps it made since (`fish_smooth_latency`, 0.12 s),
* steers with a critically damped spring that also matches the fish's speed -
  `accel = w²·error + 2ζw·(fish speed - bar speed)` (`fish_smooth_stiffness`
  w = 6, `fish_smooth_damping` ζ = 1) - so the bar settles on the fish
  instead of weaving around it, and doesn't trail a swimming fish (~50 px
  behind in a recording without the speed term),
* plays the duty out frame by frame on its own thread (`TapDriver`,
  sigma-delta at ~60 Hz), so slow detection doesn't make the taps coarse,
* taps at the balance point while the bar/fish isn't detected.

Simulated (3-7 frames of lag, 30-60 Hz detection), Steady -> Smooth:
measured physics 75 -> 17 px rms (fish in the bar 85% -> 100%), short bar
77 -> 17 px (59% -> 98%); onto a zone 350 px away it settles in <= 1.4 s.

YOLO on the CPU: PyTorch's worker threads spin between jobs, so a reel loop
running YOLO back to back kept ~7 cores busy for ~0.5 core of work - enough to
drop Roblox to a few FPS. `perception.py` makes them sleep (`OMP_WAIT_POLICY`,
`KMP_BLOCKTIME`) and caps them at `yolo_cpu_threads` (2): the same 4-5 ms per
detection for ~0.7 cores.

## Legal / ToS note

Game automation typically violates a game's Terms of Service and can get an
account banned. This reconstruction is for interoperability and understanding
of software in your possession. Use it responsibly and at your own risk.
