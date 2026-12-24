# Custom Fisch Bot

A fishing macro for the Roblox game *Fisch*. It reads the screen and sends
mouse and keyboard input to cast, shake and reel automatically. It has a
desktop GUI, per-rod tuning, support for special rods (Noiseform, Record
Breaker, Stellarwave, and others), and optional Discord webhook notifications.

The bot lives in the **[`hydra_bot/`](hydra_bot/)** folder.

## Quick start (Windows)

```bat
git clone https://github.com/platnguyen/Custom-Fisch-Bot.git
cd Custom-Fisch-Bot\hydra_bot
python -m pip install -r requirements.txt
python run_gui.py
```

You need Windows 10 or 11 and Python 3.13 or 3.14 (with "Add python.exe to
PATH" ticked during install).

Before your first run, redraw the detection areas and set your hotbar slots in
the GUI. **[hydra_bot/README.md](hydra_bot/README.md#getting-started-new-users)**
walks through the full setup, hotkeys and troubleshooting.

## Disclaimer

Game automation typically violates a game's Terms of Service and can get your
account banned. Use it at your own risk.
