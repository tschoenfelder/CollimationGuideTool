# Installing and upgrading on a Raspberry Pi

Target environment: Raspberry Pi 5, Raspberry Pi OS (Debian 13 "Trixie",
64-bit), which ships Python 3.13 — matching this project's
`requires-python = ">=3.13"`. Commands below assume a normal desktop
install (not Lite) since both apps are PySide6 GUIs.

## Current status

`git clone` + `pip install -e .` already work today and give you
`astrotool_core`, `CollimationController`, `GuideController`, etc. for
scripting/testing. The `collimation-tool` / `guide-tool` desktop apps
themselves (Stage 7 of `PLAN.md`) aren't built yet, so the console
scripts and desktop menu entries described below aren't runnable yet —
this doc describes the target install once that stage lands, so it
won't need rewriting later. The directory/venv/upgrade mechanics are
already accurate today.

## One-time setup

### 1. System packages

Raspberry Pi OS's desktop image normally has everything PySide6 needs.
The one common gap:

```bash
sudo apt update
sudo apt install libxcb-cursor0
```

(If a Qt app fails to start with `Could not load the Qt platform
plugin "xcb"`, this package is what's missing.)

### 2. Clone the repository

```bash
mkdir -p ~/astro_sw
cd ~/astro_sw
git clone https://github.com/tschoenfelder/CollimationGuideTool.git
cd CollimationGuideTool
```

### 3. Create the virtual environment and install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

If you'll also be developing/testing on the Pi itself (not just running
the apps), install the dev extras instead:

```bash
pip install -e ".[dev]"
```

This pulls in the two runtime dependencies from their published sources
(`onstep-adapter` from a GitHub release wheel, `smarttscope-live-analysis`
from a tagged commit) — both need network access on first install.

The ToupTek SDK isn't pip-installable (no public wheel), so it needs one
extra step on each Pi:

```bash
bash scripts/setup_touptek_pi.sh
```

This copies the committed `resources/touptek/toupcam.py` plus a
`libtoupcam.so` into the venv's site-packages — see that script's header
for where it looks for `libtoupcam.so` (it's a large proprietary binary,
not committed to git) and how to point it at one if it can't find it
automatically. Until this step is done, the "Camera" dropdown in each
app's toolbar only ever offers "Demo camera (no hardware)" —
`touptek_adapter.list_devices()` returns an empty list whenever the SDK
can't be imported. Once it's set up, connected cameras appear in that
dropdown automatically (no config file needed to pick one); use "Connect"
to select and start streaming from one.

CollimationTool also has an "Auto exposure/gain" checkbox: while
streaming, it keeps the frame's brightest signal in the 50-70% ADU range
by adjusting exposure first, only raising gain above its 100 baseline if
exposure alone can't reach that band. Exposure is capped at a 2-second
live-view ceiling, not the camera's own (often much higher) hardware
maximum — a multi-second-per-frame exposure would defeat the point of a
*live* view, so gain takes over well before that.

CollimationTool shows two independent camera panels side by side — a
primary/collimation camera (left) and a guide camera (right) — so both
can be watched at once. Each has its own camera picker, Connect, exposure/
gain, auto-exposure, and collimation measurement; connecting a real
device on one side removes it from the other side's dropdown (a ToupTek
camera only allows one open connection at a time), though both sides can
independently use the demo camera. "Capture diagnostics" is shared
between the two panels, not duplicated.

The guide (right) panel draws a yellow rectangle showing where the main
camera's field of view falls within it. This needs the sibling
SmartTScope project's `~/.SmartTScope/config.toml` — read once at
startup as the master source for each optical train's plate scale (see
`[optical_trains.main]`/`[optical_trains.guide]`, `[telescopes]`); no
overlay is drawn if that file or the relevant train isn't found. Until
calibrated (see below), this rectangle is only centered and unrotated —
a placeholder derived purely from the config's plate scale, not a
measured alignment.

**Calibrate FOV**: click this button (with both streams running) to
replace that placeholder with a real, content-matched rectangle —
`TerrestrialRegistrar` (`astrotool_core.registration.terrestrial_registrar`)
locates the main camera's actual frame content within the guide frame,
allowing for rotation and a small scale correction around the config's
plate-scale ratio. Runs on a background thread so
the window stays responsive — a full search at real camera resolution
takes on the order of two real minutes (measured on the ATR585M/
GPCMOS02000KPA rig) — and reports a status message with the found
rotation/scale/score, or "no confident match" if it couldn't find one
(the previous overlay, if any, is left in place). A one-shot,
explicitly-triggered action — it does not re-run automatically per
frame, and reconnecting either camera clears a previous calibration (it
no longer matches the new frame content/size).

Color cameras (e.g. the GPCMOS02000KPA) now display their actual demosaiced
color in the live view, not the mono luma plane the collimation/donut
analysis uses internally — this was previously a bug ("guide cam is
color, but picture seems mono").

### 4. Configuration

Hardware/session configuration lives outside the repo at
`~/.CollimationGuideTool/config.toml`, so it survives the `git reset
--hard` upgrades below untouched:

```bash
mkdir -p ~/.CollimationGuideTool
# create/edit ~/.CollimationGuideTool/config.toml with your camera/mount settings
```

CollimationTool now reads and writes this file itself for one thing —
each panel's connected camera plus its exposure/gain/auto-exposure/cooling-target-temperature
state (`[cameras.main]`/`[cameras.guide]`) — saved automatically on every
change and restored on the next launch, on the assumption that a rig's
cameras stay on the same USB ports between sessions; a saved camera no
longer plugged in just falls back to the demo camera. A broader config
loader (mount settings, other session state) is still planned but not
yet implemented — see `PLAN.md` — and can add its own tables to this
same file alongside `[cameras.*]` without conflict.

For a camera with a TEC cooler (detected automatically from the SDK's own
model report — no camera list to maintain), the panel shows the current
sensor temperature and, only for that camera, a cooling on/off toggle and
a target-temperature spinner. Cooling never remembers "on" across a
restart or a reconnect — it always starts off and must be switched on
again explicitly each session — but the target temperature you last set
is remembered like exposure/gain.

#### OnStep connection (mount + focuser)

The tool reaches the OnStep controller **only through OnStepAdapter**
(>= 0.4.0), which itself talks INDI (AGENTS.md: for this deployment,
indiserver is the sole owner of the OnStep serial port, and OnStepAdapter
uses the INDI-backed transport, so IndiMonitor and other INDI clients keep
receiving mount/focuser properties while this app runs). The focuser, the
park/unpark control and Mount Align's axis moves all share that one
connection. Connection identity comes from `[indi]` in
`~/.CollimationGuideTool/config.toml`; the observer site comes from the
SAME `~/.SmartTScope/config.toml` this tool already reads elsewhere
(`[observer] lat/lon/height_m`) -- never re-invented here:

```toml
[indi]
host = "127.0.0.1"             # default
port = 7624                    # default
device = "LX200 OnStep"        # default -- must match indiserver's driver
home_motion_enabled = true     # false is the built-in default -- see below
tracking_authority_policy = "controller_managed"  # built-in default "strict" -- see below
focuser_max_position = 100000  # required for the focuser to move at all --
                                # read live from the controller's own FOCUS_MAX
                                # (indi_getprop -p 7624 'LX200 OnStep.FOCUS_MAX.*'),
                                # never guessed

[meridian]
# MUST be tuned per rig -- OnStepAdapter refuses to connect at all
# ("Configured flip/stop must be ordered below both firmware guards") if
# these aren't below the mount's own firmware guard. Read the real guard
# first: `indi_getprop -p 7624 'LX200 OnStep.Minutes Past Meridian.*'`
# (East/West, in minutes of time); the connect-time bound is
# min(East, West) / 4, in degrees. rasppi3's real guard measured only
# ~2.0 degrees (12/8 minutes) -- both values here must stay strictly below
# that. The tiny built-in defaults (0.5/0.75) exist only so an
# unconfigured install can connect at all; they are not a tuned safety
# margin for any specific rig.
flip_request_deg = 1.0         # example -- rasppi3's real, measured-safe value
tracking_stop_deg = 1.75       # example -- rasppi3's real, measured-safe value
flip_allowance_seconds = 120.0 # default
reserve_seconds = 30.0         # default
```

#### OnStep connection mode: mock, real device, real device + traffic sniffer

Which OnStep the tool talks to is a switch with three positions. In every
position the app still uses its ONE OnStepAdapter connection and the same
focuser/park/Mount Align shims; only the INDI endpoint that connection is
pointed at changes:

| Mode | What the app connects to |
| --- | --- |
| `mock` | OnStepAdapter's OnStepX mock (`onstep_mock`), started inside the app on a free loopback port. No hardware is touched; slews take real time, STOP works, UNPARK auto-tracks, SET HOME/SET PARK/SYNC are refused. |
| `real` | The indiserver from `[indi] host/port`, directly. |
| `real-sniffer` (**default**) | A transparent pass-through (`onstep_adapter.capture.CaptureProxy`) on a free loopback port in front of that same indiserver. It forwards every byte unchanged and never sends one of its own; both directions are recorded. |

Choose it on the command line (wins) or in `~/.CollimationGuideTool/config.toml`:

```bash
collimation-tool --onstep mock          # or: real, real-sniffer
```

```toml
[onstep]
mode = "real-sniffer"                   # default; "mock" | "real" | "real-sniffer"
# Where the sniffer records; {date} keeps one JSON Lines file per UTC day
# that every app start of that day appends to (default shown):
capture_path = "~/.CollimationGuideTool/onstep-traffic/capture-{date}.jsonl"
```

The window title names the active mode. An unknown `[onstep] mode` falls
back to the default with a log warning; an unknown `--onstep` value stops
with a usage message. The mock uses the same `[indi]`/`[meridian]` settings
as the rig (so it needs the same measured `[meridian]` values to connect),
the site from `[observer]`, and starts parked on every app start.

Read a capture with OnStepAdapter's tools:

```bash
.venv/bin/python -m onstep_adapter.tools.indi_capture summary ~/.CollimationGuideTool/onstep-traffic/capture-2026-11-08.jsonl
.venv/bin/python -m onstep_adapter.tools.indi_capture check   ~/.CollimationGuideTool/onstep-traffic/capture-2026-11-08.jsonl
.venv/bin/python -m onstep_mock.validate ~/.CollimationGuideTool/onstep-traffic/capture-2026-11-08.jsonl
```

**Capability boundary as of this OnStepAdapter build** (not a temporary
bug — each remaining item is an explicit safety gate pending its own
supervised test; tracking-enable and the axis-move floor, both originally
gaps here, were fixed upstream after
[OnStepAdapter#14](https://github.com/tschoenfelder/OnStepAdapter/issues/14)):

- **`home_motion_enabled` gates `park()`/`unpark()`/`go_home()` as one
  bundle, even though only `park()`/`go_home()` are real slews** —
  `unpark()` is a plain `TELESCOPE_PARK`/`UNPARK` +
  `TELESCOPE_TRACK_STATE`/`TRACK_OFF` switch flip, confirmed via status,
  and never requests HOME (`indi_home.py`'s own docstring: "never request
  HOME"). Real-field report (rasppi3): leaving this `false` (the built-in
  default) means Mount Align can never even unpark, since its first step
  is always an `unpark()` when starting from parked — this flag needs
  setting `true` for Mount Align to do anything at all, not just for
  park/go-home's genuine slews. There is no more manual "Confirm at home"
  step (0.3.5's operator button is gone) — home authority is now
  established automatically from live status.
- **`tracking_authority_policy` (OnStepAdapter >= 0.4.1)**: the default
  `"strict"` makes `enable_tracking()` require a completed HOME slew, a
  time/site sync and not-at-home -- none of which this app ever performs, so
  tracking could never start. `"controller_managed"` leaves those to the
  mount controller (only parked/slewing/at-limit/unsafe-meridian states are
  refused). Set it for any rig that needs tracking ON (star-mode
  calibration). 0.4.1 also lets `park()` run without a prior HOME and makes
  `unpark()`/stop confirmations accept a value that was already correct.
- **Tracking-enable works**: `enable_tracking()` sets tracking ON and
  verifies it, refusing from an unsafe/untrusted state (parked, at home,
  slewing, an unsafe meridian phase, ...) with its own reason. Fixed after
  originally always raising `NotImplementedError`.
- **No timed pulse; axis moves range 30″–36000″ (10°)**: Mount Align's
  RA/Dec motion goes through a finite, feedback-verified axis-degree move
  (a mini-GOTO, not a pulse), requiring tracking already OFF. Requests
  outside that range are refused with an explicit message, never silently
  rounded up. The floor was originally 720″ (which excluded most of this
  app's own calibration seeds) before OnStepAdapter#14 lowered it to 30″
  and switched to size-scaled arrival tolerances.
- **Guide pulses while tracking (OnStepAdapter >= 0.5.0, pinned since
  2026-10-07)**: `mount.guide_pulse(direction, ms)` uses INDI
  `TELESCOPE_TIMED_GUIDE_NS/WE`, 20–5000 ms in 500 ms chunks, tracking left
  ON. Only the fine-collimation star reacquisition in **Astronomical** mode
  with tracking ON uses it; Mount Align still uses the axis moves above
  (unchanged in 0.5.0). Each chunk must be followed by a fresh OnStep status
  whose `G` (guiding) flag has cleared within ~3 s; any refusal or failure
  after a chunk was sent makes OnStepAdapter stop the mount (ABORT +
  TRACK_OFF), and the app then says tracking is OFF. With an older
  OnStepAdapter the app refuses astronomical reacquisition up front
  ("needs OnStepAdapter ≥ 0.5.0"), sending nothing. The guide rate is the
  controller's own; the app measures the star's response per direction
  before correcting.

Mount Align on this connection: a requested move under 30″ is refused
outright (see above); one within range is issued directly as a finite
axis-degree move — there is no more "timed bootstrap → measure the rate →
install it" step, since the new primitive needs no rate at all.

`indi_lx200_OnStep` must be **running** in indiserver for the OnStep
controller (this reverses 0.3.5's deployment, which required it stopped so
OnStepAdapter could own the serial port exclusively). After upgrading
OnStepAdapter, update the Pi's venv:
`.venv/bin/pip install <release wheel URL from pyproject.toml>`.

**Upgrading the Pi to the pinned OnStepAdapter build** (0.7.29, OnStepAdapter#57: driver messages no longer pile up
and stall commands; 0.7.28, OnStepAdapter#56: connect waits for the driver's UTC time;
0.7.25, OnStepAdapter#53: close enough
needs no second move; 0.7.24, OnStepAdapter#52: no step ends
mid-coast; 0.7.23, OnStepAdapter#51: a 1° step in
~3 s; 0.7.22, OnStepAdapter#50: quicker small
steps, RA usable right after unpark; 0.7.21, OnStepAdapter#49: a move stopped at
an OnStep limit ends at once and may go back; 0.7.20, OnStepAdapter#48: fast driver polling
during a move, 0.5 % landing; 0.7.19, OnStepAdapter#47: Small steps land
in one pass; 0.7.18, OnStepAdapter#46: DEC moves never
run past the DEC bound; 0.7.17, OnStepAdapter#45: RA/Dec steps stop
on target from the live position; 0.7.16, OnStepAdapter#44: the app connects
the OnStep INDI device itself after an indiserver restart; 0.7.15, OnStepAdapter#43: coarse steps
stop at the target on an accelerating mount; 0.7.14, OnStepAdapter#41/#42: a short
status gap after a stop no longer aborts a move, and coarse steps use the fastest slew rates;
0.7.12, OnStepAdapter#40: the automatic
reconnect accepts a driver that reconnects by itself; 0.7.11, OnStepAdapter#28: guarded
astronomical/terrestrial mode arbitration -- inactive unless `[terrestrial] state_file` is set
in the OnStepAdapter config, which this app does not set; 0.6.14, OnStepAdapter#39: the app
reconnects the INDI driver automatically, and logs why, when OnStep stops answering; 0.6.13, #38: finite axis
moves drive only their own axis with OnStep's single-axis motion, never a goto; 0.6.12, #37, on top of
#36's merge of 0.6.11 with main: its wheel ships `onstep_mock` and
`onstep_adapter.capture`, which the connection modes above need; its
`park()`/axis moves return a stoppable `MotionHandle`, which this app waits
on; finite axis moves go up to 15 degrees (45 from 0.7.17), and a positive DEC-axis move
follows OnStep's mechanical jog direction, which lowers the published sky
DEC; a finite axis move holds the other axis's hour angle and turns tracking
off as soon as the slew is seen). From the CollimationGuideTool checkout on the Pi, with the app closed:

```bash
.venv/bin/pip install --force-reinstall --no-deps "git+https://github.com/tschoenfelder/OnStepAdapter.git@cc9dda7fbb7fc9548af2b4ad0086912228a09625"
.venv/bin/python -c "import onstep_adapter, onstep_mock, onstep_adapter.capture, onstep_adapter.indi_motion, onstep_adapter.indi_jog; print(onstep_adapter.__version__)"
# must print: 0.7.29   (an ImportError means the v0.6.11 tag build, 0.6.2 or 0.5.0 is still installed)
```

`--force-reinstall` makes pip replace whatever OnStepAdapter build is
installed: earlier pins reported the same version number as other builds
(the v0.6.11 tag build lacks the DEC-first rule and the hold-to-move jog), so
a plain `pip install` could keep a wrong one.

No config change is needed: the build reads the same `[indi]`/`[meridian]`
settings; `[onstep]` is optional (default `real-sniffer`). Rolling back =
install the v0.5.0 wheel
(`releases/download/v0.5.0/onstep_adapter-0.5.0-py3-none-any.whl`, sha256
`2420ba1c47b61a406022debfa690bd76b12810d4eecbd7c1ad58d66865014da4`) on a
checkout from before this pin.

#### Filter wheel (which optical train it serves, and its filter names)

CollimationGuideTool reads which optical train the shared electronic filter
wheel (EFW) currently serves, and each slot's filter name, from the SAME
`~/.SmartTScope/config.toml` SmartTScope itself uses (`[filter_wheel]`'s
`enabled`/`active_camera_role`, and `[filters]`) -- never a separate,
CollimationGuideTool-invented copy of the same facts. This is a plain file
read: SmartTScope does not need to be running for it to work.

Where that file isn't present (e.g. a CollimationGuideTool-only install),
the SAME two tables in `~/.CollimationGuideTool/config.toml` are read
instead, extended with the EFW's INDI connection identity (SmartTScope talks
to this wheel over its own native SDK, never INDI, so it has no equivalent):

```toml
[filter_wheel]
enabled = true
active_camera_role = "main"    # which optical train the selector appears on
device = "ToupTek EFW 2"       # optional override; default is the rig's known device
host = "127.0.0.1"             # optional; default (same indiserver as [indi])
port = 7624                    # optional

[filters]
luminance = 1
red       = 2
green     = 3
blue      = 4
ha        = 5
oiii      = 6
sii       = 7
```

**Overriding the slot names for this rig.** A non-empty `[filters]` table in
`~/.CollimationGuideTool/config.toml` replaces the shared SmartTScope names
AND beats the names the INDI driver itself reports (the driver's defaults
rarely match the physical wheel). `none = 8` names an empty slot that stays
selectable. rasppi3's wheel is Lum, Red, Green, Blue, SII, Ha, OIII, empty:

```toml
[filters]
luminance = 1
red       = 2
green     = 3
blue      = 4
sii       = 5
ha        = 6
oiii      = 7
none      = 8
```

If neither file has a `[filter_wheel]` table at all, CollimationGuideTool
falls back to this rig's own known-good state (`ToupTek EFW 2`, Main's
optical train, the 7 filters above). The slot selector only appears on a
real camera panel (Main/Guide) whose name matches `active_camera_role`; a
role naming anything else (e.g. a not-yet-implemented OAG panel) shows no
selector anywhere and logs a warning, rather than crashing or attaching to
the wrong panel. Noticing a changed `active_camera_role` requires restarting
the app, same as every other config this project reads at startup.

### Diagnostics

Both apps write local diagnostic bundles to
`~/.CollimationGuideTool/diagnostics/<uuid>/` — automatically on an
unhandled exception, or on demand via the **Capture diagnostics** button
in each toolbar. Nothing is uploaded; bundles older than 7 days (or
beyond the most recent 20) are pruned automatically. Reference the UUID
shown in the app or the logs when filing a bug report — see
CONTRIBUTING.md's "Diagnostic capture" section for the bundle format and
how to locate one locally.

### 5. Desktop menu entries

Once Stage 7 ships the two console scripts, add a `.desktop` launcher
for each so they show up as separate Pi menu entries, per the
architecture doc's "two menu entries, one shared core" design:

```bash
mkdir -p ~/.local/share/applications

cat > ~/.local/share/applications/collimation-tool.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=CollimationTool
Exec=/home/astro/astro_sw/CollimationGuideTool/.venv/bin/collimation-tool
Terminal=false
Categories=Science;
EOF

cat > ~/.local/share/applications/guide-tool.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=GuideTool
Exec=/home/astro/astro_sw/CollimationGuideTool/.venv/bin/guide-tool
Terminal=false
Categories=Science;
EOF
```

Adjust the `Exec` path if you didn't use `~/astro_sw/CollimationGuideTool`
or a different Pi user than `astro`.

## Upgrading

Both apps run directly from the cloned working tree via the editable
install, so an upgrade is just: update the code, and only reinstall if
dependencies changed.

```bash
cd ~/astro_sw/CollimationGuideTool
git fetch origin
git reset --hard origin/main   # or a specific release tag, e.g. origin/v0.1.0
source .venv/bin/activate
pip install -e .               # re-run only if pyproject.toml changed
```

`~/.CollimationGuideTool/config.toml` lives outside the repo and is
untouched by `git reset --hard`. Close and relaunch the apps from the
Pi menu (or `.venv/bin/collimation-tool` / `.venv/bin/guide-tool` from a
terminal) after upgrading — there is no background service to restart.

### Config migration notes

**Focuser approach (2026-12-02).** The last move of every Auto Focus run goes from higher to
lower focuser positions (the focuser has hysteresis): it first goes `backlash_steps` above the
target, then down onto it. `backlash_steps` is optional under `[autofocus]` (default 100, `0`
turns the extra move off); a missing or malformed value gives the default.

**RA/Dec steps are fixed angles: 1, 5 and 20 degrees (2026-11-18).** On a mount with
angular moves (Terrestrial mode) the RA/Dec buttons turn the RA or Dec AXIS by Small 1°,
Medium 5° and Large 20° at any Dec (2026-11-18, diag fd84c75f; `nudge_small_deg`, `nudge_medium_deg`, `nudge_large_deg` under `[mount_alignment]`),
whatever the camera optics or calibration, and not limited by `max_nudge_arcsec`. Each step is
one move (OnStepAdapter 0.7.17: up to 45°; it stops on target from the live position, so a 20°
step takes ~7 s of motion and starts ~0.4 s after the click). Set
`nudge_fixed_angles = false` to get the frame-relative sizes described below back. Guide-pulse
nudges (Astronomical mode) are unchanged.

**Move size now sizes the RA/Dec buttons too (field report b977fe85).** The
Small / Medium / Large selector in Mount Align used to size only the
screen-move pad. It now also sizes the RA+/RA-/Dec+/Dec- nudges, as a fraction
of the clicked camera's frame width: Large is `nudge_target_fraction` (default
0.5, the half-window nudge every click made before), Medium is
`nudge_medium_fraction` (default 0.25) and Small is `nudge_small_fraction`
(default 0.10). Without camera optics the fixed 722″ nudge is Large and scales
the same way (361″, 144″). Large is now the selector's default. RA moves are
sized on the sky: the RA axis turns by that angle / cos(Dec), so an RA nudge
moves the image as far as a Dec nudge of the same size. No config change is
needed; the two new keys are optional under `[mount_alignment]`.

**Removed `[mount_alignment]` keys (S6.8d).** Mount Align no longer has a
timed move (the OnStep adapter never had one; Mount Align moves by angle in
Terrestrial mode and with guide pulses in Astronomical mode). These keys are
therefore no longer read:

| Removed key | What replaces it |
|---|---|
| `pulse_ms` | nothing to set — without camera optics a calibration's first move is a fixed 1000 ms equivalent (120″ angular, 1000 guide-ms) and an uncalibrated nudge a fixed 722″, the same sizes the old defaults gave |
| `rate_preset` | nothing — no move runs at an OnStep slew-rate preset |
| `calibration_rate_preset` | nothing — `calibration_center_rate_x` (angular) and `guide_rate_seed_x` (guide pulses) seed the first calibration move |
| `max_nudge_pulse_ms` | `max_nudge_arcsec` — the safety cap of one nudge / screen-move step, as an angle (default 2165.904″, the cap the old defaults `max_nudge_pulse_ms = 3000` at preset `"7"` gave) |

An existing `config.toml` that still contains them keeps loading: each
removed key is ignored with one warning in the log naming it
(`[mount_alignment] <key> is no longer used ... -- ignored`). Delete the
lines to silence the warning. Only if you had changed `max_nudge_pulse_ms`
from its default: set `max_nudge_arcsec` instead -- old ms × (your old `rate_preset`'s
multiple of sidereal) × 15.041 / 1000, i.e. old ms × 48 × 15.041 / 1000 for the default
preset `"7"`. A changed `pulse_ms` or `rate_preset` has no replacement: the fixed sizes above
apply.

Before pushing a release from a dev machine, run the full release gate
(`scripts/check.sh --release` — see `CONTRIBUTING.md`) so the version
you're about to have the Pi pull has passed the acceptance-regression
suite, not just the fast per-change checks.
