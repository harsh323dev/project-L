# Project L, predecessor of M

A lagless, self-learning, beat- and drop-synced festival VJ visualizer built on top of `projectM-4` (`SDL2` + `OpenGL 3.3`), Windows WASAPI loopback audio, and the **9,727 Cream of the Crop** MilkDrop presets.

---

## Highlights

- **Lagless Multi-Process Dual-Deck Engine** (`beatsync/deck_worker.py`, `beatsync/dual_deck_host.py`): Deck A (`60 FPS`) and Deck B (`30 FPS` standby) compile and render `.milk` presets in isolated background processes via double-buffered shared memory and **Async Dual-PBO (`GL_PIXEL_PACK_BUFFER`)** readback, eliminating shader-compile stutters from the display loop.
- **GPU Stage VJ Compositor** (`beatsync/stage_vj.py`): Real-time OpenGL 3.3 shader adding beat-synced zoom in/out, expanding radial Drop Shockwave rings, 4/6/8/12-fold kaleidoscope symmetry, RGB prism splits, neon trail feedback, and live dual-deck blending (`screen`, `prism_diff`, `beat_pulse`, `radial_mix`, `kaleido_fusion`).
- **3-Way In-Memory Preset Fusion** (`beatsync/preset_blender.py`): Combines Base Preset A + Accent Wave/Shape Preset B + Spatial Mutation C + BPM-locked equations in RAM for virtually infinite, non-repeating mixes.
- **Wide-Range Beat, Tempo & Drop Detection** (`beatsync/audio_analyzer.py`): Tracks `48–205 BPM`, independent sub-bass drop onsets, buildups, breakdowns, and song/tempo changes across VLC, Spotify, YouTube, browsers, and any Windows audio source.
- **Self-Learning VJ Brain + Local Ollama** (`beatsync/vj_learner.py`, `beatsync/ollama_vj.py`):
  - **Online Drop Calibration**: Learns from sustained sub-bass drops, false spikes, and manual `D` key presses (`vj_brain.npz`).
  - **Contextual Mix Bandit + FPS Lag Avoidance**: Scores transitions on energy synergy, user likes (`L`) / early skips (`Space`), and per-preset worker FPS (`vj_memory.json`)—automatically down-weighting heavy low-FPS presets over time.
  - **Async Ollama Advisor**: Queries a local Ollama model (`http://127.0.0.1:11434`) in a background thread on track changes (~45s cooldown) for creative preset-category & blend recipes (`vj_knowledge.json`).
- **Evolving AI Learning Mandala** (`beatsync/stage_vj.py`, `beatsync/vj_learner.py`): A procedural GLSL sacred-geometry overlay that evolves through 5 stages (`Seed` → `Awakening` → `Harmonic` → `Synaesthesia` → `Transcendent`) as the brain and Ollama gain experience.
- **Windows System Tray & Control Panel** (`beatsync_tray.py`): One-click tray widget defaulting to **Psychedelic** mode with auto-open on music playback, manual-close lockout, and optional Windows startup.

---

## Requirements

- **OS**: Windows 10 or Windows 11 (64-bit) — uses Windows WASAPI loopback audio and bundled 64-bit `projectM-4.dll` / `SDL2.dll` / `glew32.dll`.
- **GPU**: OpenGL 3.3+ compatible graphics driver.
- **Python**: **Python 3.10+** (64-bit, matching the bundled 64-bit DLLs, with standard-library `tkinter` included).
- **Python Packages**:
  - `numpy`
  - `pywin32`
  - `psutil`
  - `Pillow`
- **Optional (Local AI Recipes)**: [Ollama](https://ollama.com/) running locally on port `11434` with a compact model such as `qwen2.5:1.5b`, `gemma3:1b`, or a `3b` model. *(The visualizer and self-learning brain run completely fine without Ollama.)*

---

## Setup & Installation (Run on Your Own PC)

1. **Clone the repository**
   ```bash
   git clone https://github.com/harsh323dev/project-L.git
   cd project-L
   ```

2. **Install Python dependencies**
   ```bash
   pip install numpy pywin32 psutil Pillow
   ```

3. **(Optional) Enable local Ollama VJ Advisor**
   - Install and start [Ollama](https://ollama.com/).
   - Pull a fast local model, for example:
     ```bash
     ollama pull qwen2.5:1.5b
     ```

4. **Launch Project L**
   - **Recommended (System Tray + Control Panel)**: Double-click **`start_tray.bat`** or **`ProjectM BeatSync.lnk`**, or run:
     ```bash
     pythonw beatsync_tray.py
     ```
   - **Direct Visualizer Window (without tray)**: Double-click **`start_beat_sync.bat`**, or run:
     ```bash
     python beat_sync_visualizer.py
     ```
     *(Add `--fullscreen` to open directly in fullscreen.)*

5. **Play Music**
   - Start music in **VLC, Spotify, YouTube, Chrome/Edge, or any Windows audio app**—BeatSync captures system audio automatically via WASAPI loopback.

---

## Shortcut Buttons & Controls

### Keyboard Shortcuts (Inside Visualizer Window)

| Key | Action |
| :--- | :--- |
| `Space` or `Right Arrow` | Force smooth transition to next preset mix *(within 7s also teaches the AI brain you skipped early)* |
| `Left Arrow` | Return to previous preset |
| `D` | Trigger manual **Beat Drop** shockwave + hard cut, and train the online drop detector |
| `L` | **Lock / Unlock** current preset *(locking teaches the AI brain you liked this mix)* |
| `1` – `5` | Switch Visual Mode (`1` Psychedelic, `2` Auto, `3` Party, `4` Chill, `5` All) |
| `Up` / `Down` | Increase / decrease Beat & Drop Sensitivity (`±0.15x`) |
| `V` | Toggle **Stage VJ Camera FX** (Beat Zoom / Shockwave / Kaleidoscope) |
| `M` | Toggle **AI Learning Mandala** overlay |
| `F`, `F11`, or `Alt+Enter` | Toggle Fullscreen |
| `H` | Toggle console telemetry meter *(when launched from a terminal)* |
| `Esc` or `Q` | Close visualizer window *(manual close prevents auto-reopen until you reopen it)* |

### Mouse Controls (Inside Visualizer Window)

| Mouse Action | Effect |
| :--- | :--- |
| `Left-Click` | Trigger interactive MilkDrop shader wave ripple at cursor |
| `Double-Click` | Toggle Fullscreen |
| `Right-Click` | Cycle Visual Mode live (`Psychedelic → Auto → Party → Chill → All`) |

### System Tray & Control Panel (`beatsync_tray.py`)

- **Tray Icon**:
  - **Left-Click**: Show / hide the Beat-Sync Control Panel.
  - **Right-Click**: Open quick menu (Open/Close Visualizer, Fullscreen, Visual Mode, Windows Startup, Desktop Shortcut, Exit).
- **Control Panel Buttons & Toggles**:
  - **Open Visualizer** / **Fullscreen**: Launch or close the visualizer window (windowed or fullscreen).
  - **Visual Mode (`Psychedelic`, `Auto`, `Party`, `Chill`, `All`)**: Select preset curation style (`Psychedelic` is default).
  - **Beat & Drop Sensitivity Slider (`0.50x` – `2.30x`)**: Adjust live beat/drop trigger threshold.
  - **Auto-Open When Music Plays**: Automatically opens the visualizer when Windows audio starts.
  - **Auto-Hide When Music Stops (25s)**: Returns to tray after 25 seconds of silence.
  - **Beat-Drop Hard Cuts**: Enable explosive hard cuts on detected drops.
  - **Stage VJ Camera FX**: Enable/disable beat zoom, drop shockwaves, prism splits, and trails.
  - **Live Dual-Deck Preset Blending**: Enable/disable 2-deck + 3-way infinite preset fusion.
  - **AI Learning Mandala**: Show/hide the evolving mandala overlay and view live stage (`Seed` → `Transcendent`), drop/mix counts, and Ollama status.
  - **Always Open in Fullscreen** / **Run in Tray on Windows Startup**: Persistence preferences.
  - **Train Ollama**: Manually trigger a background Ollama recipe generation for the current track.
  - **Desktop Shortcut** / **Hide to Tray** / **Exit App**: Create a `.lnk` on your Desktop, minimize panel to tray, or shut down completely.
