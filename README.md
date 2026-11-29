# Project L, predecessor of M

A lagless, self-learning, beat- and drop-synced festival VJ visualizer built on top of `projectM-4` (`SDL2` + `OpenGL 3.3`), Windows WASAPI loopback audio, and the **9,727 Cream of the Crop** MilkDrop presets.

## Highlights

- **Lagless Multi-Process Dual-Deck Engine** (`beatsync/deck_worker.py`, `beatsync/dual_deck_host.py`): Deck A and Deck B compile and render presets in isolated background processes via double-buffered shared memory so shader compilation never stutters the display loop.
- **GPU Stage VJ Compositor** (`beatsync/stage_vj.py`): Real-time OpenGL 3.3 shader adding beat-synced zoom in/out, expanding radial Drop Shockwave rings, 4/6/8-fold kaleidoscope symmetry, RGB prism splits, neon trail feedback, and live dual-deck blending (`screen`, `prism_diff`, `beat_pulse`, `radial_mix`, `kaleido_fusion`).
- **3-Way In-Memory Preset Fusion** (`beatsync/preset_blender.py`): Combines Base Preset A + Accent Wave/Shape Preset B + Spatial Mutation C + BPM-locked equations in RAM for virtually infinite, non-repeating mixes.
- **Wide-Range Beat, Tempo & Drop Detection** (`beatsync/audio_analyzer.py`): Tracks `48–205 BPM`, independent sub-bass drop onsets, buildups, breakdowns, and song/tempo changes across VLC, Spotify, YouTube, and any Windows audio source.
- **Self-Learning VJ Brain + Local Ollama** (`beatsync/vj_learner.py`, `beatsync/ollama_vj.py`): Online logistic SGD drop calibration + contextual mix bandit + async local Ollama creative recipe advisor.
- **Windows System Tray & Control Panel** (`beatsync_tray.py`): One-click tray widget with **Psychedelic** default mode, auto-open on music playback, manual-close lockout, and optional Windows startup.

## Quick Start (Windows)

1. Ensure Python 3.10+ is installed (`numpy`, `pywin32`, `psutil`, `Pillow`).
2. Double-click `start_tray.bat` (or run `python beat_sync_visualizer.py`).
3. Play music in VLC, Spotify, or your browser.
