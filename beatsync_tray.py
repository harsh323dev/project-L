"""Windows System Tray + Floating Control Widget for ProjectM Beat-Sync Visualizer.

Monitors laptop audio passively across all apps (VLC, Spotify, Chrome, etc.),
auto-launches the beat- and drop-synced visualizer when music plays, and gives
both a reliable Windows tray menu and a compact dark-themed control widget.
"""

from __future__ import annotations

import ctypes
import pathlib
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import traceback
import numpy as np
import win32api
import win32con
import win32gui

from beatsync.media_monitor import (
    BeatSyncConfig,
    MediaTrackMonitor,
    create_tray_shortcut,
    ensure_app_icon,
    get_desktop_shortcut_path,
    get_startup_shortcut_path,
    is_startup_enabled,
)
from beatsync.ollama_vj import OllamaVJAdvisor
from beatsync.preset_director import MOODS
from beatsync.vj_learner import SelfLearningVJBrain
from beatsync.wasapi_loopback import WasapiLoopbackCapture


_WM_TRAYICON = win32con.WM_USER + 20
_WM_SHOW_PANEL = win32con.WM_USER + 21
_TRAY_CLASS = "ProjectMBeatSyncTrayClass"

_SENS_OPTIONS = [("Low (0.8x)", 0.8), ("Normal (1.15x)", 1.15), ("High (1.5x)", 1.5), ("Ultra (1.9x)", 1.9)]
_MOOD_LABELS = {
    "psychedelic": "Psychedelic",
    "auto": "Auto Dynamic",
    "party": "Party / Drops",
    "chill": "Chill / Liquid",
    "all": "All Presets",
}

_ID_SHOW_PANEL = 1000
_ID_TOGGLE_VIZ = 1001
_ID_OPEN_FULLSCREEN = 1002
_ID_AUTO_LAUNCH = 1003
_ID_AUTO_HIDE = 1004
_ID_START_FS = 1005
_ID_HARD_CUTS = 1006
_ID_STAGE_VJ = 1010
_ID_WIN_STARTUP = 1007
_ID_DESKTOP_SC = 1008
_ID_REBUILD_IDX = 1009
_ID_EXIT = 1099
_ID_MOOD_BASE = 1100
_ID_SENS_BASE = 1200


class BeatSyncTrayApp:
    """Combined system tray icon + compact Tkinter control panel."""

    def __init__(self, root_dir: pathlib.Path, start_minimized: bool = False) -> None:
        self.root_dir = root_dir.resolve()
        self.cfg_path = self.root_dir / "beatsync_config.json"
        self.cfg = BeatSyncConfig.load(self.cfg_path)
        self.icon_path = ensure_app_icon(self.root_dir / "beatsync" / "app_icon.ico")

        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._manually_closed: bool = False
        self._last_launch_was_auto: bool = False
        self._now_playing: str = "Listening for music (VLC, Spotify, YouTube...)"
        self._last_cfg_mtime: float = self.cfg_path.stat().st_mtime if self.cfg_path.exists() else 0.0

        self._taskbar_msg = win32gui.RegisterWindowMessage("TaskbarCreated")
        self.hwnd = self._create_hidden_window()
        self._hicon = self._load_icon()
        self._add_tray_icon()

        self._media_monitor = MediaTrackMonitor(poll_interval=1.5)
        self._brain = SelfLearningVJBrain(self.root_dir)
        self._ollama = OllamaVJAdvisor(self.root_dir)
        threading.Thread(target=lambda: self._ollama.probe_model(try_start=False), daemon=True).start()
        self._tk = self._build_panel(start_minimized=start_minimized)
        self._watcher_thread = threading.Thread(target=self._audio_watcher_loop, name="TrayAudioWatcher", daemon=True)
        self._watcher_thread.start()

    # ------------------------------------------------------------------ Win32 Tray
    def _create_hidden_window(self) -> int:
        wc = win32gui.WNDCLASS()
        wc.hInstance = win32api.GetModuleHandle(None)
        wc.lpszClassName = _TRAY_CLASS
        wc.lpfnWndProc = self._wnd_proc
        try:
            win32gui.RegisterClass(wc)
        except win32gui.error:
            pass
        return win32gui.CreateWindow(
            wc.lpszClassName,
            "ProjectM BeatSync Tray",
            0, 0, 0, 0, 0, 0, 0,
            wc.hInstance,
            None,
        )

    def _load_icon(self) -> int:
        try:
            return win32gui.LoadImage(
                0,
                str(self.icon_path),
                win32con.IMAGE_ICON,
                0,
                0,
                win32con.LR_LOADFROMFILE | win32con.LR_DEFAULTSIZE,
            )
        except Exception:
            return win32gui.LoadIcon(0, win32con.IDI_APPLICATION)

    def _tooltip_text(self) -> str:
        status = "Active" if self._is_viz_running() else ("Listening" if self.cfg.auto_launch_on_music else "Paused")
        return f"ProjectM Beat-Sync ({status} | {self.cfg.mood.title()})"[:127]

    def _add_tray_icon(self) -> bool:
        flags = win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP
        nid = (self.hwnd, 0, flags, _WM_TRAYICON, self._hicon, self._tooltip_text())
        for _ in range(5):
            try:
                win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, nid)
                return True
            except Exception:
                time.sleep(0.2)
        return False

    def _update_tooltip(self) -> None:
        try:
            nid = (self.hwnd, 0, win32gui.NIF_TIP, _WM_TRAYICON, self._hicon, self._tooltip_text())
            win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, nid)
        except Exception:
            pass

    def _remove_tray_icon(self) -> None:
        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (self.hwnd, 0))
        except Exception:
            pass

    # ------------------------------------------------------------------ Control Panel UI
    def _build_panel(self, start_minimized: bool) -> tk.Tk:
        root = tk.Tk()
        root.title("ProjectM Beat-Sync")
        root.configure(bg="#111322")
        root.resizable(False, False)
        try:
            root.iconbitmap(str(self.icon_path))
        except Exception:
            pass

        # Closing window minimizes to tray instead of killing background music watcher
        root.protocol("WM_DELETE_WINDOW", self.hide_panel)

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.Horizontal.TScale", background="#111322", troughcolor="#252945")

        pad = {"padx": 14}
        header = tk.Frame(root, bg="#111322")
        header.pack(fill="x", pady=(12, 6), **pad)
        tk.Label(
            header,
            text="ProjectM Beat-Sync",
            fg="#00E1FF",
            bg="#111322",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")
        self._status_lbl = tk.Label(
            header,
            text="LISTENING",
            fg="#8F9BFF",
            bg="#1C2038",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        self._status_lbl.pack(side="right")

        self._track_lbl = tk.Label(
            root,
            text=self._now_playing,
            fg="#B7BCD8",
            bg="#181B30",
            font=("Segoe UI", 9),
            anchor="w",
            padx=10,
            pady=6,
            width=44,
        )
        self._track_lbl.pack(fill="x", pady=(0, 10), **pad)

        # Primary launch buttons
        btn_row = tk.Frame(root, bg="#111322")
        btn_row.pack(fill="x", pady=(0, 10), **pad)
        self._open_btn = tk.Button(
            btn_row,
            text="Open Visualizer",
            command=self._toggle_viz_clicked,
            bg="#6B3EFF",
            fg="#FFFFFF",
            activebackground="#8059FF",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self._open_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        tk.Button(
            btn_row,
            text="Fullscreen",
            command=lambda: self.launch_visualizer(force_fullscreen=True, auto_triggered=False),
            bg="#1F2442",
            fg="#00E1FF",
            activebackground="#2C335C",
            activeforeground="#00E1FF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=7,
            cursor="hand2",
        ).pack(side="right")

        # Visual Modes
        tk.Label(
            root,
            text="Visual Mode",
            fg="#8F96B8",
            bg="#111322",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(2, 4), **pad)

        mood_frame = tk.Frame(root, bg="#111322")
        mood_frame.pack(fill="x", pady=(0, 10), **pad)
        self._mood_buttons: dict[str, tk.Button] = {}
        for idx, mood_key in enumerate(MOODS):
            b = tk.Button(
                mood_frame,
                text=_MOOD_LABELS[mood_key],
                command=lambda m=mood_key: self._set_mood(m),
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=5,
                cursor="hand2",
            )
            b.grid(row=idx // 3, column=idx % 3, sticky="ew", padx=2, pady=2)
            mood_frame.columnconfigure(idx % 3, weight=1)
            self._mood_buttons[mood_key] = b

        # Sensitivity slider
        sens_row = tk.Frame(root, bg="#111322")
        sens_row.pack(fill="x", pady=(0, 8), **pad)
        self._sens_lbl = tk.Label(
            sens_row,
            text=f"Beat & Drop Sensitivity: {self.cfg.sensitivity:.2f}x",
            fg="#C8CCE6",
            bg="#111322",
            font=("Segoe UI", 9),
        )
        self._sens_lbl.pack(anchor="w")
        self._sens_var = tk.DoubleVar(value=self.cfg.sensitivity)
        tk.Scale(
            sens_row,
            from_=0.5,
            to=2.3,
            resolution=0.05,
            orient="horizontal",
            showvalue=False,
            variable=self._sens_var,
            bg="#111322",
            fg="#00E1FF",
            troughcolor="#252945",
            activebackground="#00E1FF",
            highlightthickness=0,
            bd=0,
            command=self._on_sens_slider,
        ).pack(fill="x", pady=(3, 0))

        # Toggles
        toggles = tk.Frame(root, bg="#181B30", padx=10, pady=8)
        toggles.pack(fill="x", pady=(2, 10), **pad)

        self._var_auto_launch = tk.BooleanVar(value=self.cfg.auto_launch_on_music)
        self._var_auto_hide = tk.BooleanVar(value=self.cfg.auto_hide_on_silence)
        self._var_hard_cuts = tk.BooleanVar(value=self.cfg.hard_cuts_enabled)
        self._var_stage_vj = tk.BooleanVar(value=self.cfg.stage_vj_enabled)
        self._var_dual_mix = tk.BooleanVar(value=self.cfg.dual_mix_enabled)
        self._var_mandala = tk.BooleanVar(value=self.cfg.mandala_enabled)
        self._var_start_fs = tk.BooleanVar(value=self.cfg.start_fullscreen)
        self._var_win_startup = tk.BooleanVar(value=is_startup_enabled())

        for text, var, cmd in [
            ("Auto-Open When Music Plays (VLC / Spotify / Web)", self._var_auto_launch, self._save_toggles),
            ("Auto-Hide When Music Stops (25s)", self._var_auto_hide, self._save_toggles),
            ("Beat-Drop Hard Cuts", self._var_hard_cuts, self._save_toggles),
            ("Stage VJ Camera FX (Beat Zoom / Shockwave / Kaleido)", self._var_stage_vj, self._save_toggles),
            ("Live Dual-Deck Preset Blending (Infinite Mix)", self._var_dual_mix, self._save_toggles),
            ("AI Learning Mandala (Evolves With Brain & Ollama)", self._var_mandala, self._save_toggles),
            ("Always Open in Fullscreen", self._var_start_fs, self._save_toggles),
            ("Run in Tray on Windows Startup", self._var_win_startup, self._toggle_startup_var),
        ]:
            tk.Checkbutton(
                toggles,
                text=text,
                variable=var,
                command=cmd,
                bg="#181B30",
                fg="#DCE0F5",
                selectcolor="#2A2F52",
                activebackground="#181B30",
                activeforeground="#FFFFFF",
                font=("Segoe UI", 9),
                anchor="w",
                bd=0,
                highlightthickness=0,
            ).pack(fill="x", pady=1)

        # Self-Learning Brain & Ollama Status Card
        brain_card = tk.Frame(root, bg="#15192B", padx=10, pady=6)
        brain_card.pack(fill="x", pady=(0, 8), **pad)
        self._brain_lbl = tk.Label(
            brain_card,
            text="VJ Brain: initializing...",
            fg="#7FE7FF",
            bg="#15192B",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self._brain_lbl.pack(side="left", fill="x", expand=True)
        tk.Button(
            brain_card,
            text="Train Ollama",
            command=self._trigger_ollama_train,
            bg="#232B4D",
            fg="#00E1FF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=2,
            cursor="hand2",
        ).pack(side="right")

        # Footer buttons
        footer = tk.Frame(root, bg="#111322")
        footer.pack(fill="x", pady=(0, 12), **pad)
        tk.Button(
            footer,
            text="Desktop Shortcut",
            command=lambda: create_tray_shortcut(get_desktop_shortcut_path(), self.root_dir, self.icon_path),
            bg="#1F2442",
            fg="#C8CCE6",
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=4,
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            footer,
            text="Hide to Tray",
            command=self.hide_panel,
            bg="#1F2442",
            fg="#C8CCE6",
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(6, 0))
        tk.Button(
            footer,
            text="Exit App",
            command=self.shutdown,
            bg="#3A1D2E",
            fg="#FF7A9E",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        self._refresh_panel_state()
        if start_minimized:
            root.withdraw()
        else:
            root.update_idletasks()
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            w = root.winfo_width()
            h = root.winfo_height()
            root.geometry(f"+{max(20, sw - w - 28)}+{max(20, sh - h - 72)}")
        return root

    def _refresh_panel_state(self) -> None:
        running = self._is_viz_running()
        self._open_btn.config(
            text="Hide / Close Visualizer" if running else "Open Visualizer",
            bg="#2B3259" if running else "#6B3EFF",
        )
        if running:
            self._status_lbl.config(text="VISUALIZER ON", fg="#00FFB2", bg="#14352E")
        elif self._manually_closed:
            self._status_lbl.config(text="CLOSED (MANUAL)", fg="#FFB347", bg="#2E2418")
        elif self.cfg.auto_launch_on_music:
            self._status_lbl.config(text="LISTENING", fg="#00E1FF", bg="#17283E")
        else:
            self._status_lbl.config(text="MANUAL", fg="#A8AECC", bg="#1C2038")

        for k, btn in self._mood_buttons.items():
            if k == self.cfg.mood:
                btn.config(bg="#00C8FF", fg="#0C0E1A")
            else:
                btn.config(bg="#1E223C", fg="#C4C9E5")

        self._sens_lbl.config(text=f"Beat & Drop Sensitivity: {self.cfg.sensitivity:.2f}x")
        self._sens_var.set(self.cfg.sensitivity)
        self._var_auto_launch.set(self.cfg.auto_launch_on_music)
        self._var_auto_hide.set(self.cfg.auto_hide_on_silence)
        self._var_hard_cuts.set(self.cfg.hard_cuts_enabled)
        self._var_stage_vj.set(self.cfg.stage_vj_enabled)
        self._var_dual_mix.set(self.cfg.dual_mix_enabled)
        self._var_mandala.set(self.cfg.mandala_enabled)
        self._var_start_fs.set(self.cfg.start_fullscreen)
        self._var_win_startup.set(is_startup_enabled())
        self._track_lbl.config(text=self._now_playing[:52])
        self._brain._load()
        ol_tag = self._ollama.model_name if self._ollama.available else "standby"
        b_lvl, b_stage = self._brain.learning_progress(len(self._ollama.recipes_by_signature))
        self._brain_lbl.config(
            text=(
                f"Mandala: {b_stage} ({b_lvl*100:.0f}%) | {self._brain.drop_updates} drops | "
                f"{self._brain.mix_updates} mixes | Ollama: {ol_tag}"
            )[:68]
        )

    def show_panel(self) -> None:
        self._tk.deiconify()
        self._tk.lift()
        try:
            self._tk.attributes("-topmost", True)
            self._tk.after(150, lambda: self._tk.attributes("-topmost", False))
        except Exception:
            pass
        self._tk.focus_force()

    def hide_panel(self) -> None:
        self._tk.withdraw()

    def _toggle_panel(self) -> None:
        if self._tk.state() == "withdrawn":
            self.show_panel()
        else:
            self.hide_panel()

    def _toggle_viz_clicked(self) -> None:
        if self._is_viz_running():
            self.stop_visualizer(user_requested=True)
        else:
            self.launch_visualizer(force_fullscreen=False, auto_triggered=False)

    def _set_mood(self, mood: str) -> None:
        if mood in MOODS:
            self.cfg.mood = mood
            self._persist_cfg()

    def _on_sens_slider(self, val_str: str) -> None:
        val = round(float(val_str), 2)
        if abs(val - self.cfg.sensitivity) >= 0.03:
            self.cfg.sensitivity = val
            self._persist_cfg()

    def _save_toggles(self) -> None:
        self.cfg.auto_launch_on_music = bool(self._var_auto_launch.get())
        self.cfg.auto_hide_on_silence = bool(self._var_auto_hide.get())
        self.cfg.hard_cuts_enabled = bool(self._var_hard_cuts.get())
        self.cfg.stage_vj_enabled = bool(self._var_stage_vj.get())
        self.cfg.dual_mix_enabled = bool(self._var_dual_mix.get())
        self.cfg.mandala_enabled = bool(self._var_mandala.get())
        self.cfg.start_fullscreen = bool(self._var_start_fs.get())
        if self.cfg.auto_launch_on_music:
            self._manually_closed = False
        self._persist_cfg()

    def _trigger_ollama_train(self) -> None:
        def _bg():
            self._ollama.probe_model(try_start=True)
            self._brain._load()
            self._ollama.request_recipe_async(
                track_label=self._now_playing,
                bpm=128.0,
                tempo_band="mid",
                energy_level=0.75,
                mood=self.cfg.mood,
                top_arms=self._brain.top_learned_summary(3),
            )
        threading.Thread(target=_bg, daemon=True).start()

    def _toggle_startup_var(self) -> None:
        sc = get_startup_shortcut_path()
        if self._var_win_startup.get():
            create_tray_shortcut(sc, self.root_dir, self.icon_path, extra_args="--minimized")
        else:
            sc.unlink(missing_ok=True)
        self._refresh_panel_state()

    def _persist_cfg(self) -> None:
        self.cfg.save(self.cfg_path)
        if self.cfg_path.exists():
            self._last_cfg_mtime = self.cfg_path.stat().st_mtime
        self._update_tooltip()
        self._refresh_panel_state()

    # ------------------------------------------------------------------ Process Management
    def _pythonw_exe(self) -> str:
        pyw = pathlib.Path(sys.executable).with_name("pythonw.exe")
        return str(pyw if pyw.exists() else pathlib.Path(sys.executable))

    def _is_viz_running(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def launch_visualizer(self, force_fullscreen: bool = False, auto_triggered: bool = False) -> None:
        if not auto_triggered:
            self._manually_closed = False
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            cmd = [
                self._pythonw_exe(),
                str(self.root_dir / "beat_sync_visualizer.py"),
                "--quiet",
            ]
            if force_fullscreen or self.cfg.start_fullscreen:
                cmd.append("--fullscreen")
            else:
                cmd.append("--windowed")
            if auto_triggered and self.cfg.auto_hide_on_silence:
                cmd.extend(["--auto-hide-seconds", str(int(self.cfg.silence_hide_seconds))])

            self._last_launch_was_auto = auto_triggered
            self._proc = subprocess.Popen(cmd, cwd=str(self.root_dir))
        self._update_tooltip()

    def stop_visualizer(self, user_requested: bool = True) -> None:
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if user_requested:
            # Stay closed until the user manually re-opens the visualizer
            self._manually_closed = True
        self._update_tooltip()

    def _audio_watcher_loop(self) -> None:
        capture: WasapiLoopbackCapture | None = None
        active_streak = 0.0
        was_running = False
        last_check = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = min(0.5, max(0.05, now - last_check))
            last_check = now
            running = self._is_viz_running()

            _, track = self._media_monitor.check_track_change(now)
            if track:
                self._now_playing = f"Playing: {track}"
            elif not running:
                if self._manually_closed:
                    self._now_playing = "Closed manually — click Open Visualizer to resume"
                elif self.cfg.auto_launch_on_music:
                    self._now_playing = "Listening for music (VLC, Spotify, YouTube...)"
                else:
                    self._now_playing = "Auto-open paused — click Open Visualizer"

            if running:
                if capture is not None:
                    capture.stop()
                    capture = None
                was_running = True
                active_streak = 0.0
                time.sleep(0.4)
                continue

            if was_running:
                was_running = False
                with self._proc_lock:
                    rc = self._proc.returncode if self._proc is not None else 0
                    self._proc = None
                # Exit code 42 means auto-hide on silence; any other exit means user closed it
                if rc != 42:
                    self._manually_closed = True

            if not self.cfg.auto_launch_on_music or self._manually_closed:
                if capture is not None:
                    capture.stop()
                    capture = None
                active_streak = 0.0
                time.sleep(0.4)
                continue

            if capture is None:
                capture = WasapiLoopbackCapture(max_queue_chunks=16)
                capture.start(timeout=2.0)

            stereo = capture.drain_stereo()
            rms = float(np.sqrt(np.mean(stereo * stereo) + 1e-12)) if stereo is not None and stereo.size else 0.0

            if rms > 0.0025:
                active_streak += dt
                if active_streak >= 1.2:
                    active_streak = 0.0
                    capture.stop()
                    capture = None
                    self.launch_visualizer(force_fullscreen=False, auto_triggered=True)
            else:
                active_streak = max(0.0, active_streak - dt * 1.5)

            time.sleep(0.18)

        if capture is not None:
            capture.stop()

    # ------------------------------------------------------------------ Native Context Menu
    def _show_context_menu(self) -> None:
        menu = win32gui.CreatePopupMenu()
        running = self._is_viz_running()
        win32gui.AppendMenu(menu, win32con.MF_STRING, _ID_SHOW_PANEL, "Show Beat-Sync Control Panel")
        win32gui.AppendMenu(
            menu,
            win32con.MF_STRING,
            _ID_TOGGLE_VIZ,
            "Hide / Close Visualizer" if running else "Open Visualizer",
        )
        if not running:
            win32gui.AppendMenu(menu, win32con.MF_STRING, _ID_OPEN_FULLSCREEN, "Open in Fullscreen")
        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")

        def _chk(flag: bool) -> int:
            return win32con.MF_STRING | (win32con.MF_CHECKED if flag else win32con.MF_UNCHECKED)

        win32gui.AppendMenu(menu, _chk(self.cfg.auto_launch_on_music), _ID_AUTO_LAUNCH, "Auto-Start When Music Plays")
        win32gui.AppendMenu(menu, _chk(self.cfg.auto_hide_on_silence), _ID_AUTO_HIDE, "Auto-Hide When Music Stops")
        win32gui.AppendMenu(menu, _chk(self.cfg.hard_cuts_enabled), _ID_HARD_CUTS, "Beat-Drop Hard Cuts")
        win32gui.AppendMenu(menu, _chk(self.cfg.stage_vj_enabled), _ID_STAGE_VJ, "Stage VJ Camera FX (Zoom / Kaleido)")
        win32gui.AppendMenu(menu, _chk(self.cfg.start_fullscreen), _ID_START_FS, "Always Open Fullscreen")
        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")

        mood_menu = win32gui.CreatePopupMenu()
        for idx, mood_key in enumerate(MOODS):
            win32gui.AppendMenu(mood_menu, _chk(self.cfg.mood == mood_key), _ID_MOOD_BASE + idx, _MOOD_LABELS[mood_key])
        win32gui.AppendMenu(menu, win32con.MF_POPUP, mood_menu, "Visual Mode")

        sens_menu = win32gui.CreatePopupMenu()
        for idx, (label, val) in enumerate(_SENS_OPTIONS):
            is_cur = abs(self.cfg.sensitivity - val) < 0.15
            win32gui.AppendMenu(sens_menu, _chk(is_cur), _ID_SENS_BASE + idx, label)
        win32gui.AppendMenu(menu, win32con.MF_POPUP, sens_menu, "Beat/Drop Sensitivity")

        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
        startup_on = is_startup_enabled()
        win32gui.AppendMenu(menu, _chk(startup_on), _ID_WIN_STARTUP, "Run in Tray on Windows Startup")
        win32gui.AppendMenu(menu, win32con.MF_STRING, _ID_DESKTOP_SC, "Create Desktop Shortcut")
        win32gui.AppendMenu(menu, win32con.MF_STRING, _ID_REBUILD_IDX, "Rebuild Preset Index")
        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
        win32gui.AppendMenu(menu, win32con.MF_STRING, _ID_EXIT, "Exit Beat-Sync Tray")

        pos = win32gui.GetCursorPos()
        # Use ctypes SetForegroundWindow so pywin32 never raises if focus transfer is restricted
        ctypes.windll.user32.SetForegroundWindow(self.hwnd)
        flags = win32con.TPM_LEFTALIGN | win32con.TPM_RIGHTBUTTON | win32con.TPM_RETURNCMD | win32con.TPM_NONOTIFY
        cmd_id = win32gui.TrackPopupMenu(menu, flags, pos[0], pos[1], 0, self.hwnd, None)
        win32gui.PostMessage(self.hwnd, win32con.WM_NULL, 0, 0)
        win32gui.DestroyMenu(menu)
        if cmd_id:
            self._on_command(int(cmd_id))

    def _on_command(self, cmd_id: int) -> None:
        if cmd_id == _ID_SHOW_PANEL:
            self.show_panel()
        elif cmd_id == _ID_TOGGLE_VIZ:
            self._toggle_viz_clicked()
        elif cmd_id == _ID_OPEN_FULLSCREEN:
            self.launch_visualizer(force_fullscreen=True, auto_triggered=False)
        elif cmd_id == _ID_AUTO_LAUNCH:
            self.cfg.auto_launch_on_music = not self.cfg.auto_launch_on_music
            if self.cfg.auto_launch_on_music:
                self._manually_closed = False
            self._persist_cfg()
        elif cmd_id == _ID_AUTO_HIDE:
            self.cfg.auto_hide_on_silence = not self.cfg.auto_hide_on_silence
            self._persist_cfg()
        elif cmd_id == _ID_HARD_CUTS:
            self.cfg.hard_cuts_enabled = not self.cfg.hard_cuts_enabled
            self._persist_cfg()
        elif cmd_id == _ID_STAGE_VJ:
            self.cfg.stage_vj_enabled = not self.cfg.stage_vj_enabled
            self._persist_cfg()
        elif cmd_id == _ID_START_FS:
            self.cfg.start_fullscreen = not self.cfg.start_fullscreen
            self._persist_cfg()
        elif _ID_MOOD_BASE <= cmd_id < _ID_MOOD_BASE + len(MOODS):
            self._set_mood(MOODS[cmd_id - _ID_MOOD_BASE])
        elif _ID_SENS_BASE <= cmd_id < _ID_SENS_BASE + len(_SENS_OPTIONS):
            self.cfg.sensitivity = _SENS_OPTIONS[cmd_id - _ID_SENS_BASE][1]
            self._persist_cfg()
        elif cmd_id == _ID_WIN_STARTUP:
            sc = get_startup_shortcut_path()
            if sc.exists():
                sc.unlink(missing_ok=True)
            else:
                create_tray_shortcut(sc, self.root_dir, self.icon_path, extra_args="--minimized")
            self._refresh_panel_state()
        elif cmd_id == _ID_DESKTOP_SC:
            create_tray_shortcut(get_desktop_shortcut_path(), self.root_dir, self.icon_path)
        elif cmd_id == _ID_REBUILD_IDX:
            subprocess.Popen(
                [self._pythonw_exe(), str(self.root_dir / "beat_sync_visualizer.py"), "--rebuild-index", "--quiet"],
                cwd=str(self.root_dir),
            )
        elif cmd_id == _ID_EXIT:
            self.shutdown()

    def _wnd_proc(self, hwnd, msg, wparam, lparam):
        if msg == self._taskbar_msg:
            self._add_tray_icon()
            return 0
        if msg == _WM_SHOW_PANEL:
            self.show_panel()
            return 0
        if msg == _WM_TRAYICON:
            ev = lparam & 0xFFFF
            if ev == win32con.WM_LBUTTONUP:
                self._toggle_panel()
            elif ev == win32con.WM_LBUTTONDBLCLK:
                self._toggle_viz_clicked()
            elif ev in (win32con.WM_RBUTTONUP, 0x007B):  # WM_RBUTTONUP / WM_CONTEXTMENU
                self._show_context_menu()
            return 0
        if msg == win32con.WM_COMMAND:
            self._on_command(win32gui.LOWORD(wparam))
            return 0
        if msg == win32con.WM_DESTROY:
            self._remove_tray_icon()
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            return
        try:
            win32gui.PumpWaitingMessages()
            if self.cfg_path.exists():
                mtime = self.cfg_path.stat().st_mtime
                if mtime != self._last_cfg_mtime:
                    self._last_cfg_mtime = mtime
                    self.cfg = BeatSyncConfig.load(self.cfg_path)
                    self._update_tooltip()
            self._refresh_panel_state()
        except Exception:
            pass
        self._tk.after(120, self._tick)

    def shutdown(self) -> None:
        self._stop_event.set()
        self.stop_visualizer(user_requested=False)
        try:
            win32gui.DestroyWindow(self.hwnd)
        except Exception:
            pass
        try:
            self._tk.quit()
            self._tk.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self._tk.after(50, self._tick)
        self._tk.mainloop()


def main() -> int:
    start_minimized = "--minimized" in sys.argv[1:]
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "ProjectMBeatSyncTrayMutex")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        existing = win32gui.FindWindow(_TRAY_CLASS, None)
        if existing:
            win32gui.PostMessage(existing, _WM_SHOW_PANEL, 0, 0)
        return 0

    root_dir = pathlib.Path(__file__).resolve().parent
    try:
        app = BeatSyncTrayApp(root_dir, start_minimized=start_minimized)
        app.run()
    except Exception:
        (root_dir / "beatsync_tray.log").write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    finally:
        if mutex:
            ctypes.windll.kernel32.CloseHandle(mutex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
