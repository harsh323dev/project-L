"""Configuration store, media app track-change monitor, and Windows shortcuts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import pathlib
import threading
import time
import psutil
import win32com.client
import win32gui
import win32process
from PIL import Image, ImageDraw


_MEDIA_APPS = {
    "vlc.exe": "VLC",
    "spotify.exe": "Spotify",
    "musicbee.exe": "MusicBee",
    "foobar2000.exe": "foobar2000",
    "aimp.exe": "AIMP",
    "applemusic.exe": "Apple Music",
    "itunes.exe": "iTunes",
    "wmplayer.exe": "Media Player",
    "mediamonkey.exe": "MediaMonkey",
    "potplayermini64.exe": "PotPlayer",
    "mpc-hc64.exe": "MPC-HC",
}

_BROWSER_APPS = {"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"}
_IDLE_TITLES = {
    "vlc media player",
    "spotify",
    "spotify free",
    "spotify premium",
    "foobar2000",
    "musicbee",
    "apple music",
}


@dataclass
class BeatSyncConfig:
    mood: str = "psychedelic"
    sensitivity: float = 1.15
    min_beats: int = 16
    auto_launch_on_music: bool = True
    auto_hide_on_silence: bool = True
    silence_hide_seconds: int = 25
    start_fullscreen: bool = False
    hard_cuts_enabled: bool = True
    stage_vj_enabled: bool = True
    dual_mix_enabled: bool = True
    mandala_enabled: bool = True

    @classmethod
    def load(cls, path: pathlib.Path) -> "BeatSyncConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()

    def save(self, path: pathlib.Path) -> None:
        try:
            path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except Exception:
            pass


class MediaTrackMonitor:
    """Watches Windows media player window titles (VLC, Spotify, etc.) asynchronously."""

    def __init__(self, poll_interval: float = 1.2) -> None:
        self.poll_interval = poll_interval
        self._last_poll: float = 0.0
        self._pid_cache: dict[int, str] = {}
        self._last_signature: str | None = None
        self.now_playing: str | None = None
        self._pending_changed: bool = False
        self._polling: bool = False
        self._lock = threading.Lock()

    def _proc_name(self, pid: int) -> str:
        if pid in self._pid_cache:
            return self._pid_cache[pid]
        try:
            name = psutil.Process(pid).name().lower()
        except Exception:
            name = ""
        if len(self._pid_cache) > 256:
            self._pid_cache.clear()
        self._pid_cache[pid] = name
        return name

    def _poll_worker(self) -> None:
        try:
            found: list[tuple[int, str, str]] = []

            def _enum_cb(hwnd, _):
                if not win32gui.IsWindowVisible(hwnd):
                    return
                title = (win32gui.GetWindowText(hwnd) or "").strip()
                if not title or len(title) < 3:
                    return
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                pname = self._proc_name(pid)
                if pname in _MEDIA_APPS:
                    if title.lower() not in _IDLE_TITLES:
                        found.append((0, _MEDIA_APPS[pname], title))
                elif pname in _BROWSER_APPS and any(
                    tag in title.lower() for tag in ("youtube", "spotify", "soundcloud", "music")
                ):
                    found.append((1, pname.replace(".exe", "").title(), title))

            win32gui.EnumWindows(_enum_cb, None)
            if found:
                found.sort(key=lambda x: x[0])
                _, app_label, title = found[0]
                clean_title = title.replace(" - VLC media player", "").strip()
                sig = f"{app_label}:{clean_title}"
                with self._lock:
                    if self._last_signature is not None and sig != self._last_signature:
                        self._pending_changed = True
                    self._last_signature = sig
                    self.now_playing = f"{clean_title} ({app_label})"
        except Exception:
            pass
        finally:
            with self._lock:
                self._polling = False

    def check_track_change(self, now_sec: float) -> tuple[bool, str | None]:
        """Non-blocking track check: triggers background EnumWindows poll and returns cached result."""
        with self._lock:
            changed = self._pending_changed
            self._pending_changed = False
            label = self.now_playing
            should_spawn = (not self._polling) and ((now_sec - self._last_poll) >= self.poll_interval)
            if should_spawn:
                self._last_poll = now_sec
                self._polling = True
        if should_spawn:
            threading.Thread(target=self._poll_worker, daemon=True).start()
        return changed, label


def ensure_app_icon(icon_path: pathlib.Path) -> pathlib.Path:
    """Create a crisp ProjectM Beat-Sync .ico file if missing."""
    if icon_path.exists():
        return icon_path

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, 61, 61], radius=14, fill=(18, 16, 36, 255), outline=(0, 220, 255, 255), width=3)
    # Neon equalizer bars
    bars = [
        (14, 34, 20, 48, (130, 80, 255, 255)),
        (24, 18, 30, 48, (0, 225, 255, 255)),
        (34, 12, 40, 48, (255, 70, 190, 255)),
        (44, 24, 50, 48, (0, 225, 255, 255)),
    ]
    for x0, y0, x1, y1, col in bars:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=2, fill=col)

    img.save(icon_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    return icon_path


def get_startup_shortcut_path() -> pathlib.Path:
    appdata = os.environ.get("APPDATA", "")
    return pathlib.Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "ProjectM BeatSync.lnk"


def is_startup_enabled() -> bool:
    try:
        return get_startup_shortcut_path().exists()
    except OSError:
        return False


def get_desktop_shortcut_path() -> pathlib.Path:
    return pathlib.Path(os.path.expanduser("~")) / "Desktop" / "ProjectM BeatSync.lnk"


def create_tray_shortcut(
    shortcut_path: pathlib.Path,
    root_dir: pathlib.Path,
    icon_path: pathlib.Path,
    extra_args: str = "",
) -> None:
    """Create a windowless pythonw shortcut pointing to beatsync_tray.py."""
    import sys

    pyw = pathlib.Path(sys.executable).with_name("pythonw.exe")
    target = str(pyw if pyw.exists() else pathlib.Path(sys.executable))
    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    shell = win32com.client.Dispatch("WScript.Shell")
    sc = shell.CreateShortcut(str(shortcut_path))
    sc.TargetPath = target
    args = f'"{root_dir / "beatsync_tray.py"}"'
    if extra_args:
        args = f"{args} {extra_args}"
    sc.Arguments = args
    sc.WorkingDirectory = str(root_dir)
    sc.IconLocation = str(icon_path)
    sc.Description = "ProjectM Beat-Sync System Tray Visualizer"
    sc.Save()
