"""ctypes wrapper around SDL2.dll, glew32.dll, and projectM-4.dll."""

from __future__ import annotations

import ctypes
import os
import pathlib
import numpy as np

from beatsync.stage_vj import StageVJCompositor


SDL_INIT_VIDEO = 0x00000020
SDL_WINDOWPOS_CENTERED = 0x2FFF0000

SDL_WINDOW_FULLSCREEN = 0x00000001
SDL_WINDOW_OPENGL = 0x00000002
SDL_WINDOW_SHOWN = 0x00000004
SDL_WINDOW_HIDDEN = 0x00000008
SDL_WINDOW_RESIZABLE = 0x00000020
SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
SDL_WINDOW_FULLSCREEN_DESKTOP = SDL_WINDOW_FULLSCREEN | 0x00001000

SDL_GL_DOUBLEBUFFER = 5
SDL_GL_CONTEXT_MAJOR_VERSION = 17
SDL_GL_CONTEXT_MINOR_VERSION = 18
SDL_GL_CONTEXT_PROFILE_MASK = 21
SDL_GL_CONTEXT_PROFILE_CORE = 0x0001

SDL_QUIT = 0x100
SDL_WINDOWEVENT = 0x200
SDL_WINDOWEVENT_SIZE_CHANGED = 6
SDL_KEYDOWN = 0x300
SDL_MOUSEBUTTONDOWN = 0x401

# SDL_Keycode constants
SDLK_ESCAPE = 27
SDLK_SPACE = 32
SDLK_RETURN = 13
SDLK_1 = ord("1")
SDLK_2 = ord("2")
SDLK_3 = ord("3")
SDLK_4 = ord("4")
SDLK_5 = ord("5")
SDLK_d = ord("d")
SDLK_f = ord("f")
SDLK_h = ord("h")
SDLK_l = ord("l")
SDLK_m = ord("m")
SDLK_q = ord("q")
SDLK_v = ord("v")
SDLK_RIGHT = 0x4000004F
SDLK_LEFT = 0x40000050
SDLK_DOWN = 0x40000051
SDLK_UP = 0x40000052
SDLK_F11 = 0x40000044

KMOD_ALT = 0x0300


class _SDL_CommonEvent(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("timestamp", ctypes.c_uint32)]


class _SDL_WindowEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("timestamp", ctypes.c_uint32),
        ("windowID", ctypes.c_uint32),
        ("event", ctypes.c_uint8),
        ("padding1", ctypes.c_uint8),
        ("padding2", ctypes.c_uint8),
        ("padding3", ctypes.c_uint8),
        ("data1", ctypes.c_int32),
        ("data2", ctypes.c_int32),
    ]


class _SDL_Keysym(ctypes.Structure):
    _fields_ = [
        ("scancode", ctypes.c_int32),
        ("sym", ctypes.c_int32),
        ("mod", ctypes.c_uint16),
        ("unused", ctypes.c_uint32),
    ]


class _SDL_KeyboardEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("timestamp", ctypes.c_uint32),
        ("windowID", ctypes.c_uint32),
        ("state", ctypes.c_uint8),
        ("repeat", ctypes.c_uint8),
        ("padding2", ctypes.c_uint8),
        ("padding3", ctypes.c_uint8),
        ("keysym", _SDL_Keysym),
    ]


class _SDL_MouseButtonEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("timestamp", ctypes.c_uint32),
        ("windowID", ctypes.c_uint32),
        ("which", ctypes.c_uint32),
        ("button", ctypes.c_uint8),
        ("state", ctypes.c_uint8),
        ("clicks", ctypes.c_uint8),
        ("padding1", ctypes.c_uint8),
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
    ]


class SDL_Event(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("common", _SDL_CommonEvent),
        ("window", _SDL_WindowEvent),
        ("key", _SDL_KeyboardEvent),
        ("button", _SDL_MouseButtonEvent),
        ("padding", ctypes.c_uint8 * 56),
    ]


class ProjectMHost:
    """Manages an SDL2 OpenGL window and a libprojectM 4.x rendering instance."""

    def __init__(
        self,
        root_dir: pathlib.Path,
        width: int = 1280,
        height: int = 720,
        fullscreen: bool = False,
        fps: int = 60,
        mesh_x: int = 96,
        mesh_y: int = 54,
        aspect_correction: bool = True,
        texture_dirs: list[pathlib.Path] | None = None,
        hidden: bool = False,
    ) -> None:
        self.root_dir = pathlib.Path(root_dir).resolve()
        self._dll_dir_handle = os.add_dll_directory(str(self.root_dir))
        self.sdl = ctypes.CDLL(str(self.root_dir / "SDL2.dll"))
        self.glew = ctypes.CDLL(str(self.root_dir / "glew32.dll"))
        self.pm = ctypes.CDLL(str(self.root_dir / "projectM-4.dll"))
        self._bind_functions()

        if self.sdl.SDL_Init(SDL_INIT_VIDEO) != 0:
            raise RuntimeError(f"SDL_Init failed: {self.sdl.SDL_GetError().decode(errors='replace')}")

        self.sdl.SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1)
        self.sdl.SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3)
        self.sdl.SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3)
        self.sdl.SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE)

        flags = SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
        flags |= SDL_WINDOW_HIDDEN if hidden else SDL_WINDOW_SHOWN
        if fullscreen and not hidden:
            flags |= SDL_WINDOW_FULLSCREEN_DESKTOP

        self.win = self.sdl.SDL_CreateWindow(
            b"projectM Beat-Sync Visualizer",
            SDL_WINDOWPOS_CENTERED,
            SDL_WINDOWPOS_CENTERED,
            int(width),
            int(height),
            flags,
        )
        if not self.win:
            raise RuntimeError(f"SDL_CreateWindow failed: {self.sdl.SDL_GetError().decode(errors='replace')}")

        self.ctx = self.sdl.SDL_GL_CreateContext(self.win)
        if not self.ctx:
            raise RuntimeError(f"SDL_GL_CreateContext failed: {self.sdl.SDL_GetError().decode(errors='replace')}")

        self.sdl.SDL_GL_MakeCurrent(self.win, self.ctx)
        if self.sdl.SDL_GL_SetSwapInterval(-1) != 0:
            self.sdl.SDL_GL_SetSwapInterval(1)
        self.glew.glewInit()

        try:
            self._winmm = ctypes.windll.winmm
            self._winmm.timeBeginPeriod(1)
        except Exception:
            self._winmm = None
        self._agc_gain: float = 1.0

        self.inst = self.pm.projectm_create()
        self.inst_b = self.pm.projectm_create()
        if not self.inst:
            raise RuntimeError("projectm_create returned NULL")
        self._decks = [self.inst] + ([self.inst_b] if self.inst_b else [])
        self._active_idx = 0
        self._standby_ready = False

        self.fullscreen = bool(fullscreen)
        for deck in self._decks:
            self.pm.projectm_set_mesh_size(deck, int(mesh_x), int(mesh_y))
            self.pm.projectm_set_fps(deck, int(fps))
            self.pm.projectm_set_aspect_correction(deck, bool(aspect_correction))
            self.pm.projectm_set_hard_cut_enabled(deck, False)
            self.pm.projectm_set_preset_locked(deck, True)
            self.pm.projectm_set_preset_duration(deck, 86400.0)
            self.pm.projectm_set_soft_cut_duration(deck, 1.5)
            self.pm.projectm_set_beat_sensitivity(deck, 1.35)

        if texture_dirs:
            encoded = [str(p).encode("utf-8") for p in texture_dirs if p.exists()]
            if encoded:
                arr = (ctypes.c_char_p * len(encoded))(*encoded)
                for deck in self._decks:
                    self.pm.projectm_set_texture_search_paths(deck, arr, len(encoded))

        self.max_pcm_samples = max(512, int(self.pm.projectm_pcm_get_max_samples()))
        self._agc_gain: float = 1.0
        self._draw_w: int = int(width)
        self._draw_h: int = int(height)
        self.sync_drawable_size()
        self.stage_vj = StageVJCompositor(self.sdl, self._draw_w, self._draw_h, self._draw_w, self._draw_h)

    def _bind_functions(self) -> None:
        self.sdl.SDL_Init.argtypes = [ctypes.c_uint32]
        self.sdl.SDL_GetError.restype = ctypes.c_char_p
        self.sdl.SDL_GL_SetAttribute.argtypes = [ctypes.c_int, ctypes.c_int]
        self.sdl.SDL_CreateWindow.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32
        ]
        self.sdl.SDL_CreateWindow.restype = ctypes.c_void_p
        self.sdl.SDL_SetWindowTitle.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.sdl.SDL_SetWindowFullscreen.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.sdl.SDL_GL_CreateContext.argtypes = [ctypes.c_void_p]
        self.sdl.SDL_GL_CreateContext.restype = ctypes.c_void_p
        self.sdl.SDL_GL_MakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.sdl.SDL_GL_SetSwapInterval.argtypes = [ctypes.c_int]
        self.sdl.SDL_GL_GetDrawableSize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
        ]
        self.sdl.SDL_GL_SwapWindow.argtypes = [ctypes.c_void_p]
        self.sdl.SDL_GL_DeleteContext.argtypes = [ctypes.c_void_p]
        self.sdl.SDL_DestroyWindow.argtypes = [ctypes.c_void_p]
        self.sdl.SDL_PollEvent.argtypes = [ctypes.POINTER(SDL_Event)]
        self.sdl.SDL_ShowCursor.argtypes = [ctypes.c_int]

        self.pm.projectm_create.restype = ctypes.c_void_p
        self.pm.projectm_destroy.argtypes = [ctypes.c_void_p]
        self.pm.projectm_set_window_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.pm.projectm_set_mesh_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.pm.projectm_set_fps.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.pm.projectm_set_aspect_correction.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        self.pm.projectm_set_hard_cut_enabled.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        self.pm.projectm_set_preset_locked.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        self.pm.projectm_set_preset_duration.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.pm.projectm_set_soft_cut_duration.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.pm.projectm_set_beat_sensitivity.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.pm.projectm_set_texture_search_paths.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t
        ]
        self.pm.projectm_load_preset_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        self.pm.projectm_load_preset_data.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        self.pm.projectm_load_preset_data.restype = ctypes.c_bool
        self.pm.projectm_pcm_get_max_samples.restype = ctypes.c_uint32
        self.pm.projectm_pcm_add_float.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_int
        ]
        self.pm.projectm_touch.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int
        ]
        self.pm.projectm_touch_destroy_all.argtypes = [ctypes.c_void_p]
        self.pm.projectm_opengl_render_frame.argtypes = [ctypes.c_void_p]

    def sync_drawable_size(self) -> tuple[int, int]:
        w = ctypes.c_int()
        h = ctypes.c_int()
        self.sdl.SDL_GL_GetDrawableSize(self.win, ctypes.byref(w), ctypes.byref(h))
        width = max(64, int(w.value))
        height = max(64, int(h.value))
        self._draw_w = width
        self._draw_h = height
        for deck in getattr(self, "_decks", [self.inst]):
            self.pm.projectm_set_window_size(deck, width, height)
        if getattr(self, "stage_vj", None) is not None:
            self.stage_vj.resize_window(width, height)
        return width, height

    def set_title(self, title: str) -> None:
        self.sdl.SDL_SetWindowTitle(self.win, title.encode("utf-8", errors="replace"))

    def toggle_fullscreen(self) -> bool:
        self.fullscreen = not self.fullscreen
        flag = SDL_WINDOW_FULLSCREEN_DESKTOP if self.fullscreen else 0
        self.sdl.SDL_SetWindowFullscreen(self.win, flag)
        self.sdl.SDL_ShowCursor(0 if self.fullscreen else 1)
        self.sync_drawable_size()
        return self.fullscreen

    def set_beat_sensitivity(self, value: float) -> None:
        for deck in getattr(self, "_decks", [self.inst]):
            self.pm.projectm_set_beat_sensitivity(deck, float(value))

    def load_preset(self, preset_path: pathlib.Path, smooth: bool, soft_duration: float = 2.0) -> None:
        if smooth and self.stage_vj.enabled:
            self.stage_vj.begin_crossfade(soft_duration, radial_wipe=False)
        self.pm.projectm_set_soft_cut_duration(self.inst, float(soft_duration))
        self.pm.projectm_load_preset_file(self.inst, str(preset_path).encode("utf-8"), bool(smooth and not self.stage_vj.enabled))
        self._standby_ready = False

    def load_preset_data(self, preset_bytes: bytes, smooth: bool, soft_duration: float = 1.0) -> bool:
        if smooth and self.stage_vj.enabled:
            self.stage_vj.begin_crossfade(soft_duration, radial_wipe=False)
        self.pm.projectm_set_soft_cut_duration(self.inst, float(soft_duration))
        ok = bool(self.pm.projectm_load_preset_data(self.inst, preset_bytes, bool(smooth and not self.stage_vj.enabled)))
        self._standby_ready = False
        return ok

    def has_standby_deck(self) -> bool:
        return len(self._decks) > 1

    def preload_standby(self, preset_path: pathlib.Path | None = None, preset_bytes: bytes | None = None) -> bool:
        """Load & pre-compile the next preset onto the standby deck before a beat/drop arrives."""
        if len(self._decks) < 2:
            return False
        standby = self._decks[1 - self._active_idx]
        if preset_bytes:
            ok = bool(self.pm.projectm_load_preset_data(standby, preset_bytes, False))
        elif preset_path is not None:
            self.pm.projectm_load_preset_file(standby, str(preset_path).encode("utf-8"), False)
            ok = True
        else:
            return False
        if ok:
            # Render 1 warmup frame onto backbuffer (immediately overwritten by active deck before swap)
            self.pm.projectm_opengl_render_frame(standby)
            self._standby_ready = True
        return ok

    def swap_to_standby(self, smooth: bool, soft_duration: float = 1.0, radial_wipe: bool = False) -> bool:
        """Zero-lag switch to the already-compiled standby deck."""
        if len(self._decks) < 2 or not self._standby_ready:
            return False
        if smooth and self.stage_vj.enabled:
            self.stage_vj.begin_crossfade(soft_duration, radial_wipe=radial_wipe)
        self._active_idx = 1 - self._active_idx
        self.inst = self._decks[self._active_idx]
        self._standby_ready = False
        return True

    def trigger_touch_ripple(self, x_px: int, y_px: int) -> None:
        """Spawn a MilkDrop touch wave ripple at window pixel coordinates."""
        w = max(1, self._draw_w)
        h = max(1, self._draw_h)
        nx = float(np.clip(x_px / float(w), 0.02, 0.98))
        ny = float(np.clip(1.0 - (y_px / float(h)), 0.02, 0.98))
        self.pm.projectm_touch_destroy_all(self.inst)
        # touch_type 0 = random waveform, pressure 0 = default
        self.pm.projectm_touch(self.inst, nx, ny, 0, 0)

    def push_audio_stereo(self, stereo_f32: np.ndarray) -> None:
        if stereo_f32.size == 0:
            return
        total_frames = stereo_f32.shape[0]
        if total_frames > self.max_pcm_samples * 2:
            stereo_f32 = stereo_f32[-self.max_pcm_samples :]
            total_frames = stereo_f32.shape[0]

        # Auto-gain control so visuals react strongly at any laptop speaker volume
        rms = float(np.sqrt(np.mean(stereo_f32 * stereo_f32) + 1e-12))
        if rms > 0.0015:
            target_gain = float(np.clip(0.18 / rms, 0.7, 6.0))
            self._agc_gain = 0.88 * self._agc_gain + 0.12 * target_gain
            scaled = np.tanh(stereo_f32 * self._agc_gain).astype(np.float32)
        else:
            scaled = stereo_f32

        offset = 0
        while offset < total_frames:
            n = min(self.max_pcm_samples, total_frames - offset)
            chunk = np.ascontiguousarray(scaled[offset : offset + n], dtype=np.float32)
            ptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            for deck in getattr(self, "_decks", [self.inst]):
                self.pm.projectm_pcm_add_float(deck, ptr, n, 2)
            offset += n

    def render_frame(self, mood: str = "psychedelic") -> None:
        self.pm.projectm_opengl_render_frame(self.inst)
        self.stage_vj.gl.glActiveTexture if hasattr(self.stage_vj.gl, "glActiveTexture") else None
        self.stage_vj.render(mood)
        self.sdl.SDL_GL_SwapWindow(self.win)

    def poll_events(self) -> list[tuple[str, int, int]]:
        """Drain SDL events and return simplified tuples."""
        events: list[tuple[str, int, int]] = []
        ev = SDL_Event()
        while self.sdl.SDL_PollEvent(ctypes.byref(ev)):
            if ev.type == SDL_QUIT:
                events.append(("quit", 0, 0))
            elif ev.type == SDL_WINDOWEVENT and ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED:
                self.sync_drawable_size()
            elif ev.type == SDL_KEYDOWN and ev.key.repeat == 0:
                events.append(("key", int(ev.key.keysym.sym), int(ev.key.keysym.mod)))
            elif ev.type == SDL_MOUSEBUTTONDOWN:
                if ev.button.button == 1:
                    if ev.button.clicks >= 2:
                        events.append(("dblclick", int(ev.button.x), int(ev.button.y)))
                    else:
                        events.append(("lclick", int(ev.button.x), int(ev.button.y)))
                elif ev.button.button == 3:
                    events.append(("rclick", int(ev.button.x), int(ev.button.y)))
        return events

    def close(self) -> None:
        if getattr(self, "stage_vj", None):
            self.stage_vj.close()
        if getattr(self, "_winmm", None) is not None:
            try:
                self._winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._winmm = None
        for deck in getattr(self, "_decks", []):
            if deck:
                self.pm.projectm_destroy(deck)
        self._decks = []
        self.inst = None
        self.inst_b = None
        if getattr(self, "ctx", None):
            self.sdl.SDL_GL_DeleteContext(self.ctx)
            self.ctx = None
        if getattr(self, "win", None):
            self.sdl.SDL_DestroyWindow(self.win)
            self.win = None
        self.sdl.SDL_Quit()
