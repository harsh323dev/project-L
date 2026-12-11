"""Lagless multi-process Dual-Deck Display Host using shared memory & StageVJ."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import pathlib
import time
import numpy as np

from beatsync.deck_worker import (
    AUDIO_MAX_FRAMES,
    AUDIO_HEADER_BYTES,
    AUDIO_SHM_BYTES,
    HEADER_BYTES,
    HEADER_INTS,
    deck_frame_shm_bytes,
    run_deck_worker,
)
from beatsync.projectm_host import (
    KMOD_ALT,
    SDL_Event,
    SDL_GL_CONTEXT_MAJOR_VERSION,
    SDL_GL_CONTEXT_MINOR_VERSION,
    SDL_GL_CONTEXT_PROFILE_CORE,
    SDL_GL_CONTEXT_PROFILE_MASK,
    SDL_GL_DOUBLEBUFFER,
    SDL_INIT_VIDEO,
    SDL_WINDOW_ALLOW_HIGHDPI,
    SDL_WINDOW_FULLSCREEN_DESKTOP,
    SDL_WINDOW_HIDDEN,
    SDL_WINDOW_OPENGL,
    SDL_WINDOW_RESIZABLE,
    SDL_WINDOW_SHOWN,
    SDL_WINDOWEVENT,
    SDL_WINDOWEVENT_SIZE_CHANGED,
    SDL_WINDOWPOS_CENTERED,
    SDL_KEYDOWN,
    SDL_MOUSEBUTTONDOWN,
    SDL_QUIT,
)
from beatsync.stage_vj import StageVJCompositor


class DualDeckHost:
    """Renders Display Window at locked 45-60 FPS while Deck A & Deck B compile in separate processes."""

    def __init__(
        self,
        root_dir: pathlib.Path,
        width: int = 1280,
        height: int = 720,
        fullscreen: bool = False,
        fps: int = 60,
        deck_w: int = 960,
        deck_h: int = 540,
        mesh_x: int = 48,
        mesh_y: int = 27,
        hidden: bool = False,
    ) -> None:
        self.root_dir = pathlib.Path(root_dir).resolve()
        self._dll_dir_handle = os.add_dll_directory(str(self.root_dir))
        self.sdl = ctypes.CDLL(str(self.root_dir / "SDL2.dll"))
        self.glew = ctypes.CDLL(str(self.root_dir / "glew32.dll"))
        self._bind_sdl()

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
            b"projectM Beat-Sync Festival VJ",
            SDL_WINDOWPOS_CENTERED,
            SDL_WINDOWPOS_CENTERED,
            int(width),
            int(height),
            flags,
        )
        if not self.win:
            raise RuntimeError("SDL_CreateWindow failed")

        self.ctx = self.sdl.SDL_GL_CreateContext(self.win)
        if not self.ctx:
            raise RuntimeError("SDL_GL_CreateContext failed")
        self.sdl.SDL_GL_MakeCurrent(self.win, self.ctx)
        if self.sdl.SDL_GL_SetSwapInterval(1) != 0:
            self.sdl.SDL_GL_SetSwapInterval(-1)
        self.glew.glewInit()

        try:
            self._winmm = ctypes.windll.winmm
            self._winmm.timeBeginPeriod(1)
        except Exception:
            self._winmm = None

        self.fullscreen = bool(fullscreen)
        self._deck_w = int(deck_w)
        self._deck_h = int(deck_h)
        self._draw_w = int(width)
        self._draw_h = int(height)
        self.stage_vj = StageVJCompositor(self.sdl, self._draw_w, self._draw_h, self._deck_w, self._deck_h)
        self.sync_drawable_size()

        self._agc_gain: float = 1.0
        self._active_idx: int = 0
        self._gen_counter: int = 0
        self._deck_expected_gen = [0, 0]
        self._last_seq = [-1, -1]
        self._standby_dual_live: bool = False
        self._dual_headroom_ok: bool = True
        self._frame_tick: int = 0
        self._delivered_count: int = 0
        self._delivered_win_t: float = time.perf_counter()
        self._delivered_fps: float = float(fps)

        # Shared memory + lockstep events + worker processes
        self._stop_ev = mp.Event()
        self._tick_evs = [mp.Event(), mp.Event()]
        self._audio_shm = shared_memory.SharedMemory(create=True, size=AUDIO_SHM_BYTES)
        self._audio_hdr = np.ndarray((8,), dtype=np.int32, buffer=self._audio_shm.buf, offset=0)
        self._audio_pcm = np.ndarray(
            (AUDIO_MAX_FRAMES, 2), dtype=np.float32, buffer=self._audio_shm.buf, offset=AUDIO_HEADER_BYTES
        )
        self._audio_seq = 0

        f_bytes = deck_frame_shm_bytes(self._deck_w, self._deck_h)
        self._frame_shms = [
            shared_memory.SharedMemory(create=True, size=f_bytes),
            shared_memory.SharedMemory(create=True, size=f_bytes),
        ]
        self._hdrs = [
            np.ndarray((HEADER_INTS,), dtype=np.int64, buffer=s.buf, offset=0) for s in self._frame_shms
        ]
        self._slots = [
            [
                np.ndarray((self._deck_h, self._deck_w, 4), dtype=np.uint8, buffer=s.buf, offset=HEADER_BYTES),
                np.ndarray(
                    (self._deck_h, self._deck_w, 4),
                    dtype=np.uint8,
                    buffer=s.buf,
                    offset=HEADER_BYTES + self._deck_w * self._deck_h * 4,
                ),
            ]
            for s in self._frame_shms
        ]

        self._pipes = []
        self._procs = []
        for idx in range(2):
            p_parent, p_child = mp.Pipe()
            proc = mp.Process(
                target=run_deck_worker,
                args=(
                    str(self.root_dir),
                    self._deck_w,
                    self._deck_h,
                    mesh_x,
                    mesh_y,
                    fps,
                    self._frame_shms[idx].name,
                    self._audio_shm.name,
                    p_child,
                    self._stop_ev,
                    self._tick_evs[idx],
                ),
                daemon=True,
            )
            proc.start()
            p_child.close()
            self._pipes.append(p_parent)
            self._procs.append(proc)

    def _bind_sdl(self) -> None:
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

    def sync_drawable_size(self) -> tuple[int, int]:
        w = ctypes.c_int()
        h = ctypes.c_int()
        self.sdl.SDL_GL_GetDrawableSize(self.win, ctypes.byref(w), ctypes.byref(h))
        width = max(64, int(w.value))
        height = max(64, int(h.value))
        self._draw_w = width
        self._draw_h = height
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
        for p in self._pipes:
            try:
                p.send(("set_sens", float(value)))
            except Exception:
                pass

    def trigger_touch_ripple(self, x_px: int, y_px: int) -> None:
        nx = float(np.clip(x_px / float(max(1, self._draw_w)), 0.02, 0.98))
        ny = float(np.clip(1.0 - (y_px / float(max(1, self._draw_h))), 0.02, 0.98))
        try:
            self._pipes[self._active_idx].send(("touch", nx, ny))
        except Exception:
            pass

    def load_initial(self, preset_path: pathlib.Path, preset_bytes: bytes | None = None) -> None:
        self._gen_counter += 1
        gen = self._gen_counter
        self._deck_expected_gen[self._active_idx] = gen
        self._pipes[self._active_idx].send(("load", gen, preset_bytes, str(preset_path), True))
        self._tick_evs[self._active_idx].set()

    def preload_standby_async(
        self,
        preset_path: pathlib.Path,
        preset_bytes: bytes | None = None,
        keep_live: bool = True,
    ) -> int:
        """Send preset compile to the background standby worker with ZERO main-thread blocking."""
        standby = 1 - self._active_idx
        self._gen_counter += 1
        gen = self._gen_counter
        self._deck_expected_gen[standby] = gen
        self._standby_dual_live = bool(keep_live)
        live_now = bool(keep_live) and self._dual_headroom_ok
        self._pipes[standby].send(("set_fps", 30))
        self._pipes[standby].send(("load", gen, preset_bytes, str(preset_path), live_now))
        return gen

    def is_standby_ready(self) -> bool:
        standby = 1 - self._active_idx
        exp = self._deck_expected_gen[standby]
        return exp > 0 and int(self._hdrs[standby][2]) == exp

    def is_standby_compiling(self) -> bool:
        standby = 1 - self._active_idx
        exp = self._deck_expected_gen[standby]
        return exp > 0 and int(self._hdrs[standby][2]) != exp

    def set_standby_live(self, live: bool) -> None:
        standby = 1 - self._active_idx
        self._standby_dual_live = bool(live)
        try:
            self._pipes[standby].send(("set_fps", 30))
            self._pipes[standby].send(("set_active", bool(live) and self._dual_headroom_ok))
        except Exception:
            pass

    def switch_to_standby(self, smooth: bool, soft_duration: float = 1.0, radial_wipe: bool = False) -> bool:
        """Instant 0.0ms swap to pre-compiled standby deck."""
        old_active = self._active_idx
        standby = 1 - old_active
        if not self.is_standby_ready():
            return False
        if smooth and self.stage_vj.enabled:
            self.stage_vj.begin_crossfade(soft_duration, radial_wipe=radial_wipe)
        # Immediately halt the outgoing deck so both decks never burn GPU simultaneously
        self._pipes[old_active].send(("set_active", False))
        self._pipes[standby].send(("set_fps", 60))
        self._pipes[standby].send(("set_active", True))
        self._active_idx = standby
        self._last_seq[standby] = -1
        self._tick_evs[standby].set()
        return True

    def load_on_standby_and_swap_when_ready(
        self,
        preset_path: pathlib.Path,
        preset_bytes: bytes | None,
    ) -> int:
        """Trigger non-blocking compile on standby; display stays 60 FPS until ready."""
        return self.preload_standby_async(preset_path, preset_bytes=preset_bytes, keep_live=False)

    def active_worker_fps(self) -> float:
        return float(self._hdrs[self._active_idx][3]) / 10.0

    def active_work_ms(self) -> float:
        return float(self._hdrs[self._active_idx][6]) / 1000.0

    def standby_shader_ms(self) -> float:
        """Exact single-frame GPU render time (ms) measured during Deck B background preload."""
        stb = 1 - self._active_idx
        return float(self._hdrs[stb][7]) / 1000.0

    def effective_fps(self) -> float:
        return self._delivered_fps

    def last_compile_ms(self) -> int:
        return int(self._hdrs[self._active_idx][4])

    def active_stagnation_score(self) -> float:
        """Return a 0..1 liveness score for the active deck's latest frame pair.
        1.0 = lots of pixel movement (lively), 0.0 = perfectly still (loopy/static).
        Uses the two PBO slots already in shared memory – zero extra GPU work."""
        act = self._active_idx
        try:
            slot0 = self._slots[act][0]
            slot1 = self._slots[act][1]
            # Sample a 64x36 grid (every 15th pixel) for speed – enough to judge motion
            s0 = slot0[::15, ::15, :3].astype(np.int16)
            s1 = slot1[::15, ::15, :3].astype(np.int16)
            mean_diff = float(np.mean(np.abs(s0 - s1)))
            # Normalise: diff of ~8 counts per channel (out of 255) → score ~1.0
            return float(np.clip(mean_diff / 8.0, 0.0, 1.0))
        except Exception:
            return 0.5  # unknown → neutral

    def push_audio_stereo(self, stereo_f32: np.ndarray) -> None:
        if stereo_f32.size == 0:
            return
        total_frames = stereo_f32.shape[0]
        if total_frames > AUDIO_MAX_FRAMES:
            stereo_f32 = stereo_f32[-AUDIO_MAX_FRAMES:]
            total_frames = stereo_f32.shape[0]

        rms = float(np.sqrt(np.mean(stereo_f32 * stereo_f32) + 1e-12))
        if rms > 0.0015:
            # Responsive gain (~0.35s) keeps quiet & loud melodies vibrant without squashing kicks
            target_gain = float(np.clip(0.22 / rms, 0.75, 5.5))
            alpha = 0.05 if target_gain > self._agc_gain else 0.08
            self._agc_gain = (1.0 - alpha) * self._agc_gain + alpha * target_gain
            scaled = np.tanh(stereo_f32 * self._agc_gain).astype(np.float32)
        else:
            scaled = stereo_f32

        self._audio_pcm[:total_frames] = scaled
        self._audio_hdr[1] = int(total_frames)
        self._audio_seq += 1
        self._audio_hdr[0] = self._audio_seq

    def render_frame(self, mood: str = "psychedelic") -> None:
        act = self._active_idx
        stb = 1 - act
        self._frame_tick += 1

        seq_a = int(self._hdrs[act][0])
        if seq_a != self._last_seq[act] and seq_a > 0:
            slot_a = int(self._hdrs[act][1]) & 1
            self.stage_vj.upload_deck_a(self._slots[act][slot_a])
            self._last_seq[act] = seq_a
            self._delivered_count += 1

        now_pf = time.perf_counter()
        win_elapsed = now_pf - self._delivered_win_t
        if win_elapsed >= 0.5:
            self._delivered_fps = self._delivered_count / win_elapsed
            self._delivered_count = 0
            self._delivered_win_t = now_pf

        # Adaptive GPU headroom gate: pause live Deck B if active preset exceeds 4.5ms/frame
        work_ms = self.active_work_ms()
        if work_ms > 4.5 and self._dual_headroom_ok:
            self._dual_headroom_ok = False
            if self._standby_dual_live:
                try:
                    self._pipes[stb].send(("set_active", False))
                except Exception:
                    pass
        elif work_ms > 0.1 and work_ms < 3.2 and not self._dual_headroom_ok:
            self._dual_headroom_ok = True
            if self._standby_dual_live and self.is_standby_ready():
                try:
                    self._pipes[stb].send(("set_active", True))
                except Exception:
                    pass

        standby_live = self._standby_dual_live and self._dual_headroom_ok and self.is_standby_ready()
        if standby_live:
            seq_b = int(self._hdrs[stb][0])
            if seq_b != self._last_seq[stb] and seq_b > 0:
                slot_b = int(self._hdrs[stb][1]) & 1
                self.stage_vj.upload_deck_b(self._slots[stb][slot_b])
                self._last_seq[stb] = seq_b

        # Wake worker(s) BEFORE GPU composite + SwapWindow so next frame renders in parallel
        self._tick_evs[act].set()
        if standby_live and (self._frame_tick & 1) == 0:
            self._tick_evs[stb].set()

        self.stage_vj.render(mood)
        self.sdl.SDL_GL_SwapWindow(self.win)

    @staticmethod
    def pace_frame(frame_start_perf: float, target_dt: float) -> None:
        """High-precision QPC hybrid sleep + short yield pacer (never quantizes to 15.6ms ticks)."""
        elapsed = time.perf_counter() - frame_start_perf
        if elapsed >= target_dt:
            return
        while (time.perf_counter() - frame_start_perf) < (target_dt - 0.002):
            time.sleep(0.001)
        while (time.perf_counter() - frame_start_perf) < target_dt:
            pass

    def poll_events(self) -> list[tuple[str, int, int]]:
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
        self._stop_ev.set()
        for p in self._pipes:
            try:
                p.send(("stop",))
                p.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
        if getattr(self, "stage_vj", None):
            self.stage_vj.close()
        if getattr(self, "_winmm", None) is not None:
            try:
                self._winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._winmm = None
        if getattr(self, "ctx", None):
            self.sdl.SDL_GL_DeleteContext(self.ctx)
            self.ctx = None
        if getattr(self, "win", None):
            self.sdl.SDL_DestroyWindow(self.win)
            self.win = None
        self.sdl.SDL_Quit()
        for s in getattr(self, "_frame_shms", []):
            try:
                s.close()
                s.unlink()
            except Exception:
                pass
        try:
            self._audio_shm.close()
            self._audio_shm.unlink()
        except Exception:
            pass
