"""Isolated OpenGL + libprojectM 4.x worker process with Lockstep Async Dual-PBO readback.

Each deck (Deck A / Deck B) runs in its own OS process with its own hidden
OpenGL context and projectM instance, using two Pixel Buffer Objects (PBOs)
for asynchronous GPU-to-RAM DMA transfer, lockstepped to Display VSync ticks
so zero frames are dropped or beat out of phase, and shader compiles on Deck B
never stall Display playback.
"""

from __future__ import annotations

import ctypes
from multiprocessing import shared_memory
import os
import pathlib
import time
import numpy as np


_SDL_INIT_VIDEO = 0x00000020
_SDL_WINDOWPOS_CENTERED = 0x2FFF0000
_SDL_WINDOW_OPENGL = 0x00000002
_SDL_WINDOW_HIDDEN = 0x00000008
_SDL_WINDOW_RESIZABLE = 0x00000020
_SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
_SDL_GL_DOUBLEBUFFER = 5
_SDL_GL_CONTEXT_MAJOR_VERSION = 17
_SDL_GL_CONTEXT_MINOR_VERSION = 18
_SDL_GL_CONTEXT_PROFILE_MASK = 21
_SDL_GL_CONTEXT_PROFILE_CORE = 0x0001
_GL_RGBA = 0x1908
_GL_UNSIGNED_BYTE = 0x1401
_GL_PIXEL_PACK_BUFFER = 0x88EB
_GL_STREAM_READ = 0x88E1
_GL_READ_ONLY = 0x88B8

HEADER_INTS = 8
HEADER_BYTES = HEADER_INTS * 8
AUDIO_MAX_FRAMES = 8192
AUDIO_HEADER_BYTES = 32
AUDIO_SHM_BYTES = AUDIO_HEADER_BYTES + AUDIO_MAX_FRAMES * 2 * 4


def deck_frame_shm_bytes(width: int, height: int) -> int:
    return HEADER_BYTES + 2 * (width * height * 4)


def run_deck_worker(
    root_dir_str: str,
    width: int,
    height: int,
    mesh_x: int,
    mesh_y: int,
    fps: int,
    frame_shm_name: str,
    audio_shm_name: str,
    cmd_conn,
    stop_event,
    tick_event=None,
) -> None:
    """Entry point for an isolated Deck worker process."""
    root_dir = pathlib.Path(root_dir_str).resolve()
    os.add_dll_directory(str(root_dir))

    sdl = ctypes.CDLL(str(root_dir / "SDL2.dll"))
    glew = ctypes.CDLL(str(root_dir / "glew32.dll"))
    pm = ctypes.CDLL(str(root_dir / "projectM-4.dll"))
    gl = ctypes.WinDLL("opengl32.dll")

    sdl.SDL_Init.argtypes = [ctypes.c_uint32]
    sdl.SDL_GL_SetAttribute.argtypes = [ctypes.c_int, ctypes.c_int]
    sdl.SDL_CreateWindow.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32
    ]
    sdl.SDL_CreateWindow.restype = ctypes.c_void_p
    sdl.SDL_GL_CreateContext.argtypes = [ctypes.c_void_p]
    sdl.SDL_GL_CreateContext.restype = ctypes.c_void_p
    sdl.SDL_GL_MakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    sdl.SDL_GL_SetSwapInterval.argtypes = [ctypes.c_int]
    sdl.SDL_GL_GetProcAddress.argtypes = [ctypes.c_char_p]
    sdl.SDL_GL_GetProcAddress.restype = ctypes.c_void_p
    sdl.SDL_GL_DeleteContext.argtypes = [ctypes.c_void_p]
    sdl.SDL_DestroyWindow.argtypes = [ctypes.c_void_p]

    pm.projectm_create.restype = ctypes.c_void_p
    pm.projectm_destroy.argtypes = [ctypes.c_void_p]
    pm.projectm_set_window_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    pm.projectm_set_mesh_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    pm.projectm_set_fps.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    pm.projectm_set_aspect_correction.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    pm.projectm_set_hard_cut_enabled.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    pm.projectm_set_preset_locked.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    pm.projectm_set_preset_duration.argtypes = [ctypes.c_void_p, ctypes.c_double]
    pm.projectm_set_beat_sensitivity.argtypes = [ctypes.c_void_p, ctypes.c_float]
    pm.projectm_set_texture_search_paths.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t
    ]
    pm.projectm_load_preset_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    pm.projectm_load_preset_data.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    pm.projectm_load_preset_data.restype = ctypes.c_bool
    pm.projectm_pcm_get_max_samples.restype = ctypes.c_uint32
    pm.projectm_pcm_add_float.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_int
    ]
    pm.projectm_touch.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int
    ]
    pm.projectm_touch_destroy_all.argtypes = [ctypes.c_void_p]
    pm.projectm_opengl_render_frame.argtypes = [ctypes.c_void_p]

    gl.glReadPixels.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
    ]
    gl.glFinish.argtypes = []

    frame_shm = shared_memory.SharedMemory(name=frame_shm_name)
    audio_shm = shared_memory.SharedMemory(name=audio_shm_name)

    header = np.ndarray((HEADER_INTS,), dtype=np.int64, buffer=frame_shm.buf, offset=0)
    slots = [
        np.ndarray((height, width, 4), dtype=np.uint8, buffer=frame_shm.buf, offset=HEADER_BYTES),
        np.ndarray(
            (height, width, 4),
            dtype=np.uint8,
            buffer=frame_shm.buf,
            offset=HEADER_BYTES + (width * height * 4),
        ),
    ]
    audio_hdr = np.ndarray((8,), dtype=np.int32, buffer=audio_shm.buf, offset=0)
    audio_pcm = np.ndarray((AUDIO_MAX_FRAMES, 2), dtype=np.float32, buffer=audio_shm.buf, offset=AUDIO_HEADER_BYTES)

    sdl.SDL_Init(_SDL_INIT_VIDEO)
    sdl.SDL_GL_SetAttribute(_SDL_GL_DOUBLEBUFFER, 1)
    sdl.SDL_GL_SetAttribute(_SDL_GL_CONTEXT_MAJOR_VERSION, 3)
    sdl.SDL_GL_SetAttribute(_SDL_GL_CONTEXT_MINOR_VERSION, 3)
    sdl.SDL_GL_SetAttribute(_SDL_GL_CONTEXT_PROFILE_MASK, _SDL_GL_CONTEXT_PROFILE_CORE)

    win = sdl.SDL_CreateWindow(
        b"pm_worker",
        _SDL_WINDOWPOS_CENTERED,
        _SDL_WINDOWPOS_CENTERED,
        width,
        height,
        _SDL_WINDOW_OPENGL | _SDL_WINDOW_RESIZABLE | _SDL_WINDOW_ALLOW_HIGHDPI | _SDL_WINDOW_HIDDEN,
    )
    ctx = sdl.SDL_GL_CreateContext(win)
    sdl.SDL_GL_MakeCurrent(win, ctx)
    sdl.SDL_GL_SetSwapInterval(0)
    glew.glewInit()

    def _proc(name: bytes, res, *args):
        addr = sdl.SDL_GL_GetProcAddress(name)
        return ctypes.WINFUNCTYPE(res, *args)(addr) if addr else None

    glGenBuffers = _proc(b"glGenBuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    glDeleteBuffers = _proc(b"glDeleteBuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    glBindBuffer = _proc(b"glBindBuffer", None, ctypes.c_uint, ctypes.c_uint)
    glBufferData = _proc(b"glBufferData", None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint)
    glMapBuffer = _proc(b"glMapBuffer", ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)
    glUnmapBuffer = _proc(b"glUnmapBuffer", ctypes.c_uint8, ctypes.c_uint)

    nbytes = width * height * 4
    pbos = (ctypes.c_uint * 2)()
    use_pbo = all((glGenBuffers, glBindBuffer, glBufferData, glMapBuffer, glUnmapBuffer))
    if use_pbo:
        glGenBuffers(2, pbos)
        for i in range(2):
            glBindBuffer(_GL_PIXEL_PACK_BUFFER, pbos[i])
            glBufferData(_GL_PIXEL_PACK_BUFFER, nbytes, None, _GL_STREAM_READ)
        glBindBuffer(_GL_PIXEL_PACK_BUFFER, 0)

    inst = pm.projectm_create()
    pm.projectm_set_window_size(inst, width, height)
    pm.projectm_set_mesh_size(inst, mesh_x, mesh_y)
    pm.projectm_set_fps(inst, fps)
    pm.projectm_set_aspect_correction(inst, True)
    pm.projectm_set_hard_cut_enabled(inst, False)
    pm.projectm_set_preset_locked(inst, True)
    pm.projectm_set_preset_duration(inst, 86400.0)
    pm.projectm_set_beat_sensitivity(inst, 1.35)

    tex_path = root_dir / "textures"
    if tex_path.exists():
        arr = (ctypes.c_char_p * 1)(str(tex_path).encode("utf-8"))
        pm.projectm_set_texture_search_paths(inst, arr, 1)

    max_pcm = max(512, int(pm.projectm_pcm_get_max_samples()))

    try:
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
    except Exception:
        winmm = None

    active = False
    current_gen = 0
    compile_ms = 0
    last_audio_seq = -1
    pbo_idx = 0
    pbo_primed = False
    target_dt = 1.0 / max(30, min(60, fps))
    fps_ema = float(fps)
    work_us_ema = 4000.0
    header[5] = 1  # alive

    def _feed_audio() -> None:
        nonlocal last_audio_seq
        a_seq = int(audio_hdr[0])
        if a_seq == last_audio_seq:
            return
        last_audio_seq = a_seq
        n_frames = min(AUDIO_MAX_FRAMES, max(0, int(audio_hdr[1])))
        if n_frames <= 0:
            return
        # Pass raw pointer slices into contiguous float32 stereo PCM without copying
        base_ptr = audio_pcm.ctypes.data
        offset = 0
        while offset < n_frames:
            n = min(max_pcm, n_frames - offset)
            ptr = ctypes.cast(base_ptr + offset * 8, ctypes.POINTER(ctypes.c_float))
            pm.projectm_pcm_add_float(inst, ptr, n, 2)
            offset += n

    try:
        while not stop_event.is_set():
            while cmd_conn.poll():
                msg = cmd_conn.recv()
                op = msg[0]
                if op == "stop":
                    return
                if op == "set_active":
                    active = bool(msg[1])
                elif op == "set_fps":
                    target_dt = 1.0 / max(20, min(60, int(msg[1])))
                elif op == "set_sens":
                    pm.projectm_set_beat_sensitivity(inst, float(msg[1]))
                elif op == "touch":
                    pm.projectm_touch_destroy_all(inst)
                    pm.projectm_touch(inst, float(msg[1]), float(msg[2]), 0, 0)
                elif op == "load":
                    _, gen, p_bytes, p_path, make_active = msg
                    t0 = time.perf_counter()
                    loaded = False
                    if p_bytes:
                        loaded = bool(pm.projectm_load_preset_data(inst, p_bytes, False))
                    if not loaded and p_path:
                        pm.projectm_load_preset_file(inst, str(p_path).encode("utf-8"), False)
                    _feed_audio()
                    pm.projectm_opengl_render_frame(inst)
                    gl.glFinish()
                    compile_ms = int((time.perf_counter() - t0) * 1000.0)

                    # Measure single-frame GPU render time (1 glFinish, no extra sync stall)
                    tr0 = time.perf_counter()
                    pm.projectm_opengl_render_frame(inst)
                    if use_pbo:
                        glBindBuffer(_GL_PIXEL_PACK_BUFFER, pbos[0])
                        gl.glReadPixels(0, 0, width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, 0)
                    gl.glFinish()
                    shader_us = int((time.perf_counter() - tr0) * 1_000_000.0)
                    header[7] = shader_us
                    header[6] = shader_us
                    header[3] = int(min(200.0, 1_000_000.0 / max(200, shader_us)) * 10.0)

                    write_slot = 1 - int(header[1])
                    if use_pbo:
                        pm.projectm_opengl_render_frame(inst)
                        glBindBuffer(_GL_PIXEL_PACK_BUFFER, pbos[1])
                        gl.glReadPixels(0, 0, width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, 0)
                        glBindBuffer(_GL_PIXEL_PACK_BUFFER, pbos[0])
                        ptr = glMapBuffer(_GL_PIXEL_PACK_BUFFER, _GL_READ_ONLY)
                        if ptr:
                            ctypes.memmove(slots[write_slot].ctypes.data, ptr, nbytes)
                            glUnmapBuffer(_GL_PIXEL_PACK_BUFFER)
                        glBindBuffer(_GL_PIXEL_PACK_BUFFER, 0)
                        pbo_idx = 0
                        pbo_primed = True
                    else:
                        gl.glReadPixels(
                            0, 0, width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, slots[write_slot].ctypes.data_as(ctypes.c_void_p)
                        )

                    fps_ema = min(200.0, 1_000_000.0 / max(200, shader_us))
                    work_us_ema = float(shader_us)
                    current_gen = int(gen)
                    active = bool(make_active) and (shader_us <= 14000 or current_gen <= 1)
                    header[4] = compile_ms
                    header[1] = write_slot
                    header[0] += 1
                    header[2] = current_gen

            if not active:
                time.sleep(0.008)
                continue

            if tick_event is not None:
                if not tick_event.wait(timeout=0.025):
                    continue
                tick_event.clear()
                if cmd_conn.poll():
                    continue

            t_start = time.perf_counter()
            _feed_audio()
            pm.projectm_opengl_render_frame(inst)

            write_slot = 1 - int(header[1])
            dst = slots[write_slot]

            if use_pbo:
                w_pbo = pbos[pbo_idx]
                r_pbo = pbos[1 - pbo_idx]
                glBindBuffer(_GL_PIXEL_PACK_BUFFER, w_pbo)
                gl.glReadPixels(0, 0, width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, 0)
                if pbo_primed:
                    glBindBuffer(_GL_PIXEL_PACK_BUFFER, r_pbo)
                    ptr = glMapBuffer(_GL_PIXEL_PACK_BUFFER, _GL_READ_ONLY)
                    if ptr:
                        ctypes.memmove(dst.ctypes.data, ptr, nbytes)
                        glUnmapBuffer(_GL_PIXEL_PACK_BUFFER)
                    header[2] = current_gen
                    header[4] = compile_ms
                    header[1] = write_slot
                    header[0] += 1
                else:
                    pbo_primed = True
                glBindBuffer(_GL_PIXEL_PACK_BUFFER, 0)
                pbo_idx = 1 - pbo_idx
            else:
                gl.glReadPixels(0, 0, width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, dst.ctypes.data_as(ctypes.c_void_p))
                header[2] = current_gen
                header[4] = compile_ms
                header[1] = write_slot
                header[0] += 1

            dt = time.perf_counter() - t_start
            if dt > 0.0002:
                inst_fps = min(200.0, 1.0 / dt)
                fps_ema = 0.85 * fps_ema + 0.15 * inst_fps
                work_us_ema = 0.85 * work_us_ema + 0.15 * (dt * 1_000_000.0)
                header[3] = int(fps_ema * 10.0)
                header[6] = int(work_us_ema)

            if tick_event is None:
                sleep_s = target_dt - dt
                if sleep_s > 0.0015:
                    time.sleep(sleep_s)
    finally:
        header[5] = 0
        if use_pbo and glDeleteBuffers:
            try:
                glDeleteBuffers(2, pbos)
            except Exception:
                pass
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass
        pm.projectm_destroy(inst)
        sdl.SDL_GL_DeleteContext(ctx)
        sdl.SDL_DestroyWindow(win)
        sdl.SDL_Quit()
        frame_shm.close()
        audio_shm.close()
