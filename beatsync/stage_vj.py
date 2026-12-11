"""OpenGL 3.3 Dual-Deck Stage VJ Compositor + Evolving AI Learning Mandala.

Renders isolated Deck A and Deck B shared-memory textures at locked 60 FPS,
combining:
  - Live dual-deck blending (screen, prism_diff, beat_pulse, radial_mix, kaleido_fusion)
  - Zero-lag GPU crossfades between decks
  - Expanding radial Drop Shockwave ring + zoom slam + strobe bloom
  - Evolving Sacred-Geometry AI Mandala whose complexity, symmetry folds,
    and psychedelic iridescence grow directly with SelfLearningVJBrain + Ollama
"""

from __future__ import annotations

import ctypes
import math
import random
import numpy as np


_GL_TEXTURE_2D = 0x0DE1
_GL_TEXTURE0 = 0x84C0
_GL_TEXTURE1 = 0x84C1
_GL_TEXTURE2 = 0x84C2
_GL_TEXTURE3 = 0x84C3
_GL_RGBA8 = 0x8058
_GL_RGBA = 0x1908
_GL_UNSIGNED_BYTE = 0x1401
_GL_TEXTURE_MIN_FILTER = 0x2801
_GL_TEXTURE_MAG_FILTER = 0x2800
_GL_TEXTURE_WRAP_S = 0x2802
_GL_TEXTURE_WRAP_T = 0x2803
_GL_LINEAR = 0x2601
_GL_MIRRORED_REPEAT = 0x8370
_GL_TRIANGLES = 0x0004
_GL_VERTEX_SHADER = 0x8B31
_GL_FRAGMENT_SHADER = 0x8B30
_GL_COMPILE_STATUS = 0x8B81
_GL_LINK_STATUS = 0x8B82
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_SCISSOR_TEST = 0x0C11

BLEND_MODES = ("screen", "prism_diff", "beat_pulse", "radial_mix", "kaleido_fusion")

_VERT_SRC = b"""#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = 0.5 * (pos + 1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

_FRAG_SRC = b"""#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_tex_a;
uniform sampler2D u_tex_b;
uniform sampler2D u_outgoing;
uniform sampler2D u_trail;

uniform float u_time;
uniform float u_zoom;
uniform float u_angle;
uniform vec2  u_pan;
uniform float u_kaleido;
uniform float u_kaleido_folds;
uniform float u_prism;
uniform float u_hue_shift;
uniform float u_flash;
uniform float u_vignette;
uniform float u_aspect;
uniform float u_xfade_alpha;
uniform float u_xfade_style;
uniform float u_trail_mix;
uniform float u_mix_amt;
uniform int   u_mix_mode;
uniform float u_shockwave;
uniform float u_shock_amp;
uniform float u_kick;
uniform float u_brain_level;     // 0.0 (newborn) .. 1.0 (transcendent)
uniform float u_mandala_amt;     // 0.0 = off, >0 = overlay intensity

vec3 shiftHue(vec3 col, float angle) {
    const vec3 k = vec3(0.57735, 0.57735, 0.57735);
    float cosA = cos(angle);
    return col * cosA + cross(k, col) * sin(angle) + k * dot(k, col) * (1.0 - cosA);
}

vec2 transformUV(vec2 uv, float zoom, float angle, float kaleido, float folds) {
    vec2 p = uv - 0.5;
    p.x *= u_aspect;

    if (u_shock_amp > 0.001) {
        float dist = length(p);
        float ring = exp(-pow((dist - u_shockwave) * 9.0, 2.0));
        vec2 dir = dist > 0.0001 ? p / dist : vec2(0.0);
        p -= dir * ring * u_shock_amp * 0.09;
    }

    if (kaleido > 0.001) {
        float r = length(p);
        float a = atan(p.y, p.x);
        float sector = 6.2831853 / max(folds, 2.0);
        float ka = mod(a, sector);
        ka = abs(ka - 0.5 * sector);
        vec2 kp = vec2(cos(ka), sin(ka)) * r;
        p = mix(p, kp, kaleido);
    }

    float c = cos(angle);
    float s = sin(angle);
    p = mat2(c, -s, s, c) * p;
    p = p / max(zoom, 0.25) + u_pan;
    p.x /= u_aspect;
    return p + 0.5;
}

vec3 samplePrism(sampler2D tex, vec2 uv, float prism) {
    if (prism > 0.0005) {
        vec2 off = (uv - 0.5) * prism;
        return vec3(
            texture(tex, uv + off).r,
            texture(tex, uv).g,
            texture(tex, uv - off).b
        );
    }
    return texture(tex, uv).rgb;
}

vec3 blendDecks(vec3 a, vec3 b, vec2 uv, float amt, int mode) {
    if (amt <= 0.002) return a;
    vec3 mixed = a;
    if (mode == 0) {
        vec3 scr = 1.0 - (1.0 - a) * (1.0 - b);
        mixed = mix(a, scr, amt);
    } else if (mode == 1) {
        vec3 diff = abs(a - b) * 1.15;
        vec3 hi = max(a, b);
        mixed = mix(a, mix(hi, diff, 0.48), amt);
    } else if (mode == 2) {
        mixed = mix(a, clamp(a * 0.8 + b * 0.85, 0.0, 1.0), amt);
    } else if (mode == 3) {
        float r = length((uv - 0.5) * vec2(u_aspect, 1.0));
        float mask = smoothstep(0.18, 0.62, r);
        mixed = mix(a, b, mask * amt);
    } else {
        float luma_b = dot(b, vec3(0.299, 0.587, 0.114));
        mixed = mix(a, max(a, b * (0.7 + luma_b)), amt);
    }
    return mixed;
}

// Procedural Sacred-Geometry Mandala that evolves with AI learning progress
vec3 computeMandala(vec2 uv, float level, float kick, float t) {
    vec2 p = (uv - 0.5) * vec2(u_aspect, 1.0);
    float r = length(p);
    float a = atan(p.y, p.x);

    // Symmetry grows from 4 -> 6 -> 8 -> 12 folds as the brain trains
    float folds = 4.0 + floor(clamp(level, 0.0, 1.0) * 4.0) * 2.0;
    float spin = t * (0.22 + 0.35 * level);

    // Layer 1: Breathing Lotus Petals
    float petal_wave = cos(folds * (a + spin) + sin(r * 10.0 - t * 1.8) * (0.4 + 1.2 * level));
    float ring1 = smoothstep(0.06, 0.0, abs(r - (0.22 + 0.06 * kick) - 0.06 * petal_wave));

    // Layer 2 (Awakening > 0.2): Counter-rotating Yantra Lattice
    float yantra_w = smoothstep(0.18, 0.45, level);
    float folds2 = folds + 2.0;
    float lattice = abs(sin(r * (14.0 + 10.0 * level) - t * 2.2 + 0.8 * cos(folds2 * (a - spin * 0.7))));
    float ring2 = smoothstep(0.12, 0.0, lattice) * smoothstep(0.75, 0.08, r) * yantra_w;

    // Layer 3 (Harmonic > 0.5): Recursive Flower-of-Life Interference
    float harm_w = smoothstep(0.45, 0.85, level);
    float flower = sin(r * 26.0 - t * 3.0) * cos(folds * a + sin(r * 12.0));
    float ring3 = smoothstep(0.15, 0.0, abs(flower - 0.35)) * smoothstep(0.85, 0.12, r) * harm_w;

    // Outer halo framing the stage without obscuring center
    float halo_mask = smoothstep(0.03, 0.22, r) * smoothstep(0.95, 0.35, r);
    float intensity = (ring1 * 0.65 + ring2 * 0.55 + ring3 * 0.65) * (0.55 + 0.55 * kick) * halo_mask;

    // Iridescent psychedelic palette cycling
    vec3 pal = 0.5 + 0.5 * cos(6.28318 * (r * 1.1 - t * 0.16 + level * 0.4 + vec3(0.00, 0.33, 0.67)));
    return pal * intensity;
}

void main() {
    vec2 uv_a = transformUV(v_uv, u_zoom, u_angle, u_kaleido, u_kaleido_folds);
    vec3 col_a = samplePrism(u_tex_a, uv_a, u_prism);

    vec3 col = col_a;
    if (u_mix_amt > 0.002) {
        vec2 uv_b = transformUV(v_uv, u_zoom * 1.03, -u_angle * 0.8, u_kaleido * 0.7, u_kaleido_folds);
        vec3 col_b = samplePrism(u_tex_b, uv_b, u_prism * 1.2);
        col = blendDecks(col_a, col_b, v_uv, u_mix_amt, u_mix_mode);
    }

    if (u_xfade_alpha < 0.999) {
        float out_zoom = 1.0 + (1.0 - u_xfade_alpha) * 0.16;
        vec2 uv_out = (v_uv - 0.5) / out_zoom + 0.5;
        vec3 col_out = texture(u_outgoing, uv_out).rgb;
        float w = u_xfade_alpha;
        if (u_xfade_style > 0.5) {
            float r = length((v_uv - 0.5) * vec2(u_aspect, 1.0));
            float edge = u_xfade_alpha * 1.2;
            w = smoothstep(edge - 0.25, edge + 0.04, 1.0 - r) * u_xfade_alpha + u_xfade_alpha * 0.35;
            w = clamp(w, 0.0, 1.0);
        }
        col = mix(col_out, col, w);
    }

    if (u_trail_mix > 0.002) {
        vec2 uv_tr = (v_uv - 0.5) / 1.013 + 0.5;
        vec3 prev_col = texture(u_trail, uv_tr).rgb;
        col = mix(col, max(col, prev_col * 0.96), u_trail_mix);
    }

    // Weave the Evolving AI Learning Mandala harmoniously into the stage visual
    if (u_mandala_amt > 0.005) {
        vec3 mandala = computeMandala(v_uv, u_brain_level, u_kick, u_time);
        vec3 scr_m = 1.0 - (1.0 - col) * (1.0 - mandala);
        col = mix(col, scr_m + mandala * 0.22, u_mandala_amt);
    }

    if (abs(u_hue_shift) > 0.001) {
        col = clamp(shiftHue(col, u_hue_shift), 0.0, 1.0);
    }

    if (u_shock_amp > 0.001) {
        float dist = length((v_uv - 0.5) * vec2(u_aspect, 1.0));
        float ring = exp(-pow((dist - u_shockwave) * 11.0, 2.0));
        col += vec3(0.25, 0.75, 1.0) * ring * u_shock_amp * 0.45;
    }

    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(luma), col, 1.10 + u_flash * 0.30);

    if (u_vignette > 0.001) {
        float dist = length(v_uv - 0.5);
        float vig = 1.0 - smoothstep(0.32, 0.85, dist) * u_vignette;
        col *= vig;
    }

    col += vec3(u_flash * 0.26);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class StageVJCompositor:
    """Renders dual-deck textures + evolving AI Mandala through OpenGL 3.3."""

    def __init__(self, sdl_dll: ctypes.CDLL, win_w: int, win_h: int, deck_w: int, deck_h: int) -> None:
        self.sdl = sdl_dll
        self.gl = ctypes.WinDLL("opengl32.dll")
        self.enabled = True
        self.mandala_enabled = True
        self._ready = False
        self._tex_a = ctypes.c_uint(0)
        self._tex_b = ctypes.c_uint(0)
        self._tex_outgoing = ctypes.c_uint(0)
        self._tex_trail = ctypes.c_uint(0)
        self._vao = ctypes.c_uint(0)
        self._prog = 0

        self._win_w = max(64, int(win_w))
        self._win_h = max(64, int(win_h))
        self._deck_w = max(64, int(deck_w))
        self._deck_h = max(64, int(deck_h))

        self._time = 0.0
        self._zoom = 1.0
        self._angle = 0.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._sway_dir = 1.0
        self._kick_env = 0.0
        self._drop_flash = 0.0
        self._kaleido = 0.0
        self._kaleido_folds = 6.0
        self._hue_phase = 0.0
        self._vignette = 0.0
        self._trail_mix = 0.0
        self._has_trail = False
        self._shockwave = 0.0
        self._shock_amp = 0.0
        self._brain_level = 0.05
        self._mandala_amt = 0.35

        self._mix_amt = 0.0
        self._mix_mode = 0
        self._xfade_alpha = 1.0
        self._xfade_dur = 1.0
        self._xfade_style = 0.0

        try:
            self._bind_gl()
            self._init_resources()
            self._ready = True
        except Exception:
            self._ready = False

    def _proc(self, name: bytes, restype, *argtypes):
        addr = self.sdl.SDL_GL_GetProcAddress(name)
        if not addr:
            raise RuntimeError(f"OpenGL proc missing: {name.decode()}")
        return ctypes.WINFUNCTYPE(restype, *argtypes)(addr)

    def _bind_gl(self) -> None:
        self.sdl.SDL_GL_GetProcAddress.argtypes = [ctypes.c_char_p]
        self.sdl.SDL_GL_GetProcAddress.restype = ctypes.c_void_p

        self.gl.glGenTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        self.gl.glDeleteTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        self.gl.glBindTexture.argtypes = [ctypes.c_uint, ctypes.c_uint]
        self.gl.glTexParameteri.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
        self.gl.glTexImage2D.argtypes = [
            ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
        ]
        self.gl.glTexSubImage2D.argtypes = [
            ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
        ]
        self.gl.glCopyTexSubImage2D.argtypes = [
            ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.gl.glViewport.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.gl.glDrawArrays.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
        self.gl.glDisable.argtypes = [ctypes.c_uint]

        self._glActiveTexture = self._proc(b"glActiveTexture", None, ctypes.c_uint)
        self._glCreateShader = self._proc(b"glCreateShader", ctypes.c_uint, ctypes.c_uint)
        self._glShaderSource = self._proc(
            b"glShaderSource", None, ctypes.c_uint, ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int),
        )
        self._glCompileShader = self._proc(b"glCompileShader", None, ctypes.c_uint)
        self._glGetShaderiv = self._proc(
            b"glGetShaderiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
        )
        self._glCreateProgram = self._proc(b"glCreateProgram", ctypes.c_uint)
        self._glAttachShader = self._proc(b"glAttachShader", None, ctypes.c_uint, ctypes.c_uint)
        self._glLinkProgram = self._proc(b"glLinkProgram", None, ctypes.c_uint)
        self._glGetProgramiv = self._proc(
            b"glGetProgramiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
        )
        self._glDeleteShader = self._proc(b"glDeleteShader", None, ctypes.c_uint)
        self._glDeleteProgram = self._proc(b"glDeleteProgram", None, ctypes.c_uint)
        self._glUseProgram = self._proc(b"glUseProgram", None, ctypes.c_uint)
        self._glGetUniformLocation = self._proc(b"glGetUniformLocation", ctypes.c_int, ctypes.c_uint, ctypes.c_char_p)
        self._glUniform1f = self._proc(b"glUniform1f", None, ctypes.c_int, ctypes.c_float)
        self._glUniform2f = self._proc(b"glUniform2f", None, ctypes.c_int, ctypes.c_float, ctypes.c_float)
        self._glUniform1i = self._proc(b"glUniform1i", None, ctypes.c_int, ctypes.c_int)
        self._glGenVertexArrays = self._proc(b"glGenVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._glDeleteVertexArrays = self._proc(b"glDeleteVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._glBindVertexArray = self._proc(b"glBindVertexArray", None, ctypes.c_uint)

    def _compile(self, shader_type: int, src: bytes) -> int:
        sh = self._glCreateShader(shader_type)
        p_src = ctypes.c_char_p(src)
        length = ctypes.c_int(len(src))
        self._glShaderSource(sh, 1, ctypes.byref(p_src), ctypes.byref(length))
        self._glCompileShader(sh)
        ok = ctypes.c_int(0)
        self._glGetShaderiv(sh, _GL_COMPILE_STATUS, ctypes.byref(ok))
        if not ok.value:
            self._glDeleteShader(sh)
            raise RuntimeError("StageVJ shader compile failed")
        return sh

    def _alloc_tex(self, tex_id: ctypes.c_uint, w: int, h: int) -> None:
        self.gl.glBindTexture(_GL_TEXTURE_2D, tex_id.value)
        self.gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
        self.gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
        self.gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_MIRRORED_REPEAT)
        self.gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_MIRRORED_REPEAT)
        self.gl.glTexImage2D(
            _GL_TEXTURE_2D, 0, _GL_RGBA8, w, h, 0, _GL_RGBA, _GL_UNSIGNED_BYTE, None
        )

    def _init_resources(self) -> None:
        vs = self._compile(_GL_VERTEX_SHADER, _VERT_SRC)
        fs = self._compile(_GL_FRAGMENT_SHADER, _FRAG_SRC)
        prog = self._glCreateProgram()
        self._glAttachShader(prog, vs)
        self._glAttachShader(prog, fs)
        self._glLinkProgram(prog)
        self._glDeleteShader(vs)
        self._glDeleteShader(fs)
        ok = ctypes.c_int(0)
        self._glGetProgramiv(prog, _GL_LINK_STATUS, ctypes.byref(ok))
        if not ok.value:
            self._glDeleteProgram(prog)
            raise RuntimeError("StageVJ program link failed")
        self._prog = prog

        self._u_tex_a = self._glGetUniformLocation(prog, b"u_tex_a")
        self._u_tex_b = self._glGetUniformLocation(prog, b"u_tex_b")
        self._u_outgoing = self._glGetUniformLocation(prog, b"u_outgoing")
        self._u_trail = self._glGetUniformLocation(prog, b"u_trail")
        self._u_time = self._glGetUniformLocation(prog, b"u_time")
        self._u_zoom = self._glGetUniformLocation(prog, b"u_zoom")
        self._u_angle = self._glGetUniformLocation(prog, b"u_angle")
        self._u_pan = self._glGetUniformLocation(prog, b"u_pan")
        self._u_kaleido = self._glGetUniformLocation(prog, b"u_kaleido")
        self._u_folds = self._glGetUniformLocation(prog, b"u_kaleido_folds")
        self._u_prism = self._glGetUniformLocation(prog, b"u_prism")
        self._u_hue = self._glGetUniformLocation(prog, b"u_hue_shift")
        self._u_flash = self._glGetUniformLocation(prog, b"u_flash")
        self._u_vig = self._glGetUniformLocation(prog, b"u_vignette")
        self._u_aspect = self._glGetUniformLocation(prog, b"u_aspect")
        self._u_xfade_alpha = self._glGetUniformLocation(prog, b"u_xfade_alpha")
        self._u_xfade_style = self._glGetUniformLocation(prog, b"u_xfade_style")
        self._u_trail_mix = self._glGetUniformLocation(prog, b"u_trail_mix")
        self._u_mix_amt = self._glGetUniformLocation(prog, b"u_mix_amt")
        self._u_mix_mode = self._glGetUniformLocation(prog, b"u_mix_mode")
        self._u_shockwave = self._glGetUniformLocation(prog, b"u_shockwave")
        self._u_shock_amp = self._glGetUniformLocation(prog, b"u_shock_amp")
        self._u_kick = self._glGetUniformLocation(prog, b"u_kick")
        self._u_brain_level = self._glGetUniformLocation(prog, b"u_brain_level")
        self._u_mandala_amt = self._glGetUniformLocation(prog, b"u_mandala_amt")

        self._glGenVertexArrays(1, ctypes.byref(self._vao))
        self.gl.glGenTextures(1, ctypes.byref(self._tex_a))
        self.gl.glGenTextures(1, ctypes.byref(self._tex_b))
        self.gl.glGenTextures(1, ctypes.byref(self._tex_outgoing))
        self.gl.glGenTextures(1, ctypes.byref(self._tex_trail))

        self._alloc_tex(self._tex_a, self._deck_w, self._deck_h)
        self._alloc_tex(self._tex_b, self._deck_w, self._deck_h)
        self._alloc_tex(self._tex_outgoing, self._win_w, self._win_h)
        self._alloc_tex(self._tex_trail, self._win_w, self._win_h)

    def resize_window(self, win_w: int, win_h: int) -> None:
        win_w = max(64, int(win_w))
        win_h = max(64, int(win_h))
        if win_w == self._win_w and win_h == self._win_h:
            return
        self._win_w = win_w
        self._win_h = win_h
        self._has_trail = False
        if not self._ready:
            return
        self._alloc_tex(self._tex_outgoing, win_w, win_h)
        self._alloc_tex(self._tex_trail, win_w, win_h)

    def upload_deck_a(self, rgba_frame: np.ndarray) -> None:
        if not self._ready or rgba_frame is None:
            return
        self._glActiveTexture(_GL_TEXTURE0)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_a.value)
        self.gl.glTexSubImage2D(
            _GL_TEXTURE_2D, 0, 0, 0, self._deck_w, self._deck_h,
            _GL_RGBA, _GL_UNSIGNED_BYTE, rgba_frame.ctypes.data_as(ctypes.c_void_p),
        )

    def upload_deck_b(self, rgba_frame: np.ndarray) -> None:
        if not self._ready or rgba_frame is None:
            return
        self._glActiveTexture(_GL_TEXTURE1)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_b.value)
        self.gl.glTexSubImage2D(
            _GL_TEXTURE_2D, 0, 0, 0, self._deck_w, self._deck_h,
            _GL_RGBA, _GL_UNSIGNED_BYTE, rgba_frame.ctypes.data_as(ctypes.c_void_p),
        )

    def begin_crossfade(self, duration: float, radial_wipe: bool = False) -> None:
        if not self._ready or duration <= 0.05:
            self._xfade_alpha = 1.0
            return
        self._glActiveTexture(_GL_TEXTURE2)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_outgoing.value)
        self.gl.glCopyTexSubImage2D(_GL_TEXTURE_2D, 0, 0, 0, 0, 0, self._win_w, self._win_h)
        self._xfade_alpha = 0.0
        self._xfade_dur = max(0.2, float(duration))
        self._xfade_style = 1.0 if radial_wipe else 0.0

    def trigger_drop_fx(self) -> None:
        self._drop_flash = 1.0
        self._zoom = 0.84
        self._shockwave = 0.02
        self._shock_amp = 1.0
        self._kaleido_folds = float(random.choice((4.0, 6.0, 8.0)))

    def update(
        self,
        dt: float,
        musical_state: str,
        mood: str,
        bpm: float,
        is_beat: bool,
        is_drop: bool,
        sub_bass: float,
        mid: float,
        high: float,
        energy_level: float,
        buildup_progress: float = 0.0,
        dual_mix_target: float = 0.0,
        mix_mode_idx: int = 0,
        fx_intensity: float = 1.0,
        brain_level: float = 0.05,
        beat_phase: float = 0.0,
        bar_beat: int = 0,
    ) -> None:
        dt = float(np.clip(dt, 0.001, 0.1))
        self._time += dt
        self._brain_level = float(np.clip(brain_level, 0.0, 1.0))

        if self._xfade_alpha < 1.0:
            self._xfade_alpha = min(1.0, self._xfade_alpha + dt / max(0.15, self._xfade_dur))

        if is_beat:
            self._kick_env = min(1.4, self._kick_env * 0.20 + 1.0)
            self._sway_dir *= -1.0
        else:
            self._kick_env *= math.exp(-dt * max(5.5, (bpm / 60.0) * 3.8))

        if is_drop:
            self.trigger_drop_fx()
        else:
            self._drop_flash *= math.exp(-dt * 4.2)

        if self._shock_amp > 0.001:
            self._shockwave += dt * 1.85
            self._shock_amp *= math.exp(-dt * 3.6)
            if self._shockwave > 1.45:
                self._shock_amp = 0.0

        # Exact phase-locked musical oscillators synced to song BPM and 4/4 bar
        beat_phase_rad = 2.0 * math.pi * beat_phase
        bar_pos = float(bar_beat) + beat_phase
        half_bar_rad = math.pi * bar_pos         # 1 cycle per 2 beats (left/right beat swing)
        bar_rad = 0.5 * math.pi * bar_pos        # 1 full orbit per 4-beat bar
        beat_pulse = max(0.0, math.cos(beat_phase_rad)) ** 2  # peaks cleanly on beat=0
        bass_norm = min(1.5, sub_bass * 3.8)
        psy_mult = (1.28 if mood == "psychedelic" else (0.55 if mood == "chill" else 1.0)) * fx_intensity

        if not self.enabled:
            self._zoom = 1.0
            self._angle = 0.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._kaleido = 0.0
            self._vignette = 0.0
            self._trail_mix = 0.0
            self._mix_amt = dual_mix_target
            self._mix_mode = mix_mode_idx
            self._mandala_amt = (0.25 + 0.55 * self._brain_level) if self.mandala_enabled else 0.0
            return

        if musical_state == "SILENT":
            target_zoom = 1.0 + 0.015 * math.sin(self._time * 0.6)
            target_angle = 0.0
            target_px = 0.0
            target_py = 0.0
            target_kaleido = 0.0
            target_vig = 0.0
            target_trail = 0.0
        elif musical_state == "BUILDUP":
            target_zoom = 1.04 + 0.24 * buildup_progress + 0.05 * beat_pulse
            target_angle = (0.05 + 0.14 * buildup_progress) * math.sin(half_bar_rad * 2.0)
            target_px = 0.025 * buildup_progress * math.cos(bar_rad * 2.0)
            target_py = 0.020 * buildup_progress * math.sin(bar_rad * 2.0)
            target_kaleido = (0.36 * buildup_progress) if mood == "psychedelic" else 0.0
            target_vig = 0.45 * buildup_progress
            target_trail = 0.15 + 0.14 * buildup_progress
        elif musical_state in ("DROP", "PEAK"):
            target_zoom = 1.04 + 0.14 * self._kick_env + 0.05 * beat_pulse + 0.04 * bass_norm
            target_angle = 0.085 * psy_mult * math.sin(half_bar_rad) + 0.035 * self._sway_dir * self._kick_env
            target_px = 0.036 * psy_mult * math.sin(bar_rad)
            target_py = 0.024 * psy_mult * math.sin(half_bar_rad)
            target_kaleido = (0.42 * self._kick_env + 0.18 * beat_pulse) if mood in ("psychedelic", "party") else 0.0
            target_vig = 0.14
            target_trail = 0.18 if mood == "psychedelic" else 0.12
        elif musical_state == "CHILL":
            target_zoom = 1.02 + 0.035 * math.cos(beat_phase_rad) + 0.03 * self._kick_env
            target_angle = 0.035 * math.sin(bar_rad)
            target_px = 0.018 * math.sin(bar_rad)
            target_py = 0.014 * math.cos(bar_rad)
            target_kaleido = 0.14 * (0.5 + 0.5 * math.sin(bar_rad)) if mood == "psychedelic" else 0.0
            target_vig = 0.05
            target_trail = 0.16 if mood == "psychedelic" else 0.08
        else:  # GROOVE
            target_zoom = 1.02 + 0.08 * self._kick_env + 0.04 * beat_pulse
            target_angle = 0.060 * psy_mult * math.sin(half_bar_rad)
            target_px = 0.026 * psy_mult * math.sin(bar_rad)
            target_py = 0.018 * psy_mult * math.cos(half_bar_rad)
            target_kaleido = (0.20 * self._kick_env + 0.08 * beat_pulse) if mood == "psychedelic" and energy_level > 0.35 else 0.0
            target_vig = 0.08
            target_trail = 0.14 if mood == "psychedelic" else 0.08

        tempo_scale = max(0.8, min(1.8, bpm / 120.0))
        lerp_z = 1.0 - math.exp(-dt * (18.0 if musical_state in ("DROP", "PEAK") else 12.0) * tempo_scale)
        lerp_a = 1.0 - math.exp(-dt * 11.0 * tempo_scale)
        self._zoom += (target_zoom - self._zoom) * lerp_z
        self._angle += (target_angle - self._angle) * lerp_a
        self._pan_x += (target_px - self._pan_x) * lerp_a
        self._pan_y += (target_py - self._pan_y) * lerp_a
        self._kaleido += (target_kaleido - self._kaleido) * (1.0 - math.exp(-dt * 6.5 * tempo_scale))
        self._vignette += (target_vig - self._vignette) * (1.0 - math.exp(-dt * 4.0))
        self._trail_mix += (target_trail - self._trail_mix) * (1.0 - math.exp(-dt * 3.0))

        beat_boost = 0.22 * self._kick_env if dual_mix_target > 0.05 else 0.0
        target_mix = min(0.95, dual_mix_target + beat_boost)
        self._mix_amt += (target_mix - self._mix_amt) * (1.0 - math.exp(-dt * 6.0))
        self._mix_mode = int(mix_mode_idx)

        if self.mandala_enabled:
            base_m = 0.22 + 0.62 * self._brain_level
            if musical_state in ("DROP", "PEAK"):
                base_m = min(1.0, base_m + 0.18)
            self._mandala_amt = base_m
        else:
            self._mandala_amt = 0.0

        if mood in ("psychedelic", "party"):
            hue_speed = (bpm / 60.0) * (0.28 + 0.45 * min(1.0, mid * 3.0 + high * 4.0)) * fx_intensity
            self._hue_phase = (self._hue_phase + dt * hue_speed) % (2.0 * math.pi)
        else:
            self._hue_phase *= math.exp(-dt * 2.0)

    def render(self, mood: str) -> None:
        if not self._ready:
            return
        self.gl.glDisable(_GL_DEPTH_TEST)
        self.gl.glDisable(_GL_BLEND)
        self.gl.glDisable(_GL_SCISSOR_TEST)
        self.gl.glViewport(0, 0, self._win_w, self._win_h)

        self._glActiveTexture(_GL_TEXTURE0)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_a.value)

        self._glActiveTexture(_GL_TEXTURE1)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_b.value)

        self._glActiveTexture(_GL_TEXTURE2)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_outgoing.value)

        self._glActiveTexture(_GL_TEXTURE3)
        self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_trail.value)

        self._glUseProgram(self._prog)
        self._glUniform1i(self._u_tex_a, 0)
        self._glUniform1i(self._u_tex_b, 1)
        self._glUniform1i(self._u_outgoing, 2)
        self._glUniform1i(self._u_trail, 3)
        self._glUniform1f(self._u_time, self._time)

        if self.enabled:
            self._glUniform1f(self._u_zoom, self._zoom)
            self._glUniform1f(self._u_angle, self._angle)
            self._glUniform2f(self._u_pan, self._pan_x, self._pan_y)
            self._glUniform1f(self._u_kaleido, self._kaleido)
            self._glUniform1f(self._u_folds, self._kaleido_folds)
            self._glUniform1f(self._u_prism, 0.002 + 0.012 * self._kick_env + 0.018 * self._drop_flash)
            self._glUniform1f(self._u_hue, (0.40 * math.sin(self._hue_phase)) if mood in ("psychedelic", "party") else 0.0)
            self._glUniform1f(self._u_flash, self._drop_flash)
            self._glUniform1f(self._u_vig, self._vignette)
            self._glUniform1f(self._u_trail_mix, self._trail_mix if self._has_trail else 0.0)
            self._glUniform1f(self._u_shockwave, self._shockwave)
            self._glUniform1f(self._u_shock_amp, self._shock_amp)
        else:
            self._glUniform1f(self._u_zoom, 1.0)
            self._glUniform1f(self._u_angle, 0.0)
            self._glUniform2f(self._u_pan, 0.0, 0.0)
            self._glUniform1f(self._u_kaleido, 0.0)
            self._glUniform1f(self._u_folds, 6.0)
            self._glUniform1f(self._u_prism, 0.0)
            self._glUniform1f(self._u_hue, 0.0)
            self._glUniform1f(self._u_flash, 0.0)
            self._glUniform1f(self._u_vig, 0.0)
            self._glUniform1f(self._u_trail_mix, 0.0)
            self._glUniform1f(self._u_shockwave, 0.0)
            self._glUniform1f(self._u_shock_amp, 0.0)

        self._glUniform1f(self._u_aspect, float(self._win_w) / float(max(1, self._win_h)))
        self._glUniform1f(self._u_xfade_alpha, self._xfade_alpha)
        self._glUniform1f(self._u_xfade_style, self._xfade_style)
        self._glUniform1f(self._u_mix_amt, self._mix_amt)
        self._glUniform1i(self._u_mix_mode, self._mix_mode)
        self._glUniform1f(self._u_kick, self._kick_env)
        self._glUniform1f(self._u_brain_level, self._brain_level)
        self._glUniform1f(self._u_mandala_amt, self._mandala_amt)

        self._glBindVertexArray(self._vao.value)
        self.gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        self._glBindVertexArray(0)
        self._glUseProgram(0)

        if self.enabled and self._trail_mix > 0.01:
            self._glActiveTexture(_GL_TEXTURE3)
            self.gl.glBindTexture(_GL_TEXTURE_2D, self._tex_trail.value)
            self.gl.glCopyTexSubImage2D(_GL_TEXTURE_2D, 0, 0, 0, 0, 0, self._win_w, self._win_h)
            self._has_trail = True
        self._glActiveTexture(_GL_TEXTURE0)

    def close(self) -> None:
        if not self._ready:
            return
        try:
            for tex in (self._tex_a, self._tex_b, self._tex_outgoing, self._tex_trail):
                if tex.value:
                    self.gl.glDeleteTextures(1, ctypes.byref(tex))
            if self._vao.value:
                self._glDeleteVertexArrays(1, ctypes.byref(self._vao))
            if self._prog:
                self._glDeleteProgram(self._prog)
        except Exception:
            pass
        self._ready = False
