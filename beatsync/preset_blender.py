"""3-Way In-Memory MilkDrop (.milk) Preset Fusion & BPM Motion Modulator.

Creates virtually infinite unique presets on the fly in RAM from the 9,727-preset
library by combining:
  - Preset A: Warp shader + primary motion field
  - Preset B: Active custom waveforms & shapes (brightened for visibility)
  - Preset C: Echo/mirror orientation + per-pixel spatial distortion mutation
  - Live BPM-locked zoom/rot oscillation synced to the playing track
"""

from __future__ import annotations

import math
import pathlib
import random
import re


_RE_SECTION = re.compile(r"^\[(preset\d+)\]\s*$", re.IGNORECASE)
_RE_PER_FRAME = re.compile(r"^per_frame_(\d+)\s*=(.*)$")
_RE_PER_PIXEL = re.compile(r"^per_pixel_(\d+)\s*=(.*)$")
_RE_WAVE_BLOCK = re.compile(r"^(wavecode_(\d+)_.*|wave_(\d+)_.*)$")
_RE_SHAPE_BLOCK = re.compile(r"^(shapecode_(\d+)_.*|shape_(\d+)_.*)$")
_RE_ENABLED = re.compile(r"^(wavecode|shapecode)_(\d+)_enabled\s*=\s*([01])")


def _extract_wave_and_shape_lines(lines: list[str]) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    waves: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    shapes: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    wave_enabled: set[int] = set()
    shape_enabled: set[int] = set()

    for line in lines:
        m_en = _RE_ENABLED.match(line)
        if m_en:
            kind, idx_s, val = m_en.group(1), int(m_en.group(2)), m_en.group(3)
            if val == "1":
                (wave_enabled if kind == "wavecode" else shape_enabled).add(idx_s)
        mw = _RE_WAVE_BLOCK.match(line)
        if mw:
            idx = int(mw.group(2) if mw.group(2) is not None else mw.group(3))
            if idx in waves:
                waves[idx].append(line)
            continue
        ms = _RE_SHAPE_BLOCK.match(line)
        if ms:
            idx = int(ms.group(2) if ms.group(2) is not None else ms.group(3))
            if idx in shapes:
                shapes[idx].append(line)

    active_waves = {k: v for k, v in waves.items() if k in wave_enabled and v}
    active_shapes = {k: v for k, v in shapes.items() if k in shape_enabled and v}
    return active_waves, active_shapes


def _extract_per_pixel_lines(lines: list[str]) -> list[str]:
    return [ln for ln in lines if _RE_PER_PIXEL.match(ln)]


def _remap_block(lines: list[str], prefix: str, old_idx: int, new_idx: int) -> list[str]:
    if old_idx == new_idx:
        return list(lines)
    out: list[str] = []
    p_code = f"{prefix}code_{old_idx}_"
    p_item = f"{prefix}_{old_idx}_"
    n_code = f"{prefix}code_{new_idx}_"
    n_item = f"{prefix}_{new_idx}_"
    for line in lines:
        if line.startswith(p_code):
            out.append(n_code + line[len(p_code) :])
        elif line.startswith(p_item):
            out.append(n_item + line[len(p_item) :])
        else:
            out.append(line)
    return out


def fuse_milk_presets(
    base_path: pathlib.Path,
    accent_path: pathlib.Path | None,
    bpm: float,
    energy_level: float = 0.5,
    mood: str = "psychedelic",
    mutation_path: pathlib.Path | None = None,
) -> bytes:
    """3-Way fuse Base A + Wave/Shape B + Echo/Motion Mutation C + BPM-locked equations."""
    base_lines = base_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    if accent_path is None or accent_path == base_path or not accent_path.exists():
        return _inject_bpm_motion(base_lines, bpm, energy_level, mood, boost_waves=False).encode(
            "utf-8", errors="ignore"
        )

    accent_lines = accent_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    base_waves, base_shapes = _extract_wave_and_shape_lines(base_lines)
    acc_waves, acc_shapes = _extract_wave_and_shape_lines(accent_lines)

    graft_lines: list[str] = []
    remove_wave_slots: set[int] = set()
    remove_shape_slots: set[int] = set()

    if acc_waves:
        free_w = [i for i in range(4) if i not in base_waves] or [3, 2]
        chosen_w = list(acc_waves.keys())
        random.shuffle(chosen_w)
        for src_idx, dst_idx in zip(chosen_w[:2], free_w):
            remove_wave_slots.add(dst_idx)
            graft_lines.extend(_remap_block(acc_waves[src_idx], "wave", src_idx, dst_idx))

    if acc_shapes:
        free_s = [i for i in range(4) if i not in base_shapes] or [3, 2]
        chosen_s = list(acc_shapes.keys())
        random.shuffle(chosen_s)
        for src_idx, dst_idx in zip(chosen_s[:2], free_s):
            remove_shape_slots.add(dst_idx)
            graft_lines.extend(_remap_block(acc_shapes[src_idx], "shape", src_idx, dst_idx))

    # Optional 3rd preset spatial per_pixel mutation when base has no per_pixel shader equations
    base_pp = _extract_per_pixel_lines(base_lines)
    extra_pp: list[str] = []
    if not base_pp and mutation_path is not None and mutation_path.exists() and mutation_path != base_path:
        mut_lines = mutation_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        mut_pp = _extract_per_pixel_lines(mut_lines)
        if mut_pp and len(mut_pp) <= 18:
            extra_pp = mut_pp

    echo_orient = random.choice([0, 1, 2, 3]) if mood in ("psychedelic", "party") else None
    merged_lines: list[str] = []
    for line in base_lines:
        mw = _RE_WAVE_BLOCK.match(line)
        if mw:
            idx = int(mw.group(2) if mw.group(2) is not None else mw.group(3))
            if idx in remove_wave_slots:
                continue
        ms = _RE_SHAPE_BLOCK.match(line)
        if ms:
            idx = int(ms.group(2) if ms.group(2) is not None else ms.group(3))
            if idx in remove_shape_slots:
                continue
        if graft_lines:
            if line.startswith("bAdditiveWaves="):
                merged_lines.append("bAdditiveWaves=1")
                continue
            if line.startswith("bMaximizeWaveColor="):
                merged_lines.append("bMaximizeWaveColor=1")
                continue
            if line.startswith("fWaveAlpha="):
                try:
                    val = float(line.split("=", 1)[1])
                    if val < 0.35:
                        merged_lines.append("fWaveAlpha=0.550")
                        continue
                except Exception:
                    pass
        if echo_orient is not None and line.startswith("nVideoEchoOrientation="):
            merged_lines.append(f"nVideoEchoOrientation={echo_orient}")
            continue
        merged_lines.append(line)

    merged_lines.extend(graft_lines)
    merged_lines.extend(extra_pp)
    final_text = _inject_bpm_motion(merged_lines, bpm, energy_level, mood, boost_waves=bool(graft_lines))
    return final_text.encode("utf-8", errors="ignore")


def _inject_bpm_motion(
    lines: list[str],
    bpm: float,
    energy_level: float,
    mood: str,
    boost_waves: bool,
) -> str:
    """Append clean tempo-locked per_frame modulation synced to current song BPM."""
    max_pf = 0
    insert_idx = len(lines)
    in_preset = False

    for i, line in enumerate(lines):
        if _RE_SECTION.match(line):
            in_preset = True
        mpf = _RE_PER_FRAME.match(line)
        if mpf:
            max_pf = max(max_pf, int(mpf.group(1)))
            insert_idx = i + 1
        elif in_preset and (line.startswith("per_pixel_") or line.startswith("warp_1") or line.startswith("comp_1")):
            if insert_idx == len(lines):
                insert_idx = i

    beat_rad = 2.0 * math.pi * max(48.0, min(205.0, bpm)) / 60.0
    amp = 0.0045 if mood == "psychedelic" else (0.006 if mood == "party" else 0.0025)
    amp *= 0.75 + 0.55 * max(0.0, min(1.0, energy_level))

    pf_lines = [
        f"per_frame_{max_pf + 1}=zoom = zoom + {amp:.4f}*sin(time*{beat_rad:.3f})*min(1.8, bass_att);",
        f"per_frame_{max_pf + 2}=rot = rot + {amp * 0.70:.4f}*cos(time*{beat_rad * 0.5:.3f})*min(1.6, mid_att);",
    ]
    if boost_waves:
        pf_lines.append(f"per_frame_{max_pf + 3}=wave_a = max(wave_a, 0.35 + 0.35*min(1.5, bass_att));")

    out = list(lines)
    out[insert_idx:insert_idx] = pf_lines
    return "\n".join(out) + "\n"
