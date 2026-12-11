"""Beat- & Drop-Synced ProjectM Festival VJ Visualizer.

Uses an isolated multi-process Dual-Deck architecture (Deck A & Deck B workers)
so shader compilation happens completely off the Display thread for lagless
45-60 FPS rendering, paired with:
  - Self-learning online drop & mix optimizer (vj_learner.py -> vj_brain.npz)
  - Background local Ollama recipe advisor (ollama_vj.py -> vj_knowledge.json)
  - 3-way in-memory preset fusion + live dual-deck GPU blending & drop shockwaves
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

from beatsync.audio_analyzer import AudioAnalyzer
from beatsync.dual_deck_host import DualDeckHost
from beatsync.media_monitor import BeatSyncConfig, MediaTrackMonitor
from beatsync.ollama_vj import OllamaVJAdvisor
from beatsync.preset_director import MOODS, PresetDirector, build_or_load_catalog
from beatsync.projectm_host import (
    KMOD_ALT,
    SDLK_1,
    SDLK_2,
    SDLK_3,
    SDLK_4,
    SDLK_5,
    SDLK_DOWN,
    SDLK_ESCAPE,
    SDLK_F11,
    SDLK_LEFT,
    SDLK_RETURN,
    SDLK_RIGHT,
    SDLK_SPACE,
    SDLK_UP,
    SDLK_d,
    SDLK_f,
    SDLK_h,
    SDLK_l,
    SDLK_m,
    SDLK_q,
    SDLK_v,
)
from beatsync.stage_vj import BLEND_MODES
from beatsync.vj_learner import SelfLearningVJBrain
from beatsync.wasapi_loopback import WasapiLoopbackCapture

EXIT_AUTO_HIDE = 42


def _log(msg: str) -> None:
    if sys.stdout is not None:
        print(msg, flush=True)


def _load_properties(prop_path: pathlib.Path) -> dict[str, str]:
    props: dict[str, str] = {}
    if not prop_path.exists():
        return props
    for raw in prop_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        props[k.strip()] = v.strip()
    return props


def _resolve_prop_path(raw: str, app_dir: pathlib.Path) -> pathlib.Path:
    expanded = raw.replace("${application.dir}", str(app_dir))
    p = pathlib.Path(expanded)
    return p if p.is_absolute() else (app_dir / p)


def main(argv: list[str] | None = None) -> int:
    root_dir = pathlib.Path(__file__).resolve().parent
    props = _load_properties(root_dir / "projectMSDL.properties")
    cfg_path = root_dir / "beatsync_config.json"
    cfg = BeatSyncConfig.load(cfg_path)

    default_w = int(float(props.get("window.width", "1280")))
    default_h = int(float(props.get("window.height", "720")))
    default_fs = cfg.start_fullscreen or (props.get("window.fullscreen", "false").lower() == "true")
    default_fps = int(float(props.get("projectM.fps", "60")))
    preset_dir = _resolve_prop_path(props.get("projectM.presetPath", "${application.dir}/presets"), root_dir)

    parser = argparse.ArgumentParser(description="Lagless self-learning ProjectM Festival VJ.")
    parser.add_argument("--fullscreen", action="store_true", default=default_fs)
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--width", type=int, default=default_w)
    parser.add_argument("--height", type=int, default=default_h)
    parser.add_argument("--fps", type=int, default=default_fps)
    parser.add_argument("--sensitivity", type=float, default=cfg.sensitivity)
    parser.add_argument("--min-beats", type=int, default=cfg.min_beats)
    parser.add_argument("--mood", choices=MOODS, default=cfg.mood)
    parser.add_argument("--auto-hide-seconds", type=int, default=0)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    fullscreen = False if args.windowed else args.fullscreen
    cache_path = root_dir / "preset_catalog.json"

    _log("Loading preset catalog & self-learning VJ brain...")
    catalog = build_or_load_catalog(root_dir, preset_dir, cache_path, force_rebuild=args.rebuild_index)
    if not catalog:
        return 1

    brain = SelfLearningVJBrain(root_dir)
    ollama = OllamaVJAdvisor(root_dir)
    ollama.probe_model(try_start=False)

    director = PresetDirector(
        catalog=catalog,
        mood=args.mood,
        min_phrase_beats=args.min_beats,
        hard_cuts_enabled=cfg.hard_cuts_enabled,
        root_dir=root_dir,
        brain=brain,
    )

    capture = WasapiLoopbackCapture()
    capture.start()

    analyzer = AudioAnalyzer(sample_rate=capture.sample_rate, sensitivity=args.sensitivity)
    analyzer.learned_drop_weights = brain.drop_w
    analyzer.learned_drop_bias = brain.drop_b

    media_monitor = MediaTrackMonitor(poll_interval=1.2)
    host = DualDeckHost(
        root_dir=root_dir,
        width=args.width,
        height=args.height,
        fullscreen=fullscreen,
        fps=args.fps,
        deck_w=854,
        deck_h=480,
        mesh_x=44,
        mesh_y=24,
    )
    host.set_beat_sensitivity(1.30 * args.sensitivity)
    host.stage_vj.enabled = cfg.stage_vj_enabled
    host.stage_vj.mandala_enabled = cfg.mandala_enabled

    now = time.monotonic()
    cmd = director.pick_initial(now)
    if cmd is not None:
        host.load_initial(root_dir / cmd.preset.path, preset_bytes=cmd.preset_bytes)

    # Pre-warm Deck B right away for dual blending & zero-lag drop cuts
    init_prep = director.prepare_standby_fusion(120.0, "mid", 0.5, ollama_recipe=ollama.current_recipe)
    if init_prep is not None:
        p_e, p_b, _ = init_prep
        host.preload_standby_async(root_dir / p_e.path, preset_bytes=p_b, keep_live=cfg.dual_mix_enabled)

    ctx_init = brain.build_context(120.0, "mid", 0.5, 0.1, 0.1, "GROOVE")
    cur_arm = brain.choose_mix_arm(ctx_init, "GROOVE", director.mood, ollama.current_recipe)

    pending_swap_gen: int | None = None
    pending_swap_smooth: bool = True
    pending_swap_dur: float = 1.0
    pending_radial: bool = False
    pending_swap_urgent: bool = False
    pending_ready_at: float = 0.0

    show_meter = (not args.quiet) and (sys.stdout is not None)
    last_title_update = 0.0
    last_meter_update = 0.0
    last_cfg_poll = 0.0
    last_ollama_req = now - 30.0
    last_cfg_mtime = cfg_path.stat().st_mtime if cfg_path.exists() else 0.0
    last_active_audio_at = now
    last_frame_time = now
    last_stagnation_poll = now  # stagnation sampling (every 2s)
    slow_preset_frames = 0
    target_dt = 1.0 / max(45, args.fps)
    running = True
    exit_code = 0

    try:
        while running:
            frame_p0 = time.perf_counter()
            now = time.monotonic()
            frame_dt = now - last_frame_time
            last_frame_time = now

            if (now - last_cfg_poll) >= 0.7:
                last_cfg_poll = now
                if cfg_path.exists():
                    mtime = cfg_path.stat().st_mtime
                    if mtime != last_cfg_mtime:
                        last_cfg_mtime = mtime
                        live_cfg = BeatSyncConfig.load(cfg_path)
                        old_mood = director.mood
                        director.set_mood(live_cfg.mood)
                        director.hard_cuts_enabled = live_cfg.hard_cuts_enabled
                        host.stage_vj.enabled = live_cfg.stage_vj_enabled
                        host.stage_vj.mandala_enabled = live_cfg.mandala_enabled
                        cfg.dual_mix_enabled = live_cfg.dual_mix_enabled
                        host.set_standby_live(cfg.dual_mix_enabled)
                        analyzer.set_sensitivity(live_cfg.sensitivity)
                        host.set_beat_sensitivity(1.30 * analyzer.sensitivity)
                        if live_cfg.mood != old_mood:
                            c = director.force_next(now, smooth=True, reason=f"MODE-{live_cfg.mood.upper()}")
                            if c:
                                pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                    root_dir / c.preset.path, c.preset_bytes
                                )
                                pending_swap_smooth = True
                                pending_swap_dur = 0.9
                                pending_radial = True
                                pending_swap_urgent = True
                                pending_ready_at = 0.0

            for ev_type, arg1, arg2 in host.poll_events():
                if ev_type == "quit":
                    running = False
                    break
                if ev_type == "dblclick":
                    host.toggle_fullscreen()
                elif ev_type == "lclick":
                    host.trigger_touch_ripple(arg1, arg2)
                elif ev_type == "rclick":
                    next_mood = MOODS[(MOODS.index(director.mood) + 1) % len(MOODS)]
                    director.set_mood(next_mood)
                    cfg = BeatSyncConfig.load(cfg_path)
                    cfg.mood = next_mood
                    cfg.save(cfg_path)
                    last_cfg_mtime = cfg_path.stat().st_mtime if cfg_path.exists() else last_cfg_mtime
                    c = director.force_next(now, smooth=True, reason=f"MODE-{next_mood.upper()}")
                    if c:
                        pending_swap_gen = host.load_on_standby_and_swap_when_ready(root_dir / c.preset.path, c.preset_bytes)
                        pending_swap_smooth = True
                        pending_swap_dur = 0.9
                        pending_radial = True
                        pending_swap_urgent = True
                        pending_ready_at = 0.0
                elif ev_type == "key":
                    sym, mod = arg1, arg2
                    if sym in (SDLK_ESCAPE, SDLK_q):
                        running = False
                        break
                    if sym in (SDLK_f, SDLK_F11) or (sym == SDLK_RETURN and (mod & KMOD_ALT)):
                        host.toggle_fullscreen()
                    elif sym in (SDLK_SPACE, SDLK_RIGHT):
                        brain.record_user_feedback(now, liked=False)
                        c = director.force_next(now, smooth=True, reason="MANUAL")
                        if c:
                            pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                root_dir / c.preset.path, c.preset_bytes
                            )
                            pending_swap_smooth = True
                            pending_swap_dur = 0.9
                            pending_radial = False
                            pending_swap_urgent = True
                            pending_ready_at = 0.0
                    elif sym == SDLK_LEFT:
                        c = director.force_previous(now)
                        if c:
                            pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                root_dir / c.preset.path, c.preset_bytes
                            )
                            pending_swap_smooth = True
                            pending_swap_dur = 0.9
                            pending_radial = False
                            pending_swap_urgent = True
                            pending_ready_at = 0.0
                    elif sym == SDLK_d:
                        brain.record_manual_drop(analyzer.latest.drop_features)
                        analyzer.learned_drop_weights = brain.drop_w
                        analyzer.learned_drop_bias = brain.drop_b
                        host.stage_vj.trigger_drop_fx()
                        if host.is_standby_ready():
                            host.switch_to_standby(smooth=False)
                        else:
                            c = director.force_next(now, smooth=False, reason="DROP-TEST", tiers=["drop"])
                            if c:
                                pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                    root_dir / c.preset.path, c.preset_bytes
                                )
                                pending_swap_smooth = False
                                pending_swap_urgent = True
                                pending_ready_at = 0.0
                    elif sym == SDLK_l:
                        locked = director.toggle_lock()
                        if locked:
                            brain.record_user_feedback(now, liked=True)
                    elif sym == SDLK_UP:
                        analyzer.set_sensitivity(analyzer.sensitivity + 0.15)
                        host.set_beat_sensitivity(1.30 * analyzer.sensitivity)
                    elif sym == SDLK_DOWN:
                        analyzer.set_sensitivity(analyzer.sensitivity - 0.15)
                        host.set_beat_sensitivity(1.30 * analyzer.sensitivity)
                    elif sym == SDLK_h:
                        show_meter = (not show_meter) and (sys.stdout is not None)
                    elif sym == SDLK_v:
                        host.stage_vj.enabled = not host.stage_vj.enabled
                        cfg = BeatSyncConfig.load(cfg_path)
                        cfg.stage_vj_enabled = host.stage_vj.enabled
                        cfg.save(cfg_path)
                        last_cfg_mtime = cfg_path.stat().st_mtime if cfg_path.exists() else last_cfg_mtime
                    elif sym == SDLK_m:
                        host.stage_vj.mandala_enabled = not host.stage_vj.mandala_enabled
                        cfg = BeatSyncConfig.load(cfg_path)
                        cfg.mandala_enabled = host.stage_vj.mandala_enabled
                        cfg.save(cfg_path)
                        last_cfg_mtime = cfg_path.stat().st_mtime if cfg_path.exists() else last_cfg_mtime
                    elif sym in (SDLK_1, SDLK_2, SDLK_3, SDLK_4, SDLK_5):
                        new_mood = MOODS[sym - SDLK_1]
                        director.set_mood(new_mood)
                        cfg = BeatSyncConfig.load(cfg_path)
                        cfg.mood = new_mood
                        cfg.save(cfg_path)
                        last_cfg_mtime = cfg_path.stat().st_mtime if cfg_path.exists() else last_cfg_mtime
                        c = director.force_next(now, smooth=True, reason=f"MODE-{new_mood.upper()}")
                        if c:
                            pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                root_dir / c.preset.path, c.preset_bytes
                            )
                            pending_swap_smooth = True
                            pending_swap_dur = 0.9
                            pending_radial = True

            if not running:
                break

            stereo = capture.drain_stereo()
            if stereo is not None:
                analyzer.set_sample_rate(capture.sample_rate)
                state = analyzer.process_stereo(stereo)
                host.push_audio_stereo(stereo)
            else:
                state = analyzer.advance_silence(frame_dt)

            # Continuous self-learning drop & synergy updates
            brain.observe_audio(
                now_sec=now,
                sub_bass=state.sub_bass,
                energy_level=state.energy_level,
                is_drop=state.is_drop,
                drop_feats=state.drop_features,
                musical_state=state.musical_state,
            )
            analyzer.learned_drop_weights = brain.drop_w
            analyzer.learned_drop_bias = brain.drop_b
            brain.observe_frame_eval(now, host.active_worker_fps(), state.energy_level)

            # Visual stagnation poll every 2s: teach brain which presets loop visually
            if (now - last_stagnation_poll) >= 2.0 and director.current is not None:
                last_stagnation_poll = now
                stag = host.active_stagnation_score()
                brain.record_visual_stagnation(director.current.path, stag)

            if state.musical_state != "SILENT":
                last_active_audio_at = now
            elif args.auto_hide_seconds > 0 and (now - last_active_audio_at) >= args.auto_hide_seconds:
                _log("\n[AUTO-HIDE] Music stopped; returning to system tray.")
                exit_code = EXIT_AUTO_HIDE
                break

            track_changed, now_playing = media_monitor.check_track_change(now)
            song_changed = state.is_song_change or (track_changed and state.musical_state != "SILENT")
            if song_changed:
                brain.record_song_seen()

            # Async Ollama creative recipe update (every ~45s or new track, zero video block)
            if (song_changed or (now - last_ollama_req) >= 45.0) and state.musical_state != "SILENT":
                last_ollama_req = now
                ollama.request_recipe_async(
                    track_label=now_playing or "",
                    bpm=state.bpm,
                    tempo_band=state.tempo_band,
                    energy_level=state.energy_level,
                    mood=director.mood,
                    top_arms=brain.top_learned_summary(3),
                )

            if state.musical_state == "BUILDUP" and state.is_beat and state.buildup_progress >= 0.30:
                host.trigger_touch_ripple(int(host._draw_w * 0.5), int(host._draw_h * 0.5))

            # Complete background standby compile cleanly aligned ON the next musical beat
            if pending_swap_gen is not None and host.is_standby_ready():
                stb_ms = host.standby_shader_ms()
                if stb_ms > 20.0 and getattr(director, "_preflight_retries", 0) < 2:
                    director._preflight_retries = getattr(director, "_preflight_retries", 0) + 1
                    if getattr(director, "_pending_target_path", None):
                        brain.preset_fps_scores[director._pending_target_path] = round(1000.0 / max(stb_ms, 1.0), 1)
                    pending_swap_gen = None
                    pending_ready_at = 0.0
                    director.standby_entry = None
                    c_fast = director.force_next(now, smooth=pending_swap_smooth, reason="FAST-RETRY")
                    if c_fast:
                        director._pending_target_path = c_fast.preset.path
                        pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                            root_dir / c_fast.preset.path, c_fast.preset_bytes
                        )
                else:
                    if pending_ready_at <= 0.0:
                        pending_ready_at = now
                    on_beat_win = (
                        state.is_beat
                        or state.beat_phase <= 0.12
                        or state.beat_phase >= 0.88
                        or state.musical_state == "SILENT"
                    )
                    if pending_swap_urgent or on_beat_win or (now - pending_ready_at) >= 0.65:
                        director._preflight_retries = 0
                        host.switch_to_standby(
                            smooth=pending_swap_smooth,
                            soft_duration=pending_swap_dur,
                            radial_wipe=pending_radial,
                        )
                        pending_swap_gen = None
                        pending_ready_at = 0.0
                        pending_swap_urgent = False
                        director.standby_entry = None
                        slow_preset_frames = 0
            elif pending_swap_gen is None and host.is_standby_ready() and director.standby_entry is not None:
                stb_ms = host.standby_shader_ms()
                if stb_ms > 20.0 and getattr(director, "_preflight_retries", 0) < 2:
                    director._preflight_retries = getattr(director, "_preflight_retries", 0) + 1
                    brain.preset_fps_scores[director.standby_entry.path] = round(1000.0 / max(stb_ms, 1.0), 1)
                    director.standby_entry = None
                    host.set_standby_live(False)

            # Auto-evict any active preset whose GPU render time exceeds 11.5ms/frame (>0.3s)
            if (
                pending_swap_gen is None
                and not director.locked
                and director.current is not None
                and (now - director._last_switch_time) >= 1.5
                and state.musical_state != "SILENT"
            ):
                if host.active_work_ms() > 11.5:
                    slow_preset_frames += 1
                    if slow_preset_frames >= 18:
                        brain.preset_fps_scores[director.current.path] = 24.0
                        slow_preset_frames = 0
                        c = director.force_next(now, smooth=True, reason="AUTO-LAG-EVICT")
                        if c:
                            pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                                root_dir / c.preset.path, c.preset_bytes
                            )
                            pending_swap_smooth = True
                            pending_swap_dur = 0.7
                            pending_radial = False
                            pending_swap_urgent = False
                            pending_ready_at = 0.0
                else:
                    slow_preset_frames = max(0, slow_preset_frames - 1)

            decision = director.decide_transition(
                musical_state=state.musical_state,
                is_beat=state.is_beat,
                is_drop=state.is_drop,
                bpm=state.bpm,
                beat_strength=state.beat_strength,
                now_sec=now,
                is_song_change=song_changed,
                is_breakdown=state.is_breakdown,
                buildup_progress=state.buildup_progress,
                is_tempo_cross=state.is_tempo_cross,
                tempo_band=state.tempo_band,
                energy_level=state.energy_level,
                beat_phase=state.beat_phase,
            )
            if decision is not None:
                ctx = brain.build_context(
                    state.bpm, state.tempo_band, state.energy_level, state.sub_bass, state.high, state.musical_state
                )
                cur_arm = brain.choose_mix_arm(ctx, state.musical_state, director.mood, ollama.current_recipe)
                brain.start_transition_eval(
                    now_sec=now,
                    ctx=ctx,
                    arm=cur_arm,
                    energy_level=state.energy_level,
                    base_reactivity=decision.preset.reactivity,
                    preset_path=decision.preset.path,
                )

                if decision.from_standby and host.is_standby_ready():
                    host.switch_to_standby(
                        smooth=decision.smooth,
                        soft_duration=decision.soft_duration,
                        radial_wipe=(decision.reason in ("NEW-SONG", "TEMPO-CROSS", "BEAT-SURGE")),
                    )
                    pending_swap_gen = None
                    pending_ready_at = 0.0
                    pending_swap_urgent = False
                elif decision.from_standby and host._deck_expected_gen[1 - host._active_idx] > 0:
                    # Wait cleanly for already-compiling standby instead of restarting load
                    pending_swap_gen = host._deck_expected_gen[1 - host._active_idx]
                    pending_swap_smooth = decision.smooth
                    pending_swap_dur = decision.soft_duration
                    pending_radial = decision.reason in ("NEW-SONG", "TEMPO-CROSS", "BEAT-SURGE")
                    pending_swap_urgent = decision.reason == "DROP"
                    pending_ready_at = 0.0
                else:
                    # Background compile so display loop stays 100% lagless
                    director._pending_target_path = decision.preset.path
                    pending_swap_gen = host.load_on_standby_and_swap_when_ready(
                        root_dir / decision.preset.path,
                        decision.preset_bytes,
                    )
                    pending_swap_smooth = decision.smooth
                    pending_swap_dur = decision.soft_duration
                    pending_radial = decision.reason in ("NEW-SONG", "TEMPO-CROSS", "BEAT-SURGE")
                    pending_swap_urgent = decision.reason == "DROP"
                    pending_ready_at = 0.0

                cut_type = "HARD CUT" if not decision.smooth else f"GPU MORPH {decision.soft_duration:.2f}s"
                mix_tag = f" + {decision.accent_name}" if decision.accent_name else ""
                _log(
                    f"\n[{decision.reason} | {cut_type} | {state.bpm:.0f} BPM ({state.tempo_band}) | {cur_arm.blend_mode}] "
                    f"{decision.preset.category} - {decision.preset.name}{mix_tag}"
                )
            elif (
                pending_swap_gen is None
                and (now - director._last_switch_time) >= 0.4
                and not host.is_standby_compiling()
                and (not host.is_standby_ready() or director.standby_entry is None)
                and not state.is_drop
            ):
                bg_item = director.take_bg_prepared()
                if bg_item is not None:
                    prep_entry, prep_bytes, _, _ = bg_item
                    host.preload_standby_async(
                        root_dir / prep_entry.path,
                        preset_bytes=prep_bytes,
                        keep_live=cfg.dual_mix_enabled,
                    )
                else:
                    director.start_bg_prepare(
                        bpm=state.bpm,
                        tempo_band=state.tempo_band,
                        energy_level=state.energy_level,
                        state=(state.musical_state if state.musical_state in ("DROP", "PEAK", "GROOVE", "CHILL") else "GROOVE"),
                        prefer_accent_cat=cur_arm.prefer_accent_cat,
                        ollama_recipe=ollama.current_recipe,
                    )

            # Live dual-deck blending amount when standby deck is warm, active, and within GPU headroom
            dual_mix = 0.0
            if cfg.dual_mix_enabled and host._dual_headroom_ok and host.is_standby_ready() and pending_swap_gen is None:
                if state.musical_state in ("DROP", "PEAK"):
                    dual_mix = 0.42
                elif state.musical_state == "BUILDUP":
                    dual_mix = 0.25 + 0.25 * state.buildup_progress
                elif state.musical_state == "GROOVE":
                    dual_mix = 0.28
                elif state.musical_state == "CHILL":
                    dual_mix = 0.20

            brain_level, brain_stage = brain.learning_progress(len(ollama.recipes_by_signature))
            mix_idx = BLEND_MODES.index(cur_arm.blend_mode) if cur_arm.blend_mode in BLEND_MODES else 0
            host.stage_vj.update(
                dt=frame_dt,
                musical_state=state.musical_state,
                mood=director.mood,
                bpm=state.bpm,
                is_beat=state.is_beat,
                is_drop=state.is_drop,
                sub_bass=state.sub_bass,
                mid=state.mid,
                high=state.high,
                energy_level=state.energy_level,
                buildup_progress=state.buildup_progress,
                dual_mix_target=dual_mix,
                mix_mode_idx=mix_idx,
                fx_intensity=cur_arm.fx_intensity,
                brain_level=brain_level,
                beat_phase=state.beat_phase,
                bar_beat=state.bar_beat,
            )
            host.render_frame(mood=director.mood)
            host.pace_frame(frame_p0, target_dt)

            if (now - last_title_update) >= 0.45 and director.current is not None:
                last_title_update = now
                lock_tag = " [LOCKED]" if director.locked else ""
                track_tag = f" | {now_playing}" if now_playing else ""
                p = director.current
                e_fps = host.effective_fps()
                host.set_title(
                    f"[{state.musical_state} | {state.bpm:.0f} BPM | {e_fps:.0f} FPS | AI:{brain_stage} | {director.mood.upper()}{lock_tag}] "
                    f"{p.category}: {p.name} [{cur_arm.blend_mode}]{track_tag}"
                )

            if show_meter and (now - last_meter_update) >= 0.14:
                last_meter_update = now
                bars = int(min(12, state.energy_level * 12))
                meter = "#" * bars + "-" * (12 - bars)
                beat_dot = "*" if state.is_beat else " "
                sys.stdout.write(
                    f"\r[{state.musical_state:<7}] {state.bpm:5.1f} BPM {beat_dot} "
                    f"[{meter}] fps={host.effective_fps():4.1f} work={host.active_work_ms():4.1f}ms drops_lrn={brain.drop_updates} "
                )
                sys.stdout.flush()
    finally:
        brain.save(sync=True)
        host.close()
        capture.stop()
        _log("\nSaved learned brain & exited cleanly.")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
