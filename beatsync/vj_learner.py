"""Self-learning online ML engine for beat-drop detection & preset mix optimization.

Trains continuously during playback without user labeling:
  1. DropLearner: 12-feature online logistic SGD model that self-calibrates
     drop detection from post-onset bass sustain, missed sustained drops,
     false-alarm decays, and optional user drop/skip signals.
  2. MixBandit: contextual ridge/UCB bandit scoring (base_category, accent_category,
     gpu_blend_mode, fx_intensity) using render FPS, audio-energy alignment,
     and user locks/skips.
Persists weights & non-repeating preset memory across sessions in vj_brain.npz
and vj_memory.json.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import json
import pathlib
import random
import threading
import numpy as np

from beatsync.stage_vj import BLEND_MODES


_DROP_FEAT_DIM = 12
_CTX_DIM = 6


@dataclass(slots=True)
class MixArm:
    blend_mode: str
    fx_intensity: float
    prefer_accent_cat: str


@dataclass(slots=True)
class PendingEval:
    ctx: np.ndarray
    arm_key: str
    preset_path: str
    started_at: float
    target_energy: float
    base_reactivity: float
    fps_samples: list[float]
    energy_samples: list[float]


@dataclass(slots=True)
class PendingDropCheck:
    feats: np.ndarray
    triggered_at: float
    pre_sub: float
    was_fired: bool
    sub_samples: list[float]


class SelfLearningVJBrain:
    """Online self-learning drop classifier + contextual preset/blend bandit."""

    def __init__(self, root_dir: pathlib.Path) -> None:
        self.root_dir = root_dir.resolve()
        self.brain_path = self.root_dir / "vj_brain.npz"
        self.memory_path = self.root_dir / "vj_memory.json"

        # 1. Online Logistic SGD for Drop detection (initialized with sensible physical priors)
        self.drop_w = np.array(
            [0.55, 0.35, 0.45, 0.35, 0.30, 0.85, 0.70, 0.30, 0.20, 0.25, 0.05, 0.40],
            dtype=np.float32,
        )
        self.drop_b: float = -3.10

        # 2. Contextual Bandit linear weights per arm_key -> (w[CTX_DIM], count, avg_reward)
        self.arm_weights: dict[str, np.ndarray] = {}
        self.arm_counts: dict[str, int] = {}
        self.arm_rewards: dict[str, float] = {}

        # Long-term non-repeat & preset speed memory (persisted across days)
        self.recent_paths: collections.deque[str] = collections.deque(maxlen=1500)
        self.recent_pairs: collections.deque[str] = collections.deque(maxlen=1500)
        self.preset_fps_scores: dict[str, float] = {}
        # Visual stagnation / loop-pattern memory: EMA of frame-diff stagnation score (0=still, 1=lively)
        self.preset_loop_scores: dict[str, float] = {}

        # Session learning telemetry
        self.drop_updates: int = 0
        self.mix_updates: int = 0
        self.songs_seen: int = 0
        self.avg_synergy: float = 0.75

        self._pending_eval: PendingEval | None = None
        self._pending_drops: list[PendingDropCheck] = []
        self._recent_peak_feats: collections.deque[tuple[float, np.ndarray, float]] = collections.deque(maxlen=40)
        self._missed_drop_cooldown_until: float = 0.0
        self._save_lock = threading.Lock()
        self._save_in_flight: bool = False

        self._load()

    def _load(self) -> None:
        if self.brain_path.exists():
            try:
                data = np.load(self.brain_path, allow_pickle=False)
                if "drop_w" in data and data["drop_w"].shape == (_DROP_FEAT_DIM,):
                    self.drop_w = data["drop_w"].astype(np.float32)
                if "drop_b" in data:
                    self.drop_b = float(data["drop_b"])
                if "arm_keys" in data and "arm_w" in data and "arm_stats" in data:
                    keys = [str(k) for k in data["arm_keys"].tolist()]
                    ws = data["arm_w"]
                    stats = data["arm_stats"]
                    for i, k in enumerate(keys):
                        self.arm_weights[k] = ws[i].astype(np.float32)
                        self.arm_counts[k] = int(stats[i, 0])
                        self.arm_rewards[k] = float(stats[i, 1])
            except Exception:
                pass

        if self.memory_path.exists():
            try:
                mem = json.loads(self.memory_path.read_text(encoding="utf-8"))
                # NOTE: recent_paths / recent_pairs are intentionally NOT restored across sessions.
                # Each session starts with a completely fresh playlist so no preset can be "stuck"
                # from a previous run. Only quality signals (fps_scores, loop_scores) persist.
                self.preset_fps_scores = {
                    str(k): float(v) for k, v in mem.get("preset_fps_scores", {}).items()
                }
                self.preset_loop_scores = {
                    str(k): float(v) for k, v in mem.get("preset_loop_scores", {}).items()
                }
                self.drop_updates = int(mem.get("drop_updates", 0))
                self.mix_updates = int(mem.get("mix_updates", 0))
                self.songs_seen = int(mem.get("songs_seen", 0))
                self.avg_synergy = float(mem.get("avg_synergy", 0.75))
            except Exception:
                pass

    def save(self, sync: bool = False) -> None:
        """Persist brain weights & memory (background thread by default to prevent frame drops)."""
        try:
            keys = sorted(self.arm_weights.keys())
            if keys:
                ws = np.stack([self.arm_weights[k] for k in keys], axis=0).astype(np.float32)
                stats = np.array(
                    [[self.arm_counts.get(k, 0), self.arm_rewards.get(k, 0.0)] for k in keys],
                    dtype=np.float32,
                )
            else:
                ws = np.zeros((0, _CTX_DIM), dtype=np.float32)
                stats = np.zeros((0, 2), dtype=np.float32)

            drop_w_c = self.drop_w.copy()
            drop_b_c = float(self.drop_b)
            mem_json = json.dumps(
                {
                    "recent_paths": list(self.recent_paths),
                    "recent_pairs": list(self.recent_pairs),
                    "preset_fps_scores": dict(self.preset_fps_scores),
                    "preset_loop_scores": dict(self.preset_loop_scores),
                    "drop_updates": self.drop_updates,
                    "mix_updates": self.mix_updates,
                    "songs_seen": self.songs_seen,
                    "avg_synergy": round(self.avg_synergy, 4),
                },
                separators=(",", ":"),
            )
        except Exception:
            return

        def _flush() -> None:
            try:
                with self._save_lock:
                    np.savez(
                        self.brain_path,
                        drop_w=drop_w_c,
                        drop_b=np.array(drop_b_c, dtype=np.float32),
                        arm_keys=np.array(keys),
                        arm_w=ws,
                        arm_stats=stats,
                    )
                    self.memory_path.write_text(mem_json, encoding="utf-8")
            except Exception:
                pass
            finally:
                self._save_in_flight = False

        if sync:
            _flush()
        elif not self._save_in_flight:
            self._save_in_flight = True
            threading.Thread(target=_flush, daemon=True).start()

    @staticmethod
    def build_context(bpm: float, tempo_band: str, energy_level: float, sub_bass: float, high: float, state: str) -> np.ndarray:
        t_id = 0.0 if tempo_band == "slow" else (1.0 if tempo_band == "fast" else 0.5)
        s_id = 1.0 if state in ("DROP", "PEAK") else (0.6 if state == "BUILDUP" else (0.2 if state == "CHILL" else 0.45))
        return np.array(
            [
                1.0,
                float(np.clip(bpm / 200.0, 0.2, 1.0)),
                t_id,
                float(np.clip(energy_level, 0.0, 1.0)),
                float(np.clip(sub_bass / max(high, 1e-3), 0.0, 4.0)) / 4.0,
                s_id,
            ],
            dtype=np.float32,
        )

    def _update_drop_sgd(self, feats: np.ndarray, label: float, lr: float = 0.05) -> None:
        if feats.shape != (_DROP_FEAT_DIM,):
            return
        z = float(np.dot(self.drop_w, feats) + self.drop_b)
        p = 1.0 / (1.0 + float(np.exp(-np.clip(z, -12.0, 12.0))))
        err = float(label) - p
        self.drop_w = np.clip(self.drop_w + lr * err * feats - 0.0005 * self.drop_w, -2.5, 4.0).astype(np.float32)
        self.drop_b = float(np.clip(self.drop_b + lr * err, -6.0, 0.5))
        self.drop_updates += 1

    def observe_audio(
        self,
        now_sec: float,
        sub_bass: float,
        energy_level: float,
        is_drop: bool,
        drop_feats: tuple[float, ...],
        musical_state: str,
    ) -> None:
        """Self-supervised drop observation: reinforces real drops, prunes false alarms, discovers missed drops."""
        if len(drop_feats) == _DROP_FEAT_DIM:
            f_arr = np.asarray(drop_feats, dtype=np.float32)
            # Keep salient peak feature moments in a 2.5s lookback window
            if f_arr[0] >= 1.25 or f_arr[7] >= 1.2:
                self._recent_peak_feats.append((now_sec, f_arr, sub_bass))

            if is_drop:
                self._pending_drops.append(
                    PendingDropCheck(
                        feats=f_arr,
                        triggered_at=now_sec,
                        pre_sub=max(1e-4, sub_bass / max(f_arr[0], 1.0)),
                        was_fired=True,
                        sub_samples=[sub_bass],
                    )
                )
            elif (
                musical_state == "GROOVE"
                and now_sec >= self._missed_drop_cooldown_until
                and f_arr[0] >= 1.55
                and f_arr[3] >= 1.18
                and len(self._recent_peak_feats) >= 3
            ):
                # Potential missed drop onset -> evaluate if high bass sustains over next 1.6s
                self._missed_drop_cooldown_until = now_sec + 5.0
                self._pending_drops.append(
                    PendingDropCheck(
                        feats=f_arr,
                        triggered_at=now_sec,
                        pre_sub=max(1e-4, sub_bass / max(f_arr[0], 1.0)),
                        was_fired=False,
                        sub_samples=[sub_bass],
                    )
                )

        # Evaluate pending drop checks after 1.6s
        still_pending: list[PendingDropCheck] = []
        for chk in self._pending_drops:
            chk.sub_samples.append(sub_bass)
            if (now_sec - chk.triggered_at) >= 1.6:
                sustained_sub = float(np.mean(chk.sub_samples))
                if chk.was_fired:
                    label = 1.0 if sustained_sub >= chk.pre_sub * 1.15 else 0.0
                    self._update_drop_sgd(chk.feats, label=label, lr=0.04)
                else:
                    # Only treat as missed drop if bass strongly sustained without decaying
                    if sustained_sub >= chk.pre_sub * 1.45:
                        self._update_drop_sgd(chk.feats, label=1.0, lr=0.05)
            else:
                still_pending.append(chk)
        self._pending_drops = still_pending

    def record_manual_drop(self, drop_feats: tuple[float, ...]) -> None:
        if len(drop_feats) == _DROP_FEAT_DIM:
            self._update_drop_sgd(np.asarray(drop_feats, dtype=np.float32), label=1.0, lr=0.14)
            self.save()

    def choose_mix_arm(
        self,
        ctx: np.ndarray,
        musical_state: str,
        mood: str,
        ollama_recipe: dict | None = None,
    ) -> MixArm:
        """Pick GPU blend mode + FX intensity + accent category via contextual bandit + Ollama guidance."""
        accent_choices = ("Waveform", "Sparkle", "Supernova", "Dancer", "Particles")
        if mood == "chill":
            fx_opts = (0.65, 0.85)
            blend_opts = ("screen", "radial_mix")
        elif musical_state in ("DROP", "PEAK"):
            fx_opts = (1.15, 1.35)
            blend_opts = BLEND_MODES
        else:
            fx_opts = (0.95, 1.15)
            blend_opts = ("screen", "prism_diff", "beat_pulse", "radial_mix")

        # Build candidate arms (or prioritize Ollama recipe's recommended blend/accent)
        pref_blend = (ollama_recipe or {}).get("blend_mode")
        pref_accents = (ollama_recipe or {}).get("accent_categories") or []

        candidates: list[MixArm] = []
        for b in blend_opts:
            for fx in fx_opts:
                acc = random.choice(pref_accents) if (pref_accents and random.random() < 0.65) else random.choice(accent_choices)
                candidates.append(MixArm(blend_mode=b, fx_intensity=fx, prefer_accent_cat=acc))

        # 18% exploration so mixes stay surprising and continually learn new pairs
        if random.random() < 0.18:
            chosen = random.choice(candidates)
        else:
            best_score = -1e9
            chosen = candidates[0]
            for arm in candidates:
                key = f"{arm.blend_mode}|{arm.fx_intensity:.2f}|{arm.prefer_accent_cat}"
                w = self.arm_weights.get(key)
                n = self.arm_counts.get(key, 0)
                pred = float(np.dot(w, ctx)) if w is not None else 0.5
                ucb = 0.25 / np.sqrt(1.0 + n)
                ollama_bonus = 0.15 if pref_blend and arm.blend_mode == pref_blend else 0.0
                score = pred + ucb + ollama_bonus
                if score > best_score:
                    best_score = score
                    chosen = arm
        return chosen

    def start_transition_eval(
        self,
        now_sec: float,
        ctx: np.ndarray,
        arm: MixArm,
        energy_level: float,
        base_reactivity: float,
        preset_path: str = "",
    ) -> None:
        if self._pending_eval is not None:
            self._finish_eval(explicit_reward=0.0)
        key = f"{arm.blend_mode}|{arm.fx_intensity:.2f}|{arm.prefer_accent_cat}"
        self._pending_eval = PendingEval(
            ctx=ctx,
            arm_key=key,
            preset_path=preset_path,
            started_at=now_sec,
            target_energy=energy_level,
            base_reactivity=base_reactivity,
            fps_samples=[],
            energy_samples=[energy_level],
        )

    def observe_frame_eval(self, now_sec: float, worker_fps: float, energy_level: float) -> None:
        ev = self._pending_eval
        if ev is None:
            return
        if worker_fps > 1.0:
            ev.fps_samples.append(worker_fps)
        ev.energy_samples.append(energy_level)
        if (now_sec - ev.started_at) >= 7.0:
            self._finish_eval(explicit_reward=0.0)

    def record_user_feedback(self, now_sec: float, liked: bool) -> None:
        if self._pending_eval is None:
            return
        if liked:
            self._finish_eval(explicit_reward=1.8)
        elif (now_sec - self._pending_eval.started_at) <= 7.0:
            self._finish_eval(explicit_reward=-1.3)

    def _finish_eval(self, explicit_reward: float) -> None:
        ev = self._pending_eval
        self._pending_eval = None
        if ev is None:
            return

        avg_fps = float(np.mean(ev.fps_samples)) if ev.fps_samples else 45.0
        if ev.preset_path and ev.fps_samples:
            old_fps = self.preset_fps_scores.get(ev.preset_path, avg_fps)
            self.preset_fps_scores[ev.preset_path] = round(0.5 * old_fps + 0.5 * avg_fps, 1)
            if len(self.preset_fps_scores) > 2000:
                self.preset_fps_scores.pop(next(iter(self.preset_fps_scores)))
        fps_score = 0.55 if avg_fps >= 42.0 else (-0.8 if avg_fps < 28.0 else 0.15)
        avg_en = float(np.mean(ev.energy_samples)) if ev.energy_samples else ev.target_energy
        synergy = 1.0 - abs(avg_en - ev.base_reactivity)
        reward = float(np.clip(0.5 * synergy + fps_score + explicit_reward, -1.5, 2.5))

        w = self.arm_weights.get(ev.arm_key)
        if w is None:
            w = np.zeros(_CTX_DIM, dtype=np.float32)
            w[0] = 0.5
        pred = float(np.dot(w, ev.ctx))
        err = reward - pred
        w = np.clip(w + 0.08 * err * ev.ctx - 0.001 * w, -2.0, 2.5).astype(np.float32)
        self.arm_weights[ev.arm_key] = w
        n = self.arm_counts.get(ev.arm_key, 0) + 1
        old_avg = self.arm_rewards.get(ev.arm_key, reward)
        self.arm_counts[ev.arm_key] = n
        self.arm_rewards[ev.arm_key] = float(old_avg + (reward - old_avg) / n)
        self.mix_updates += 1
        self.avg_synergy = 0.90 * self.avg_synergy + 0.10 * max(0.0, min(1.0, synergy))

        if self.mix_updates % 5 == 0:
            self.save()

    def record_song_seen(self) -> None:
        self.songs_seen += 1
        self.save()

    def preset_speed_bonus(self, preset_path: str) -> float:
        """Down-rank presets observed to drop FPS so lag decreases over time."""
        fps = self.preset_fps_scores.get(preset_path)
        if fps is None:
            return 1.0
        if fps < 32.0:
            return 0.12
        if fps < 44.0:
            return 0.55
        if fps >= 54.0:
            return 1.45
        return 1.10

    def record_visual_stagnation(self, preset_path: str, stagnation_score: float) -> None:
        """EMA-update per-preset visual stagnation score (0=totally still/loopy, 1=lively/moving).
        Called roughly every 2s while a preset is on screen. Persisted across sessions."""
        if not preset_path:
            return
        old = self.preset_loop_scores.get(preset_path, stagnation_score)
        # Slow EMA (alpha=0.25) so a single loopy moment doesn't permanently kill a preset
        self.preset_loop_scores[preset_path] = round(0.75 * old + 0.25 * float(np.clip(stagnation_score, 0.0, 1.0)), 4)
        if len(self.preset_loop_scores) > 3000:
            self.preset_loop_scores.pop(next(iter(self.preset_loop_scores)))

    def preset_loop_penalty(self, preset_path: str) -> float:
        """Return a dwell-time multiplier for this preset.
        Loopy / static presets (score<0.18) get 0.35x max dwell, lively ones (>0.60) get 1.0x.
        Unknown presets default to 1.0 (neutral) until seen."""
        score = self.preset_loop_scores.get(preset_path)
        if score is None:
            return 1.0  # never seen – give it a fair first listen
        if score < 0.12:
            return 0.28  # very loopy / nearly still – cut fast
        if score < 0.25:
            return 0.45
        if score < 0.45:
            return 0.70
        return 1.0  # lively – let it breathe

    def learning_progress(self, ollama_recipes: int = 0) -> tuple[float, str]:
        """Return normalized maturity (0.0..1.0) and stage label for the AI Learning Mandala."""
        raw = (
            self.drop_updates * 0.025
            + self.mix_updates * 0.020
            + self.songs_seen * 0.045
            + ollama_recipes * 0.080
        )
        level = float(np.clip(0.05 + min(0.95, raw), 0.05, 1.0))
        if level < 0.18:
            stage = "Seed"
        elif level < 0.42:
            stage = "Awakening"
        elif level < 0.68:
            stage = "Harmonic"
        elif level < 0.88:
            stage = "Synaesthesia"
        else:
            stage = "Transcendent"
        return level, stage

    def top_learned_summary(self, k: int = 3) -> list[tuple[str, float]]:
        items = [(key, self.arm_rewards[key]) for key in self.arm_rewards if self.arm_counts.get(key, 0) >= 1]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:k]
