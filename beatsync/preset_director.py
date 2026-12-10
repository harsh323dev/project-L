"""Preset catalog indexer and music-state-aware preset director."""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
import json
import pathlib
import random
import re

from beatsync.preset_blender import fuse_milk_presets


_RE_RATING = re.compile(r"^fRating\s*=\s*([0-9.]+)", re.MULTILINE)
_RE_DECAY = re.compile(r"^fDecay\s*=\s*([0-9.]+)", re.MULTILINE)
_RE_BRIGHTEN = re.compile(r"^bBrighten\s*=\s*([01])", re.MULTILINE)
_RE_PSVER = re.compile(r"^PSVERSION\s*=\s*([0-9]+)", re.MULTILINE)
_RE_AUDIO_VARS = re.compile(r"\b(?:bass_att|bass|mid_att|mid|treb_att|treb)\b")

_DROP_SUBCATS = {
    "burst", "explosions", "explosions mirror", "lasers", "spaz", "points fast",
    "glowsticks fast", "radiate", "stars", "sphere wild", "whirl", "whirl mirror",
    "comet", "comet mirror", "glimmer", "glimmer tunnel", "mass stars",
}
_CALM_SUBCATS = {
    "cloudy", "liquid simmering", "liquid cloudy", "liquid gradient", "liquid ripples",
    "dunes", "dunes mirror", "mountains", "polar static", "polar closeup",
    "illusion", "windy", "automata", "maze",
}
_BUILDUP_SUBCATS = {
    "core tunnel", "tunnel fans", "tunnel morph", "tunnel spheres",
    "glimmer tunnel", "wire tunnel", "wire spiral", "nested spiral",
    "polar rolling", "polar warp", "radial warp", "swarm",
}

MOODS = ("psychedelic", "auto", "party", "chill", "all")


@dataclass(slots=True)
class PresetEntry:
    path: str
    name: str
    category: str
    subcategory: str
    tier: str  # transition, calm, groove, high, drop
    rating: float
    reactivity: float


@dataclass(slots=True)
class TransitionCommand:
    preset: PresetEntry
    smooth: bool
    soft_duration: float
    reason: str
    preset_bytes: bytes | None = None
    accent_name: str = ""
    from_standby: bool = False


def _classify_preset(
    category: str,
    subcategory: str,
    name: str,
    rating: float,
    reactivity: float,
    brighten: bool,
) -> str:
    cat_l = category.lower()
    sub_l = subcategory.lower()
    name_l = name.lower()

    if "transition" in cat_l:
        return "transition"

    if sub_l in _DROP_SUBCATS or any(
        kw in name_l for kw in ("burst", "explos", "laser", "flash", "strobe", "supernova", "lightning")
    ):
        return "drop"

    if cat_l == "supernova":
        return "drop" if reactivity >= 0.35 or brighten else "high"

    if cat_l == "sparkle":
        return "drop" if ("explos" in sub_l or "glimmer" in sub_l or reactivity >= 0.45) else "high"

    if cat_l == "dancer":
        if "fast" in sub_l or "laser" in sub_l or "whirl" in sub_l or reactivity >= 0.50:
            return "high"
        return "groove"

    if cat_l == "particles":
        if "spaz" in sub_l or "fast" in sub_l or "swarm" in sub_l:
            return "high"
        return "groove"

    if cat_l in ("hypnotic",):
        return "calm" if sub_l in _CALM_SUBCATS or reactivity < 0.4 else "groove"

    if cat_l in ("reaction", "drawing"):
        if sub_l in _CALM_SUBCATS or reactivity < 0.35:
            return "calm"
        if "explos" in sub_l or "laser" in sub_l:
            return "high"
        return "groove"

    if cat_l in ("waveform", "geometric", "fractal"):
        if reactivity >= 0.65 and brighten:
            return "high"
        return "groove"

    return "groove"


def build_or_load_catalog(
    root_dir: pathlib.Path,
    preset_dir: pathlib.Path,
    cache_path: pathlib.Path,
    force_rebuild: bool = False,
) -> list[PresetEntry]:
    """Scan all .milk presets and cache metadata to JSON for fast startup."""
    milk_files = sorted(preset_dir.rglob("*.milk"))
    total = len(milk_files)

    if not force_rebuild and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("count") == total and payload.get("version") == 1:
                return [PresetEntry(**item) for item in payload["presets"]]
        except Exception:
            pass

    entries: list[PresetEntry] = []
    for fpath in milk_files:
        rel_to_presets = fpath.relative_to(preset_dir)
        parts = rel_to_presets.parts
        if len(parts) >= 2 and parts[0].lower().startswith("presets-"):
            parts = parts[1:]

        if len(parts) >= 3:
            category = parts[0]
            subcategory = parts[1]
        elif len(parts) == 2:
            category = parts[0]
            subcategory = ""
        else:
            category = "Custom"
            subcategory = ""

        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = ""

        m_rat = _RE_RATING.search(text)
        rating = float(m_rat.group(1)) if m_rat else 3.0
        m_br = _RE_BRIGHTEN.search(text)
        brighten = bool(m_br and m_br.group(1) == "1")
        audio_hits = len(_RE_AUDIO_VARS.findall(text))
        reactivity = min(1.0, audio_hits / 24.0)

        tier = _classify_preset(category, subcategory, fpath.stem, rating, reactivity, brighten)
        rel_root = str(fpath.relative_to(root_dir)).replace("\\", "/")

        entries.append(
            PresetEntry(
                path=rel_root,
                name=fpath.stem,
                category=category,
                subcategory=subcategory,
                tier=tier,
                rating=round(rating, 2),
                reactivity=round(reactivity, 3),
            )
        )

    try:
        cache_path.write_text(
            json.dumps(
                {"version": 1, "count": total, "presets": [asdict(e) for e in entries]},
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
    except Exception:
        pass

    return entries


class PresetDirector:
    """Selects and schedules preset transitions synced to live musical energy."""

    def __init__(
        self,
        catalog: list[PresetEntry],
        mood: str = "psychedelic",
        min_phrase_beats: int = 16,
        hard_cuts_enabled: bool = True,
        root_dir: pathlib.Path | None = None,
        brain=None,
    ) -> None:
        self.catalog = catalog
        self.root_dir = root_dir
        self.brain = brain
        self.mood = mood if mood in MOODS else "psychedelic"
        self.min_phrase_beats = max(4, int(min_phrase_beats))
        self.hard_cuts_enabled = bool(hard_cuts_enabled)
        self.locked = False

        self._by_tier: dict[str, list[PresetEntry]] = collections.defaultdict(list)
        self._buildup_pool: list[PresetEntry] = []
        self._accent_pool: list[PresetEntry] = []
        for entry in catalog:
            self._by_tier[entry.tier].append(entry)
            if entry.subcategory.lower() in _BUILDUP_SUBCATS or entry.tier == "transition":
                self._buildup_pool.append(entry)
            if entry.category.lower() in ("waveform", "sparkle", "supernova", "dancer", "particles"):
                self._accent_pool.append(entry)

        self._recent_paths: collections.deque[str] = (
            brain.recent_paths if brain is not None else collections.deque(maxlen=1500)
        )
        self._recent_pairs: collections.deque[str] = (
            brain.recent_pairs if brain is not None else collections.deque(maxlen=1500)
        )
        self._recent_subcats: collections.deque[str] = collections.deque(maxlen=20)
        self._history: list[PresetEntry] = []
        self._history_idx: int = -1
        self._preset_cache: dict[str, tuple[float, bytes]] = {}

        self.current: PresetEntry | None = None
        self.standby_entry: PresetEntry | None = None
        self.standby_accent: str = ""
        self.standby_for_state: str = ""
        self.standby_tempo_band: str = "mid"
        self._last_switch_time: float = -100.0
        self._last_hard_cut_time: float = -100.0
        self._last_beat_time: float = -100.0
        self._beats_since_switch: int = 0
        self._buildup_triggered_for_phrase: bool = False

    def set_mood(self, mood: str) -> None:
        if mood in MOODS:
            self.mood = mood

    def toggle_lock(self) -> bool:
        self.locked = not self.locked
        return self.locked

    def note_beat(self) -> None:
        self._beats_since_switch += 1

    def pick_initial(self, now_sec: float) -> TransitionCommand | None:
        if not self.catalog:
            return None
        preset = self._select_candidate(["groove", "high"], prefer_reactive=True)
        return self._record_switch(preset, smooth=False, soft_duration=1.5, reason="START", now_sec=now_sec)

    def force_next(self, now_sec: float, smooth: bool = True, reason: str = "MANUAL", tiers: list[str] | None = None) -> TransitionCommand | None:
        if not self.catalog:
            return None
        if self._history_idx < len(self._history) - 1:
            self._history_idx += 1
            preset = self._history[self._history_idx]
            self.current = preset
            self._last_switch_time = now_sec
            self._beats_since_switch = 0
            return TransitionCommand(preset=preset, smooth=smooth, soft_duration=1.5, reason=reason)

        target_tiers = tiers or (["drop", "high"] if not smooth else ["groove", "high"])
        preset = self._select_candidate(target_tiers, prefer_reactive=True)
        return self._record_switch(preset, smooth=smooth, soft_duration=1.5, reason=reason, now_sec=now_sec)

    def force_previous(self, now_sec: float) -> TransitionCommand | None:
        if self._history_idx > 0:
            self._history_idx -= 1
            preset = self._history[self._history_idx]
            self.current = preset
            self._last_switch_time = now_sec
            self._beats_since_switch = 0
            return TransitionCommand(preset=preset, smooth=True, soft_duration=1.2, reason="PREV")
        return None

    def decide_transition(
        self,
        musical_state: str,
        is_beat: bool,
        is_drop: bool,
        bpm: float,
        beat_strength: float,
        now_sec: float,
        is_song_change: bool = False,
        is_breakdown: bool = False,
        buildup_progress: float = 0.0,
        is_tempo_cross: bool = False,
        tempo_band: str = "mid",
        energy_level: float = 0.5,
    ) -> TransitionCommand | None:
        """Section-locked VJ director with tempo-band matching, fusion, and preloaded standby."""
        if not self.catalog or self.locked:
            return None

        if is_beat:
            self._beats_since_switch += 1
            self._last_beat_time = now_sec

        elapsed = now_sec - self._last_switch_time
        beat_sec = 60.0 / max(bpm, 48.0)
        near_next_beat = (now_sec - self._last_beat_time) >= max(0.15, beat_sec - 0.085)

        # 1. BEAT DROP -> Instant zero-lag Hard Cut using preloaded standby if ready!
        if is_drop and (now_sec - self._last_hard_cut_time) >= 4.0 and elapsed >= 0.4:
            self._last_hard_cut_time = now_sec
            smooth_drop = not self.hard_cuts_enabled
            if self.standby_entry is not None and self.standby_for_state == "DROP":
                preset = self.standby_entry
                acc = self.standby_accent
                self.standby_entry = None
                return self._record_switch(
                    preset,
                    smooth=smooth_drop,
                    soft_duration=0.35 if smooth_drop else 0.15,
                    reason="DROP",
                    now_sec=now_sec,
                    bpm=bpm,
                    tempo_band=tempo_band,
                    energy_level=energy_level,
                    from_standby=True,
                    pre_accent=acc,
                )
            preset = self._select_candidate(self._mood_tiers("DROP"), prefer_reactive=True, state="DROP", tempo_band=tempo_band)
            return self._record_switch(
                preset,
                smooth=smooth_drop,
                soft_duration=0.35 if smooth_drop else 0.15,
                reason="DROP",
                now_sec=now_sec,
                bpm=bpm,
                tempo_band=tempo_band,
                energy_level=energy_level,
            )

        # 2. NEW SONG OR TEMPO-BAND CROSSING -> Switch to tempo-matched hybrid preset
        if (is_song_change and elapsed >= 1.5) or (is_tempo_cross and elapsed >= 4.0):
            reason = "TEMPO-CROSS" if (is_tempo_cross and not is_song_change) else "NEW-SONG"
            state_key = musical_state if musical_state in ("DROP", "PEAK", "GROOVE", "CHILL") else "GROOVE"
            preset = self._select_candidate(
                self._mood_tiers(state_key),
                prefer_reactive=(state_key != "CHILL"),
                state=state_key,
                tempo_band=tempo_band,
            )
            return self._record_switch(
                preset, smooth=True, soft_duration=1.1, reason=reason, now_sec=now_sec,
                bpm=bpm, tempo_band=tempo_band, energy_level=energy_level,
            )

        # 3. BREAKDOWN -> Smooth GPU morph to slow/hypnotic hybrid
        if is_breakdown and elapsed >= 8.0:
            preset = self._select_candidate(self._mood_tiers("CHILL"), prefer_reactive=False, state="CHILL", tempo_band="slow")
            return self._record_switch(
                preset, smooth=True, soft_duration=2.4, reason="BREAKDOWN", now_sec=now_sec,
                bpm=bpm, tempo_band="slow", energy_level=energy_level,
            )

        # 4. SUSTAINED BUILDUP -> Morph into rising tunnel/warp once tension has built
        if (
            musical_state == "BUILDUP"
            and buildup_progress >= 0.40
            and not self._buildup_triggered_for_phrase
            and elapsed >= 10.0
            and self._buildup_pool
            and self.mood != "chill"
        ):
            preset = self._pick_from_pool(self._buildup_pool, prefer_reactive=True, tempo_band=tempo_band)
            self._buildup_triggered_for_phrase = True
            return self._record_switch(
                preset,
                smooth=True,
                soft_duration=float(min(1.6, max(0.7, beat_sec * 2.0))),
                reason="BUILDUP",
                now_sec=now_sec,
                bpm=bpm,
                tempo_band=tempo_band,
                energy_level=energy_level,
            )

        # 5. LONG-SECTION EVOLUTION â€” adaptive dwell window driven by BPM, energy & loop-stagnation
        if musical_state not in ("SILENT", "BUILDUP"):
            max_dwell = self._adaptive_max_dwell(bpm, energy_level)
            # Minimum beat count is shorter (28) so loopy presets can't survive on a bare timer
            long_beats = max(16, self.min_phrase_beats)
            beat_ready = (is_beat and self._beats_since_switch >= long_beats) or (
                near_next_beat and self._beats_since_switch >= long_beats - 1
            )
            # Hard outer cap: never stay past max_dwell seconds regardless of beat count
            if (beat_ready and elapsed >= max_dwell * 0.60) or elapsed >= max_dwell:
                state_key = musical_state if musical_state in ("DROP", "PEAK", "GROOVE", "CHILL") else "GROOVE"
                preset = self._select_candidate(
                    self._mood_tiers(state_key),
                    prefer_reactive=(state_key != "CHILL"),
                    state=state_key,
                    tempo_band=tempo_band,
                )
                return self._record_switch(
                    preset, smooth=True, soft_duration=2.2, reason="PHRASE-EVOLVE", now_sec=now_sec,
                    bpm=bpm, tempo_band=tempo_band, energy_level=energy_level,
                )

        return None

    def prepare_standby_fusion(
        self,
        bpm: float,
        tempo_band: str,
        energy_level: float,
        prefer_accent_cat: str = "",
        ollama_recipe: dict | None = None,
    ) -> tuple[PresetEntry, bytes | None, str] | None:
        """Select and 3-way fuse an upcoming DROP preset in RAM so standby deck can pre-compile it."""
        if not self.catalog:
            return None
        preset = self._select_candidate(
            self._mood_tiers("DROP"),
            prefer_reactive=True,
            state="DROP",
            tempo_band=tempo_band,
            ollama_recipe=ollama_recipe,
        )
        fused_bytes, accent_name = self._build_fused_bytes(
            preset, bpm, energy_level, prefer_accent_cat=prefer_accent_cat
        )
        self.standby_entry = preset
        self.standby_accent = accent_name
        self.standby_for_state = "DROP"
        self.standby_tempo_band = tempo_band
        return preset, fused_bytes, accent_name

    def _adaptive_max_dwell(self, bpm: float, energy_level: float) -> float:
        # Hard ceiling: 20s. Nothing stays on screen longer than that.
        # Base: 14s at peak energy, 20s at chill; fast BPM shrinks it further.
        base = 20.0 - 6.0 * float(min(1.0, max(0.0, energy_level)))
        bpm_factor = max(0.60, 1.0 - (max(0.0, bpm - 110.0) / 200.0))
        base = base * bpm_factor
        loop_mult = 1.0
        if self.brain is not None and self.current is not None:
            loop_mult = self.brain.preset_loop_penalty(self.current.path)
        # 8s minimum so transitions are snappy; 20s hard ceiling.
        return float(max(8.0, min(20.0, base * loop_mult)))


    def _mood_tiers(self, state: str) -> list[str]:
        if self.mood == "party":
            return {
                "DROP": ["drop"],
                "PEAK": ["drop", "high"],
                "GROOVE": ["high", "groove"],
                "CHILL": ["groove", "calm"],
            }[state]
        if self.mood == "chill":
            return {
                "DROP": ["groove", "high"],
                "PEAK": ["groove"],
                "GROOVE": ["calm", "groove"],
                "CHILL": ["calm"],
            }[state]
        return {
            "DROP": ["drop", "high"],
            "PEAK": ["high", "drop"],
            "GROOVE": ["groove", "high"],
            "CHILL": ["calm", "groove"],
        }[state]

    def _mood_filter(self, entry: PresetEntry, state: str = "GROOVE") -> bool:
        if self.mood == "psychedelic":
            if state in ("DROP", "PEAK"):
                return entry.category.lower() in ("fractal", "hypnotic", "reaction", "geometric", "supernova", "sparkle")
            return entry.category.lower() in ("fractal", "hypnotic", "reaction", "geometric")
        if self.mood == "chill":
            return entry.category.lower() in ("hypnotic", "reaction", "drawing", "waveform")
        if self.mood == "party":
            return entry.category.lower() in ("dancer", "supernova", "sparkle", "particles", "waveform", "geometric")
        return True

    def _select_candidate(
        self,
        tiers: list[str],
        prefer_reactive: bool,
        state: str = "GROOVE",
        tempo_band: str = "mid",
        ollama_recipe: dict | None = None,
    ) -> PresetEntry:
        pool: list[PresetEntry] = []
        for t in tiers:
            pool.extend(e for e in self._by_tier.get(t, ()) if self._mood_filter(e, state=state))
        if ollama_recipe and ollama_recipe.get("base_categories"):
            cats = {str(c).lower() for c in ollama_recipe.get("base_categories", [])}
            ol_pool = [e for e in pool if e.category.lower() in cats]
            if len(ol_pool) >= 8:
                pool = ol_pool
        if not pool:
            for t in tiers:
                pool.extend(e for e in self._by_tier.get(t, ()) if self._mood_filter(e, state="GROOVE"))
        if not pool:
            for t in tiers:
                pool.extend(self._by_tier.get(t, ()))
        if not pool:
            pool = self.catalog
        return self._pick_from_pool(pool, prefer_reactive=prefer_reactive, tempo_band=tempo_band)

    def _inspect_speed_and_bytes(self, entry: PresetEntry) -> tuple[float, bytes | None]:
        """Score preset shader compile/render speed and cache its raw .milk bytes in RAM."""
        cached = self._preset_cache.get(entry.path)
        if cached is not None:
            return cached
        if self.root_dir is None:
            return 1.0, None
        try:
            raw = (self.root_dir / entry.path).read_bytes().replace(b"\x00", b"")
            txt = raw.decode("utf-8", errors="ignore")
            is_ps34 = ("PSVERSION=3" in txt) or ("PSVERSION=4" in txt)
            sh_lines = sum(1 for ln in txt.splitlines() if ln.startswith(("warp_", "comp_")))
            has_heavy_shader = ("GetBlur3" in txt and sh_lines > 16) or ("while" in txt) or ("for(" in txt) or ("for (" in txt)
            if sh_lines == 0 and not is_ps34 and not has_heavy_shader:
                speed = 8.0
            elif not is_ps34 and not has_heavy_shader and sh_lines <= 28:
                speed = 4.5
            elif not is_ps34 and not has_heavy_shader and sh_lines <= 40:
                speed = 1.6
            elif is_ps34 and sh_lines <= 35 and not has_heavy_shader:
                speed = 0.20
            else:
                speed = 0.02
            if len(self._preset_cache) >= 768:
                self._preset_cache.pop(next(iter(self._preset_cache)))
            self._preset_cache[entry.path] = (speed, raw)
            return speed, raw
        except Exception:
            return 1.0, None

    @staticmethod
    def _tempo_match_mult(entry: PresetEntry, tempo_band: str) -> float:
        sub = entry.subcategory.lower()
        cat = entry.category.lower()
        is_fast_style = any(k in sub for k in ("fast", "spaz", "lasers", "burst", "explos", "whirl", "swarm")) or cat in ("supernova", "sparkle")
        is_slow_style = any(k in sub for k in ("cloudy", "liquid", "static", "dunes", "mountains", "illusion", "simmering")) or cat == "hypnotic"
        if tempo_band == "fast":
            return 2.4 if is_fast_style else (0.45 if is_slow_style else 1.0)
        if tempo_band == "slow":
            return 2.4 if is_slow_style else (0.45 if is_fast_style else 1.0)
        return 1.2

    def _pick_from_pool(self, pool: list[PresetEntry], prefer_reactive: bool, tempo_band: str = "mid") -> PresetEntry:
        recent_set = set(self._recent_paths)
        sub_set = set(self._recent_subcats)

        fresh = [e for e in pool if e.path not in recent_set and e.subcategory not in sub_set]
        if not fresh:
            fresh = [e for e in pool if e.path not in recent_set]
        if not fresh:
            fresh = pool

        sample = fresh if len(fresh) <= 64 else random.sample(fresh, 64)

        # Strictly prefer fast-GPU presets (no PSVERSION=3/4 or known <44 FPS lag bombs) when available
        fast_candidates = []
        for e in sample:
            spd, _ = self._inspect_speed_and_bytes(e)
            fps_mult = self.brain.preset_speed_bonus(e.path) if self.brain is not None else 1.0
            if spd >= 1.5 and fps_mult >= 0.50:
                fast_candidates.append((e, spd, fps_mult))

        if len(fast_candidates) >= 3:
            chosen_pool = fast_candidates
        else:
            chosen_pool = [
                (e, self._inspect_speed_and_bytes(e)[0], self.brain.preset_speed_bonus(e.path) if self.brain is not None else 1.0)
                for e in sample
            ]

        weights = []
        entries = []
        for e, speed, fps_mult in chosen_pool:
            base = (e.rating / 5.0) + (1.5 * e.reactivity if prefer_reactive else 0.5 * (1.0 - e.reactivity))
            t_mult = self._tempo_match_mult(e, tempo_band)
            loop_mult = self.brain.preset_loop_penalty(e.path) if self.brain is not None else 1.0
            entries.append(e)
            weights.append(max(0.05, base * speed * t_mult * fps_mult * loop_mult))
        return random.choices(entries, weights=weights, k=1)[0]

    def _build_fused_bytes(
        self,
        base_entry: PresetEntry,
        bpm: float,
        energy_level: float,
        prefer_accent_cat: str = "",
    ) -> tuple[bytes | None, str]:
        """3-way fuse Base A + Accent B + Mutation C + BPM-locked oscillation in RAM."""
        if self.root_dir is None:
            return None, ""
        base_path = self.root_dir / base_entry.path
        recent_pairs = set(self._recent_pairs)

        accent_candidates = [
            e for e in self._accent_pool
            if e.path != base_entry.path
            and e.category != base_entry.category
            and f"{base_entry.path}|{e.path}" not in recent_pairs
        ]
        if prefer_accent_cat:
            pref_cands = [e for e in accent_candidates if e.category.lower() == prefer_accent_cat.lower()]
            if pref_cands:
                accent_candidates = pref_cands
        if not accent_candidates:
            accent_candidates = [e for e in self._accent_pool if e.path != base_entry.path]

        accent_entry = random.choice(accent_candidates) if accent_candidates else None
        accent_path = (self.root_dir / accent_entry.path) if accent_entry is not None else None
        if accent_entry is not None:
            self._recent_pairs.append(f"{base_entry.path}|{accent_entry.path}")

        mut_candidates = [
            e for e in self.catalog
            if e.path != base_entry.path and (accent_entry is None or e.path != accent_entry.path)
            and e.category.lower() in ("fractal", "hypnotic", "reaction", "geometric")
        ]
        mut_entry = random.choice(mut_candidates) if mut_candidates else None
        mut_path = (self.root_dir / mut_entry.path) if mut_entry is not None else None

        try:
            fused = fuse_milk_presets(
                base_path=base_path,
                accent_path=accent_path,
                bpm=bpm,
                energy_level=energy_level,
                mood=self.mood,
                mutation_path=mut_path,
            )
            return fused, (accent_entry.name if accent_entry is not None else "")
        except Exception:
            _, raw_bytes = self._inspect_speed_and_bytes(base_entry)
            return raw_bytes, ""

    def _record_switch(
        self,
        preset: PresetEntry,
        smooth: bool,
        soft_duration: float,
        reason: str,
        now_sec: float,
        bpm: float = 120.0,
        tempo_band: str = "mid",
        energy_level: float = 0.5,
        from_standby: bool = False,
        pre_accent: str = "",
    ) -> TransitionCommand:
        self.current = preset
        self._last_switch_time = now_sec
        self._beats_since_switch = 0
        self._buildup_triggered_for_phrase = False
        self._recent_paths.append(preset.path)
        if preset.subcategory:
            self._recent_subcats.append(preset.subcategory)

        if self._history_idx < len(self._history) - 1:
            self._history = self._history[: self._history_idx + 1]
        self._history.append(preset)
        if len(self._history) > 200:
            self._history.pop(0)
        self._history_idx = len(self._history) - 1

        if from_standby:
            return TransitionCommand(
                preset=preset,
                smooth=smooth,
                soft_duration=soft_duration,
                reason=reason,
                preset_bytes=None,
                accent_name=pre_accent,
                from_standby=True,
            )

        fused_bytes, accent_name = self._build_fused_bytes(preset, bpm, energy_level)
        return TransitionCommand(
            preset=preset,
            smooth=smooth,
            soft_duration=soft_duration,
            reason=reason,
            preset_bytes=fused_bytes,
            accent_name=accent_name,
            from_standby=False,
        )

