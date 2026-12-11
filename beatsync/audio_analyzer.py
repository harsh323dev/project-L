"""Real-time spectral beat, BPM, buildup, and beat-drop analyzer."""

from __future__ import annotations

import collections
from dataclasses import dataclass
import numpy as np


@dataclass(slots=True)
class AnalysisState:
    rms: float = 0.0
    sub_bass: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    bpm: float = 120.0
    beat_count: int = 0
    beat_phase: float = 0.0  # 0.0..1.0 continuous PLL position within current beat
    bar_beat: int = 0        # 0..3 beat index within 4/4 bar
    is_beat: bool = False
    is_drop: bool = False
    is_song_change: bool = False
    is_breakdown: bool = False
    is_tempo_cross: bool = False
    tempo_band: str = "mid"  # slow (<96), mid (96-136), fast (>=136)
    buildup_progress: float = 0.0
    beat_strength: float = 0.0
    energy_level: float = 0.0
    musical_state: str = "SILENT"  # SILENT, CHILL, GROOVE, BUILDUP, DROP, PEAK
    drop_features: tuple[float, ...] = ()
    drop_prob: float = 0.0


class AudioAnalyzer:
    """Sliding-window FFT beat, tempo, and beat-drop detector."""

    def __init__(
        self,
        sample_rate: int = 44100,
        fft_size: int = 1024,
        hop_size: int = 256,
        sensitivity: float = 1.0,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.fft_size = int(fft_size)
        self.hop_size = int(hop_size)
        self.sensitivity = float(np.clip(sensitivity, 0.4, 2.5))

        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._prev_mag = np.zeros(self.fft_size // 2 + 1, dtype=np.float32)

        self._setup_bands()

        # History buffers (~5.8 ms per hop at 44.1 kHz)
        self._flux_hist: collections.deque[float] = collections.deque(maxlen=90)
        self._sub_flux_hist: collections.deque[float] = collections.deque(maxlen=90)
        self._ibi_hist: collections.deque[float] = collections.deque(maxlen=24)
        self._recent_ibis: collections.deque[float] = collections.deque(maxlen=4)
        self.learned_drop_weights: np.ndarray | None = None
        self.learned_drop_bias: float = 0.0

        self._time_sec: float = 0.0
        self._last_beat_time: float = -10.0
        self._last_acoustic_beat_time: float = -10.0
        self._last_drop_time: float = -10.0
        self._last_audio_time: float = -10.0
        self._last_song_change_time: float = -10.0
        self._silence_started_at: float | None = 0.0
        self._last_buildup_time: float = -10.0
        self._buildup_started_at: float | None = None
        self._chill_started_at: float | None = None
        self._had_high_energy: bool = False
        self._last_breakdown_time: float = -10.0
        self._last_dip_time: float = -10.0
        self._dip_started_at: float | None = None
        self._peak_until: float = -10.0

        # Multi-timescale envelopes
        self._rms_fast: float = 0.0
        self._rms_med: float = 0.0
        self._rms_slow: float = 0.0
        self._sub_fast: float = 0.0
        self._sub_med: float = 0.0
        self._sub_slow: float = 0.0
        self._sub_peak_recent: float = 0.0
        self._prev_hop_sub_inst: float = 0.0
        self._sub_peak_delay: collections.deque[float] = collections.deque(maxlen=10)
        self._high_fast: float = 0.0
        self._high_slow: float = 0.0
        self._band_fast = np.zeros(4, dtype=np.float32)
        self._band_slow = np.zeros(4, dtype=np.float32)

        self.bpm: float = 120.0
        self.tempo_band: str = "mid"
        self._pending_band: str | None = None
        self._pending_band_beats: int = 0
        self.beat_count: int = 0
        self._beat_phase: float = 0.0
        self._bar_beat: int = 0
        self.latest = AnalysisState()

    def set_sample_rate(self, sample_rate: int) -> None:
        sample_rate = max(8000, int(sample_rate))
        if sample_rate != self.sample_rate:
            self.sample_rate = sample_rate
            self._setup_bands()

    def set_sensitivity(self, sensitivity: float) -> None:
        self.sensitivity = float(np.clip(sensitivity, 0.4, 2.5))

    def _setup_bands(self) -> None:
        freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)
        self._sub_mask = (freqs >= 25.0) & (freqs < 95.0)
        self._bass_mask = (freqs >= 95.0) & (freqs < 250.0)
        self._mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
        self._high_mask = (freqs >= 2500.0) & (freqs < 12000.0)
        self._punch_mask = (freqs >= 30.0) & (freqs < 250.0)

    def process_stereo(self, stereo_f32: np.ndarray) -> AnalysisState:
        """Analyze an incoming (N, 2) float32 chunk and return aggregated frame state."""
        if stereo_f32.size == 0:
            return self.latest

        mono = 0.5 * (stereo_f32[:, 0] + stereo_f32[:, 1])
        self._buf = np.concatenate((self._buf, mono))

        any_beat = False
        any_drop = False
        any_song_change = False
        any_breakdown = False
        any_tempo_cross = False
        max_strength = 0.0

        while len(self._buf) >= self.fft_size:
            frame = self._buf[: self.fft_size]
            self._buf = self._buf[self.hop_size :]
            hop_state = self._analyze_hop(frame)
            if hop_state.is_beat:
                any_beat = True
            if hop_state.is_drop:
                any_drop = True
            if hop_state.is_song_change:
                any_song_change = True
            if hop_state.is_breakdown:
                any_breakdown = True
            if hop_state.is_tempo_cross:
                any_tempo_cross = True
            if hop_state.beat_strength > max_strength:
                max_strength = hop_state.beat_strength

        self.latest.is_beat = any_beat
        self.latest.is_drop = any_drop
        self.latest.is_song_change = any_song_change
        self.latest.is_breakdown = any_breakdown
        self.latest.is_tempo_cross = any_tempo_cross
        if max_strength > 0.0:
            self.latest.beat_strength = max_strength
        return self.latest

    def advance_silence(self, dt: float) -> AnalysisState:
        """Advance internal clock when Windows WASAPI pauses packets during silence."""
        if dt <= 0.0:
            return self.latest
        self._time_sec += dt
        decay = float(np.exp(-dt * 4.0))
        self._rms_fast *= decay
        self._sub_fast *= decay
        self._high_fast *= decay
        if self._silence_started_at is None and (self._time_sec - self._last_audio_time) > 0.4:
            self._silence_started_at = self._time_sec
        if (self._time_sec - self._last_audio_time) > 2.0:
            self.latest = AnalysisState(
                bpm=self.bpm,
                beat_count=self.beat_count,
                musical_state="SILENT",
            )
        else:
            self.latest.is_beat = False
            self.latest.is_drop = False
            self.latest.is_song_change = False
            self.latest.beat_strength = 0.0
        return self.latest

    def _analyze_hop(self, frame: np.ndarray) -> AnalysisState:
        dt = self.hop_size / float(self.sample_rate)
        self._time_sec += dt

        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        spec = np.fft.rfft(frame * self._window)
        mag = np.abs(spec).astype(np.float32) * (2.0 / self.fft_size)

        sub = float(np.sqrt(np.mean(mag[self._sub_mask] ** 2) + 1e-12))
        bass = float(np.sqrt(np.mean(mag[self._bass_mask] ** 2) + 1e-12))
        mid = float(np.sqrt(np.mean(mag[self._mid_mask] ** 2) + 1e-12))
        high = float(np.sqrt(np.mean(mag[self._high_mask] ** 2) + 1e-12))

        # Spectral flux (positive changes only)
        diff = np.maximum(0.0, mag - self._prev_mag)
        self._prev_mag = mag
        punch_flux = float(np.sum(diff[self._punch_mask]))
        sub_flux = float(np.sum(diff[self._sub_mask]))
        full_flux = float(np.sum(diff))
        flux = 0.70 * punch_flux + 0.30 * full_flux

        # Update envelopes (tuned for ~5.8 ms hop rate = 172 hops/sec)
        self._rms_fast = 0.84 * self._rms_fast + 0.16 * rms
        self._rms_med = 0.995 * self._rms_med + 0.005 * rms
        self._rms_slow = 0.999 * self._rms_slow + 0.001 * rms

        self._sub_fast = 0.78 * self._sub_fast + 0.22 * sub
        self._sub_med = 0.995 * self._sub_med + 0.005 * sub
        self._sub_slow = 0.999 * self._sub_slow + 0.001 * sub
        sub_inst = max(sub, self._sub_fast)
        rms_inst = max(rms, self._rms_fast)
        # Delay peak update by ~60ms (10 hops) so a kick never self-vetoes on attack,
        # while steady repeated kicks stay below the drop-impact peak threshold.
        delayed_sub = self._sub_peak_delay[0] if len(self._sub_peak_delay) == self._sub_peak_delay.maxlen else 0.0
        self._sub_peak_delay.append(sub_inst)
        self._sub_peak_recent = max(delayed_sub, self._sub_peak_recent * 0.9985)
        prev_sub_peak = self._sub_peak_recent

        self._high_fast = 0.92 * self._high_fast + 0.08 * high
        self._high_slow = 0.998 * self._high_slow + 0.002 * high

        band_vec = np.array([sub, bass, mid, high], dtype=np.float32)
        self._band_fast = 0.94 * self._band_fast + 0.06 * band_vec
        self._band_slow = 0.9985 * self._band_slow + 0.0015 * band_vec

        self._flux_hist.append(flux)
        self._sub_flux_hist.append(sub_flux)

        silence_floor = 0.0018 / self.sensitivity
        is_active = self._rms_fast > silence_floor
        is_song_change = False
        if is_active:
            if self._silence_started_at is not None and (self._time_sec - self._silence_started_at) >= 0.75:
                if (self._time_sec - self._last_song_change_time) >= 3.0:
                    is_song_change = True
                    self._last_song_change_time = self._time_sec
                    self._ibi_hist.clear()
                    self._recent_ibis.clear()
            self._silence_started_at = None
            self._last_audio_time = self._time_sec
        elif self._silence_started_at is None and (self._time_sec - self._last_audio_time) > 0.35:
            self._silence_started_at = self._time_sec

        # Continuous Phase-Locked Loop (PLL) beat phase tracker
        phase_before = self._beat_phase
        self._beat_phase += dt * (self.bpm / 60.0)
        wrapped = False
        if self._beat_phase >= 1.0:
            self._beat_phase %= 1.0
            self._bar_beat = (self._bar_beat + 1) % 4
            wrapped = True

        # Beat onset detection
        is_beat = False
        is_tempo_cross = False
        beat_strength = 0.0
        beat_sec = 60.0 / max(self.bpm, 48.0)
        if is_active and len(self._flux_hist) >= 12:
            hist_arr = np.fromiter(self._flux_hist, dtype=np.float32)
            mean_f = float(np.mean(hist_arr))
            std_f = float(np.std(hist_arr))
            k = 1.45 / self.sensitivity
            thresh = mean_f + k * std_f + 0.010
            if flux > thresh and (self._time_sec - self._last_acoustic_beat_time) >= 0.24:
                is_beat = True
                beat_strength = min(3.0, (flux - mean_f) / max(std_f, 1e-4))
                ibi = self._time_sec - self._last_acoustic_beat_time
                self._last_acoustic_beat_time = self._time_sec
                self._last_beat_time = self._time_sec
                self.beat_count += 1
                tempo_shifted, is_tempo_cross = self._update_bpm(ibi)
                if tempo_shifted and (self._time_sec - self._last_song_change_time) >= 5.0:
                    is_song_change = True
                    self._last_song_change_time = self._time_sec

                # Phase-lock continuous beat oscillator to real kick onset
                err = self._beat_phase - (1.0 if self._beat_phase >= 0.5 else 0.0)
                if abs(err) <= 0.28:
                    self._beat_phase = (self._beat_phase - 0.50 * err) % 1.0
                elif beat_strength >= 1.35:
                    self._beat_phase = 0.0
                    if err > 0.28:
                        self._bar_beat = (self._bar_beat + 1) % 4

        # Maintain steady beat grid pulse on PLL wrap ONLY when no recent acoustic kick fired
        if (
            not is_beat
            and wrapped
            and is_active
            and phase_before > 0.5
            and rms_inst > silence_floor * 2.2
            and (self._time_sec - self._last_beat_time) >= 0.72 * beat_sec
            and (self._time_sec - self._last_acoustic_beat_time) >= 0.72 * beat_sec
        ):
            is_beat = True
            beat_strength = 0.72
            self._last_beat_time = self._time_sec
            self.beat_count += 1

        # Spectral timbre shift for gapless track changes
        if is_active and (self._time_sec - self._last_song_change_time) >= 10.0 and self._time_sec >= 8.0:
            nf = float(np.linalg.norm(self._band_fast))
            ns = float(np.linalg.norm(self._band_slow))
            if nf > 1e-4 and ns > 1e-4:
                cos_sim = float(np.dot(self._band_fast, self._band_slow) / (nf * ns))
                if cos_sim < 0.72:
                    is_song_change = True
                    self._last_song_change_time = self._time_sec

        # Buildup & pre-drop dip tracking (require sustained >= 0.65s buildup so single kicks don't count)
        in_buildup = (
            is_active
            and self._high_fast > 1.24 * max(self._high_slow, 1e-5)
            and self._sub_fast < 0.90 * max(self._sub_med, 1e-5)
        )
        if in_buildup:
            if self._buildup_started_at is None:
                self._buildup_started_at = self._time_sec
            buildup_dur = self._time_sec - self._buildup_started_at
            if buildup_dur >= 0.65:
                self._last_buildup_time = self._time_sec
            buildup_progress = float(np.clip(buildup_dur / 3.5, 0.0, 1.0))
        else:
            if self._buildup_started_at is not None and (self._time_sec - self._buildup_started_at) < 0.65:
                self._buildup_started_at = None
            elif (self._time_sec - self._last_buildup_time) > 0.5:
                self._buildup_started_at = None
            buildup_progress = 0.0

        in_dip = (
            is_active
            and self._rms_slow > silence_floor * 2.5
            and self._rms_fast < 0.55 * self._rms_slow
        )
        if in_dip:
            if self._dip_started_at is None:
                self._dip_started_at = self._time_sec
            if (self._time_sec - self._dip_started_at) >= 0.22:
                self._last_dip_time = self._time_sec
        else:
            self._dip_started_at = None

        # Independent Sub-Bass Drop Onset (never blocked by pre-drop snare beat lock)
        sub_onset = False
        sub_flux_z = 0.0
        if is_active and len(self._sub_flux_hist) >= 18:
            sf_arr = np.fromiter(self._sub_flux_hist, dtype=np.float32)
            sf_m = float(np.mean(sf_arr))
            sf_s = float(np.std(sf_arr)) + 1e-4
            sub_flux_z = (sub_flux - sf_m) / sf_s
            if sub_flux_z >= (1.65 / self.sensitivity) and sub_inst > 0.004 / self.sensitivity:
                sub_onset = True

        # Beat-drop detection + learned feature vector
        is_drop = False
        since_drop = self._time_sec - self._last_drop_time
        recent_tension = (
            (self._time_sec - self._last_buildup_time) <= 3.5
            or (self._time_sec - self._last_dip_time) <= 2.5
        )
        sub_ratio_med = sub_inst / max(self._sub_med, 1e-5)
        sub_ratio_peak = sub_inst / max(prev_sub_peak, 1e-5)
        rms_ratio_med = rms_inst / max(self._rms_med, 1e-5)
        sub_ratio_slow = sub_inst / max(self._sub_slow, 1e-5)
        low_high_shift = (sub_inst / max(self._high_fast, 1e-4)) / max(self._sub_slow / max(self._high_slow, 1e-4), 0.1)

        drop_feats = (
            min(5.0, sub_ratio_med),
            min(5.0, sub_ratio_slow),
            min(4.0, sub_ratio_peak),
            min(4.0, rms_ratio_med),
            min(5.0, low_high_shift),
            1.0 if (self._time_sec - self._last_buildup_time) <= 3.5 else 0.0,
            1.0 if (self._time_sec - self._last_dip_time) <= 2.5 else 0.0,
            float(np.clip(sub_flux_z, -2.0, 6.0)),
            float(np.clip(beat_strength, 0.0, 3.0)),
            min(1.5, sub_inst * 4.0),
            min(1.0, self.bpm / 200.0),
            1.0 if sub_onset else 0.0,
        )

        drop_prob = 0.0
        if self.learned_drop_weights is not None and len(self.learned_drop_weights) == len(drop_feats):
            z = float(np.dot(self.learned_drop_weights, np.asarray(drop_feats, dtype=np.float32)) + self.learned_drop_bias)
            drop_prob = 1.0 / (1.0 + float(np.exp(-np.clip(z, -12.0, 12.0))))

        drop_trigger = is_beat or sub_onset
        has_real_bass = sub_inst > (0.010 / self.sensitivity) and sub_inst >= 0.55 * max(prev_sub_peak, self._sub_slow)
        if drop_trigger and self._time_sec >= 2.0 and since_drop >= 5.5 and has_real_bass:
            if (
                recent_tension
                and sub_ratio_med >= (1.30 / self.sensitivity)
                and rms_ratio_med >= 1.10
            ):
                is_drop = True
            elif (
                sub_ratio_med >= max(1.42, 1.80 / self.sensitivity)
                and sub_ratio_peak >= max(1.28, 1.48 / self.sensitivity)
                and rms_ratio_med >= max(1.16, 1.30 / self.sensitivity)
                and sub_ratio_slow >= 1.50
            ):
                is_drop = True
            elif drop_prob >= (0.68 / self.sensitivity) and sub_ratio_med >= 1.35:
                is_drop = True

        if is_drop:
            self._last_drop_time = self._time_sec
            self._peak_until = self._time_sec + 12.0
            self._had_high_energy = True
            self._chill_started_at = None

        # Musical state classification
        if (self._time_sec - self._last_audio_time) > 2.0:
            state = "SILENT"
        elif is_drop or self._time_sec < self._last_drop_time + 1.2:
            state = "DROP"
        elif self._time_sec < self._peak_until and self._sub_fast >= 0.90 * max(self._sub_slow, 1e-5):
            state = "PEAK"
            self._had_high_energy = True
        elif in_buildup:
            state = "BUILDUP"
        elif self._rms_fast < 0.68 * max(self._rms_slow, 1e-5) or (
            self._sub_fast < 0.60 * max(self._sub_slow, 1e-5) and not is_beat
        ):
            state = "CHILL"
        else:
            state = "GROOVE"

        # Breakdown: sustained drop in energy after an active drop/peak
        is_breakdown = False
        if state == "CHILL":
            if self._chill_started_at is None:
                self._chill_started_at = self._time_sec
            if (
                self._had_high_energy
                and (self._time_sec - self._chill_started_at) >= 1.8
                and (self._time_sec - self._last_breakdown_time) >= 8.0
            ):
                is_breakdown = True
                self._had_high_energy = False
                self._last_breakdown_time = self._time_sec
        else:
            self._chill_started_at = None

        rel_energy = 0.5 * (self._rms_fast / max(self._rms_slow, 1e-4))
        energy_level = float(np.clip(rel_energy, 0.0, 1.0))

        self.latest = AnalysisState(
            rms=rms,
            sub_bass=sub,
            bass=bass,
            mid=mid,
            high=high,
            bpm=self.bpm,
            beat_count=self.beat_count,
            beat_phase=self._beat_phase,
            bar_beat=self._bar_beat,
            is_beat=is_beat,
            is_drop=is_drop,
            is_song_change=is_song_change,
            is_breakdown=is_breakdown,
            is_tempo_cross=is_tempo_cross,
            tempo_band=self.tempo_band,
            buildup_progress=buildup_progress,
            beat_strength=beat_strength,
            energy_level=energy_level,
            musical_state=state,
            drop_features=drop_feats,
            drop_prob=drop_prob,
        )
        return self.latest

    @staticmethod
    def _band_for_bpm(bpm: float) -> str:
        if bpm < 96.0:
            return "slow"
        if bpm >= 136.0:
            return "fast"
        return "mid"

    def _update_bpm(self, ibi: float) -> tuple[bool, bool]:
        """Update BPM across 48..205 BPM and return (tempo_shifted, tempo_band_crossed)."""
        if ibi <= 0.05 or ibi > 2.5:
            return False, False
        # Preserve 56..180 BPM range cleanly without jittering to double-time hi-hats
        folded = ibi
        fast_floor = 0.31 if self.bpm >= 152.0 else 0.345
        while folded < fast_floor:
            folded *= 2.0
        while folded > 1.15:
            folded *= 0.5

        self._recent_ibis.append(folded)
        tempo_shifted = False
        if len(self._recent_ibis) >= 3 and len(self._ibi_hist) >= 6:
            recent_med = float(np.median(list(self._recent_ibis)))
            recent_bpm = 60.0 / max(recent_med, 1e-3)
            spread = float(np.max(list(self._recent_ibis)) - np.min(list(self._recent_ibis)))
            if spread < 0.06 and abs(recent_bpm - self.bpm) / max(self.bpm, 1.0) > 0.14:
                self._ibi_hist.clear()
                self._ibi_hist.extend(self._recent_ibis)
                self.bpm = float(np.clip(recent_bpm, 48.0, 205.0))
                tempo_shifted = True

        if not tempo_shifted:
            self._ibi_hist.append(folded)
            if len(self._ibi_hist) >= 4:
                median_ibi = float(np.median(list(self._ibi_hist)))
                inst_bpm = 60.0 / max(median_ibi, 1e-3)
                self.bpm = float(np.clip(0.80 * self.bpm + 0.20 * inst_bpm, 48.0, 205.0))

        new_band = self._band_for_bpm(self.bpm)
        band_crossed = False
        if new_band != self.tempo_band:
            if new_band == self._pending_band:
                self._pending_band_beats += 1
            else:
                self._pending_band = new_band
                self._pending_band_beats = 1
            if self._pending_band_beats >= 3:
                self.tempo_band = new_band
                self._pending_band = None
                self._pending_band_beats = 0
                band_crossed = True
        else:
            self._pending_band = None
            self._pending_band_beats = 0

        return tempo_shifted, band_crossed
