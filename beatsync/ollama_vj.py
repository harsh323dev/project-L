"""Async local Ollama VJ critic & creative stage-recipe generator.

Talks to local Ollama (http://127.0.0.1:11434) strictly in a background thread
so video rendering never blocks. Auto-selects the largest available local model
(e.g., 3B/4B, qwen2.5:1.5b, gemma3:1b) and learns song/genre visual recipes
saved in vj_knowledge.json.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import threading
import time
import urllib.request


_OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaVJAdvisor:
    """Background Ollama advisor generating music-matched visual recipes."""

    def __init__(self, root_dir: pathlib.Path) -> None:
        self.root_dir = root_dir.resolve()
        self.knowledge_path = self.root_dir / "vj_knowledge.json"
        self.model_name: str | None = None
        self.available: bool = False
        self.current_recipe: dict | None = None
        self.recipes_by_signature: dict[str, dict] = {}
        self.last_note: str = "Local learner active"
        self._lock = threading.Lock()
        self._busy = False
        self._load_knowledge()

    def _load_knowledge(self) -> None:
        if not self.knowledge_path.exists():
            return
        try:
            data = json.loads(self.knowledge_path.read_text(encoding="utf-8"))
            self.recipes_by_signature = data.get("recipes", {})
            self.last_note = data.get("last_note", self.last_note)
        except Exception:
            pass

    def _save_knowledge(self) -> None:
        try:
            self.knowledge_path.write_text(
                json.dumps(
                    {
                        "model": self.model_name,
                        "last_note": self.last_note,
                        "recipes": self.recipes_by_signature,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def probe_model(self, try_start: bool = False) -> str | None:
        """Check local Ollama API for installed models; pick largest/best available."""
        for attempt in range(2):
            try:
                req = urllib.request.Request(f"{_OLLAMA_URL}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                models = payload.get("models", [])
                if models:
                    # Prefer 3B-4B models first, then qwen2.5, then largest size
                    models.sort(
                        key=lambda m: (
                            1 if any(t in m.get("name", "") for t in ("3b", "4b", "3.4b")) else 0,
                            m.get("size", 0),
                        ),
                        reverse=True,
                    )
                    self.model_name = models[0].get("name")
                    self.available = True
                    return self.model_name
                return None
            except Exception:
                if attempt == 0 and try_start:
                    try:
                        si = subprocess.STARTUPINFO()
                        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                        subprocess.Popen(
                            ["ollama", "serve"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            startupinfo=si,
                        )
                        time.sleep(1.5)
                        continue
                    except Exception:
                        break
                break
        self.available = False
        return None

    def request_recipe_async(
        self,
        track_label: str,
        bpm: float,
        tempo_band: str,
        energy_level: float,
        mood: str,
        top_arms: list[tuple[str, float]],
    ) -> None:
        """Ask Ollama in the background for a creative blend/stage recipe for this music vibe."""
        with self._lock:
            if self._busy:
                return
            self._busy = True

        def _worker() -> None:
            try:
                if not self.available:
                    self.probe_model(try_start=False)
                if not self.available or not self.model_name:
                    return

                sig = f"{mood}:{tempo_band}:{(track_label or 'live')[:32]}"
                top_str = ", ".join(f"{k}({v:.2f})" for k, v in top_arms) or "none yet"
                prompt = (
                    "You are a live festival stage VJ director. Return ONLY compact JSON with keys: "
                    "blend_mode (one of screen, prism_diff, beat_pulse, radial_mix, kaleido_fusion), "
                    "base_categories (array of 2-3 from Fractal, Hypnotic, Reaction, Geometric, Dancer, Waveform), "
                    "accent_categories (array of 2 from Waveform, Sparkle, Supernova, Dancer, Particles), "
                    "fx_intensity (number 0.7 to 1.4), note (under 10 words).\n"
                    f"Track: {track_label or 'Unknown'}, BPM: {bpm:.0f} ({tempo_band}), "
                    f"Energy: {energy_level:.2f}, Mood: {mood}, Top learned mixes: {top_str}."
                )
                body = json.dumps(
                    {
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0.6, "num_predict": 140},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{_OLLAMA_URL}/api/generate",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=12.0) as resp:
                    raw = json.loads(resp.read().decode("utf-8")).get("response", "{}")
                recipe = json.loads(raw)
                if isinstance(recipe, dict) and "blend_mode" in recipe:
                    self.current_recipe = recipe
                    self.recipes_by_signature[sig] = recipe
                    self.last_note = str(recipe.get("note", "Ollama recipe updated"))[:80]
                    self._save_knowledge()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=_worker, name="OllamaVJAdvisor", daemon=True).start()
