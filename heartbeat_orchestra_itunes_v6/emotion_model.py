from typing import Dict, Any
import hashlib


def _stable_random_0_1(key: str) -> float:
    """Deterministic pseudo-random number in [0,1) from a string key."""
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    v = int(h[:8], 16)
    return (v % 10_000_000) / 10_000_000.0


POS_WORDS = [
    "love",
    "happy",
    "joy",
    "summer",
    "sun",
    "shine",
    "light",
    "smile",
    "dance",
    "forever",
]

NEG_WORDS = [
    "sad",
    "cry",
    "tears",
    "dark",
    "blue",
    "lonely",
    "broken",
    "death",
    "hate",
    "nightmare",
]


def estimate_emotion_features(track: Dict[str, Any]) -> Dict[str, float]:
    """Estimate simple emotion features (energy, valence, danceability, tempo).

    This is a heuristic model for generative art,
    not real audio signal analysis.
    """
    title = (track.get("track_name") or "").lower()
    artist = (track.get("artist_name") or "").lower()
    base_key = f"{title}|{artist}|{track.get('track_id')}"

    # valence
    val = 0.5
    for w in POS_WORDS:
        if w in title:
            val += 0.15
    for w in NEG_WORDS:
        if w in title:
            val -= 0.2
    val += (_stable_random_0_1(base_key + "#val") - 0.5) * 0.2
    val = max(0.0, min(1.0, val))

    # energy (biased by duration)
    duration_ms = track.get("track_time_ms") or 0
    duration_min = duration_ms / 60000.0 if duration_ms else 3.0
    if duration_min <= 2.5:
        base_energy = 0.7
    elif duration_min <= 4.0:
        base_energy = 0.55
    else:
        base_energy = 0.4
    base_energy += (_stable_random_0_1(base_key + "#ene") - 0.5) * 0.3
    energy = max(0.0, min(1.0, base_energy))

    # danceability
    dance = 0.3 + 0.4 * energy + (_stable_random_0_1(base_key + "#dan") - 0.5) * 0.3
    dance = max(0.0, min(1.0, dance))

    # tempo: 70–160 BPM synthetic
    tempo_noise = _stable_random_0_1(base_key + "#bpm")
    tempo = 70 + int(tempo_noise * 90)

    return {
        "energy": float(energy),
        "valence": float(val),
        "danceability": float(dance),
        "tempo": float(tempo),
    }
