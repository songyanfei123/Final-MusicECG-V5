from typing import Tuple, Optional
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection


def _generate_base_ecg(num_beats: int, points_per_beat: int = 200) -> np.ndarray:
    """Synthetic ECG-like waveform template (purely visual)."""
    t = np.linspace(0, 1, points_per_beat)
    p = 0.15 * np.exp(-((t - 0.2) ** 2) / 0.002)
    qrs = -0.25 * np.exp(-((t - 0.45) ** 2) / 0.0005) + 1.0 * np.exp(
        -((t - 0.5) ** 2) / 0.0002
    ) - 0.3 * np.exp(-((t - 0.55) ** 2) / 0.0005)
    tw = 0.35 * np.exp(-((t - 0.75) ** 2) / 0.004)
    beat = p + qrs + tw
    signal = np.tile(beat, num_beats)
    return signal


def _heart_shape(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Parametric heart curve, scaled to unit size."""
    x = 16 * np.sin(t) ** 3
    y = (
        13 * np.cos(t)
        - 5 * np.cos(2 * t)
        - 2 * np.cos(3 * t)
        - np.cos(4 * t)
    )
    x /= 18.0
    y /= 18.0
    return x, y


def _build_background(ax, x, y_min, y_max, background_style: str, rng: np.random.Generator) -> None:
    """Draw artistic background styles under the ECG line."""
    pad_min = y_min - 0.35 * (y_max - y_min)
    pad_max = y_max + 0.35 * (y_max - y_min)

    if background_style == "clean-minimal":
        ax.set_facecolor((1.0, 1.0, 1.0))
        ax.grid(True, which="both", color=(0.93, 0.93, 0.97), linewidth=0.6, alpha=0.8)
        return

    if background_style == "dreamy-soft":
        ax.set_facecolor((1.0, 1.0, 1.0))
        y = np.linspace(0, 1, 256)
        grad = np.outer(np.ones(256), y)
        ax.imshow(
            grad,
            extent=(x[0], x[-1], pad_min, pad_max),
            origin="lower",
            cmap="pink",
            alpha=0.38,
            aspect="auto",
            zorder=0,
        )
        # a few soft blobs
        for _ in range(4):
            cx = rng.uniform(x[0], x[-1])
            cy = rng.uniform(pad_min, pad_max)
            radius_x = (x[-1] - x[0]) * rng.uniform(0.08, 0.18)
            radius_y = (pad_max - pad_min) * rng.uniform(0.12, 0.22)
            xs = np.linspace(cx - radius_x, cx + radius_x, 120)
            ys = cy + radius_y * np.sin(np.linspace(0, 2 * np.pi, 120))
            ax.fill_between(xs, ys - 0.5 * radius_y, ys + 0.5 * radius_y, color=(1.0, 0.9, 0.96), alpha=0.25, zorder=0)
        ax.grid(False)
        return

    if background_style == "starry-sky":
        ax.set_facecolor((0.94, 0.97, 1.0))
        # subtle vertical gradient via alpha in scatter
        for _ in range(220):
            xx = rng.uniform(x[0], x[-1])
            yy = rng.uniform(pad_min, pad_max)
            alpha = rng.uniform(0.25, 0.7)
            ax.plot(
                xx,
                yy,
                marker=".",
                markersize=rng.uniform(0.8, 2.4),
                color=(1.0, 1.0, 1.0),
                alpha=alpha,
                zorder=0,
            )
        # a few larger translucent stars
        for _ in range(8):
            cx = rng.uniform(x[0], x[-1])
            cy = rng.uniform(pad_min, pad_max)
            radius = (pad_max - pad_min) * rng.uniform(0.15, 0.25)
            angles = np.linspace(0, 2 * np.pi, 11)
            r = np.empty_like(angles)
            r[::2] = radius
            r[1::2] = radius * 0.45
            xs = cx + r * np.cos(angles)
            ys = cy + r * np.sin(angles)
            ax.fill(xs, ys, color=(1.0, 1.0, 1.0), alpha=0.23, zorder=0)
        ax.grid(False)
        return

    if background_style == "pastel-hearts":
        ax.set_facecolor((1.0, 1.0, 1.0))
        t = np.linspace(0, 2 * np.pi, 220)
        hx, hy = _heart_shape(t)
        colors = [
            (1.0, 0.78, 0.86),
            (0.80, 0.82, 1.0),
            (0.93, 0.85, 1.0),
        ]
        for _ in range(6):
            cx = rng.uniform(x[0] - 0.1 * (x[-1] - x[0]), x[-1] + 0.1 * (x[-1] - x[0]))
            cy = rng.uniform(pad_min - 0.05 * (pad_max - pad_min), pad_max + 0.05 * (pad_max - pad_min))
            scale = rng.uniform(0.4, 0.85) * (pad_max - pad_min)
            color = colors[rng.integers(0, len(colors))]
            xs = cx + hx * scale * 0.10
            ys = cy + hy * scale * 0.08
            ax.fill(xs, ys, color=color, alpha=0.30, zorder=0)
        ax.grid(False)
        return

    # fallback: minimal
    ax.set_facecolor((1.0, 1.0, 1.0))
    ax.grid(True, which="both", color=(0.93, 0.93, 0.97), linewidth=0.6, alpha=0.8)


def _get_line_color(valence: float, valence_influence: float, color_theme: str, rng: np.random.Generator):
    # soft pastel palettes
    cold = np.array([122 / 255, 166 / 255, 216 / 255])   # soft blue
    warm = np.array([217 / 255, 143 / 255, 163 / 255])   # muted rose
    dreamy = np.array([205 / 255, 168 / 255, 232 / 255]) # lavender

    if color_theme == "auto":
        c = (1 - valence_influence * valence) * cold + (valence_influence * valence) * warm
        return tuple(c.tolist())
    elif color_theme == "warm":
        return tuple(warm.tolist())
    elif color_theme == "cool":
        return tuple(cold.tolist())
    elif color_theme == "neon":
        # still soft, just a bit more luminous
        return (190 / 255, 185 / 255, 255 / 255)
    elif color_theme == "mono":
        return (0.25, 0.25, 0.27)
    elif color_theme == "dreamy":
        return tuple(dreamy.tolist())
    elif color_theme == "random":
        base = rng.random(3) * 0.35 + 0.45  # mid pastel
        return tuple(base.tolist())
    else:
        return (0.25, 0.25, 0.27)


def generate_ecg_art(
    *,
    duration_sec: float,
    bpm: float,
    energy: float,
    valence: float,
    danceability: float,
    peak_height_scale: float = 1.0,
    color_theme: str = "auto",
    color_mode: str = "solid",
    line_width: float = 2.5,
    line_opacity: float = 1.0,
    line_style: str = "solid",
    glow_strength: float = 0.6,
    tempo_influence: float = 1.0,
    energy_influence: float = 1.0,
    valence_influence: float = 1.0,
    seed: int = 42,
    dpi: int = 150,
    background_style: str = "clean-minimal",
    annotate_text: Optional[str] = None,
) -> Tuple[Figure, bytes]:
    """Generate an ECG-like generative artwork as a Matplotlib figure and PNG bytes."""
    rng = np.random.default_rng(seed)

    # tempo influence on density
    tempo_factor = 0.2 + 1.8 * tempo_influence
    effective_bpm = max(20.0, bpm * tempo_factor)
    beats_per_sec = effective_bpm / 60.0
    num_beats = max(2, int(duration_sec * beats_per_sec))

    base = _generate_base_ecg(num_beats, points_per_beat=220)

    amp_scale = (0.25 + energy_influence * energy * 1.8) * peak_height_scale
    signal = base * amp_scale

    noise_level = 0.02 + 0.1 * energy + 0.15 * danceability
    noise = rng.normal(scale=noise_level, size=signal.shape)
    signal += noise

    x = np.linspace(0, duration_sec, signal.size)
    drift = 0.02 * np.sin(2 * np.pi * x / (duration_sec * 0.7))
    signal += drift

    y_min, y_max = float(signal.min()), float(signal.max())
    if abs(y_max - y_min) < 1e-6:
        y_min, y_max = -1.0, 1.0

    fig = plt.figure(figsize=(10, 3), dpi=dpi)
    ax = fig.add_subplot(111)

    _build_background(ax, x, y_min, y_max, background_style, rng)

    line_color = _get_line_color(valence, valence_influence, color_theme, rng)

    # main line / gradient
    if color_mode == "solid":
        ax.plot(
            x,
            signal,
            color=line_color,
            linewidth=line_width,
            alpha=line_opacity,
            linestyle=line_style,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=2,
        )
    else:
        points = np.array([x, signal]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        if color_mode == "gradient":
            base_c = np.array(line_color)
            other = np.array([1.0, 1.0, 1.0])
            colors = []
            for i in range(len(segments)):
                t = i / max(1, (len(segments) - 1))
                c = (1 - t) * base_c + t * other
                colors.append(tuple(c.tolist()))
        else:  # rainbow
            cmap = plt.get_cmap("plasma")
            colors = [cmap(i / max(1, (len(segments) - 1))) for i in range(len(segments))]
        lc = LineCollection(
            segments,
            colors=colors,
            linewidths=line_width,
            linestyles=line_style,
            alpha=line_opacity,
            zorder=2,
        )
        ax.add_collection(lc)

    # glow
    if glow_strength > 0:
        for i in range(1, 4):
            alpha = glow_strength * (0.22 / i) * line_opacity
            lw = line_width + 3 * i
            ax.plot(
                x,
                signal,
                color=line_color,
                linewidth=lw,
                alpha=alpha,
                linestyle=line_style,
                zorder=1,
            )

    # annotation (song title only, cursive-like)
    pad_min = y_min - 0.35 * (y_max - y_min)
    pad_max = y_max + 0.35 * (y_max - y_min)
    if annotate_text:
        ax.text(
            x[0] + 0.02 * (x[-1] - x[0]),
            pad_max - 0.06 * (pad_max - pad_min),
            annotate_text,
            fontsize=11,
            fontstyle="italic",
            fontfamily="cursive",
            color=(0.22, 0.22, 0.22),
            alpha=0.95,
            ha="left",
            va="top",
        )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(pad_min, pad_max)

    plt.tight_layout(pad=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    png_bytes = buf.getvalue()
    buf.close()
    return fig, png_bytes
