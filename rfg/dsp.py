"""Image/text preparation, OFDM spectrogram IQ synthesis, and spectrum helpers."""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


_FONT_CANDIDATES = (
    "DejaVuSans-Bold.ttf",
    "arialbd.ttf",
    "segoeuib.ttf",
    "LiberationSans-Bold.ttf",
    "NotoSans-Bold.ttf",
    "FreeSansBold.ttf",
    # Common explicit OS paths
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def find_font(height: int = 120) -> ImageFont.ImageFont:
    """Return a crisp bold TrueType font across Windows/Linux/macOS."""
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, height)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=height)
    except TypeError:
        return ImageFont.load_default()


def text_to_image(text: str, height: int = 120) -> Image.Image:
    """Render single- or multi-line text onto a black grayscale canvas."""
    font = find_font(height)
    clean = (text or "").replace("\\n", "\n").strip("\r")
    if not clean.strip():
        clean = " "
    spacing = max(4, height // 5)
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    l, t, r, b = (
        int(v)
        for v in tmp.multiline_textbbox(
            (0, 0), clean, font=font, align="center", spacing=spacing
        )
    )
    w = max(1, r - l)
    h = max(1, b - t)
    pad = max(4, height // 6)
    img = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(img).multiline_text(
        (pad - l, pad - t),
        clean,
        fill=255,
        font=font,
        align="center",
        spacing=spacing,
    )
    return img


def load_image(
    source: Union[str, os.PathLike, bytes, Image.Image],
    invert: Union[str, bool] = "auto",
    autocontrast: bool = True,
) -> Image.Image:
    """Load an image from path, bytes, or PIL Image and normalize it to grayscale.

    Handles EXIF orientation (phone photos), transparent PNG logos (both dark and
    light foregrounds), optional auto-contrast, and smart auto-inversion.
    """
    if isinstance(source, Image.Image):
        raw = source.copy()
    elif isinstance(source, (bytes, bytearray)):
        raw = Image.open(io.BytesIO(source))
    else:
        raw = Image.open(Path(source))

    # Fix EXIF orientation so phone photos aren't sideways/upside-down
    try:
        raw = ImageOps.exif_transpose(raw)
    except Exception:
        pass

    rgba = raw.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    has_transparency = bool(np.any(alpha < 250))

    if has_transparency:
        opaque = alpha > 128
        if np.any(opaque):
            lum = (
                0.299 * arr[opaque, 0]
                + 0.587 * arr[opaque, 1]
                + 0.114 * arr[opaque, 2]
            )
            # Light logo on transparent bg -> composite over black so it stays visible
            # Dark logo on transparent bg -> composite over white (auto-invert flips it)
            bg_val = 0 if float(np.mean(lum)) >= 140.0 else 255
        else:
            bg_val = 255
        bg = Image.new("RGBA", rgba.size, (bg_val, bg_val, bg_val, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = rgba.convert("L")

    if autocontrast:
        try:
            gray = ImageOps.autocontrast(gray, cutoff=1)
        except Exception:
            pass

    if invert == "auto":
        g = np.asarray(gray, dtype=np.float32)
        if g.size > 0:
            border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
            border_mean = float(np.mean(border))
            overall_mean = float(np.mean(g))
            # Invert graphics/logos/documents on bright white backgrounds,
            # while leaving normal natural photos un-inverted.
            do_invert = (border_mean > 205.0 and overall_mean > 145.0) or (
                has_transparency and overall_mean > 140.0
            )
        else:
            do_invert = False
    elif isinstance(invert, str):
        do_invert = invert.lower() in ("yes", "true", "1", "on")
    else:
        do_invert = bool(invert)

    return ImageOps.invert(gray) if do_invert else gray


def prepare(
    img: Image.Image,
    n_cols: int,
    n_rows_max: int,
    binary: bool = False,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Resize grayscale image to spectrogram grid (rows x n_cols), values in [0, 1]."""
    w, h = img.size
    w = max(1, w)
    h = max(1, h)
    n_cols = max(8, int(n_cols))
    n_rows_max = max(8, int(n_rows_max))
    rows = max(8, min(n_rows_max, int(round(h * n_cols / w))))
    resized = img.resize((n_cols, rows), Image.Resampling.LANCZOS)
    a = np.asarray(resized, dtype=np.float32) / 255.0

    if abs(contrast - 1.0) > 1e-3:
        a = np.clip((a - 0.5) * float(contrast) + 0.5, 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-3 and gamma > 0:
        a = np.power(np.clip(a, 0.0, 1.0), float(gamma))

    if binary:
        a = (a > 0.5).astype(np.float32)
    a[a < 0.03] = 0.0
    return a


def synthesize(
    pix: np.ndarray,
    fs: float,
    nfft: int,
    duration: float,
    dc_gap: int = 2,
    flip: bool = False,
    gap: float = 0.35,
    seed: int = 0,
    perceptual_db: float = 26.0,
    max_samples: int | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize cyclic complex64 IQ samples whose spectrogram matches `pix`.

    For grayscale photos, `perceptual_db` maps brightness exponentially to
    subcarrier amplitude so intensity renders linearly on a dB waterfall.
    """
    rng = np.random.default_rng(seed)
    # Waterfall shows newest row on top -> transmit bottom row first so it's upright.
    # Append the blank separator gap *after* the image so live updates appear immediately at t=0.
    order = pix[::-1] if not flip else pix.astype(np.float32, copy=True)
    pad_rows = max(1, int(round(order.shape[0] * gap))) if gap > 0 else 0
    if pad_rows > 0:
        pad = np.zeros((pad_rows, order.shape[1]), np.float32)
        order = np.vstack([order, pad])

    rows, cols = order.shape

    # Perceptual dB scaling for grayscale photos (leaves binary 0/1 pixels unchanged)
    if perceptual_db and perceptual_db > 0:
        nz = order > 0.0
        amp_map = np.zeros_like(order, dtype=np.float32)
        amp_map[nz] = np.power(
            10.0, ((order[nz] - 1.0) * float(perceptual_db)) / 20.0
        ).astype(np.float32)
    else:
        amp_map = order

    bins = np.arange(cols) - cols // 2
    bins_idx = bins % nfft
    dc_mask = np.abs(bins) < int(dc_gap)

    hop = max(1, nfft // 2)
    total = max(nfft, int(round(fs * duration / hop)) * hop)
    if max_samples is not None and total > max_samples:
        total = max(nfft, (int(max_samples) // hop) * hop)
    n_sym = max(1, total // hop)

    win = np.hanning(nfft + 1)[:-1].astype(np.float32)  # 50% OLA -> constant sum
    out = np.zeros(total + nfft, dtype=np.complex64)

    for k in range(n_sym):
        r = min(rows - 1, k * rows // n_sym)
        amp = amp_map[r].copy()
        amp[dc_mask] = 0.0
        S = np.zeros(nfft, dtype=np.complex64)
        phases = np.exp(2j * np.pi * rng.random(cols)).astype(np.complex64)
        S[bins_idx] = amp * phases
        out[k * hop : k * hop + nfft] += np.fft.ifft(S).astype(np.complex64) * win

    # Seamless cyclic wrap
    out[:nfft] += out[total : total + nfft]
    out = out[:total]

    # Normalize: RMS ~0.2 FS, soft-limit rare PAPR peaks
    rms = float(np.sqrt(np.mean(np.abs(out) ** 2)))
    if rms > 1e-12:
        out = out / rms * np.float32(0.2)
        mag = np.abs(out)
        over = mag > 0.95
        if np.any(over):
            out[over] *= (0.95 / mag[over]).astype(np.float32)

    return out, rows


def auto_duration(
    pix: np.ndarray,
    cols: int,
    nfft: int,
    rows_per_s: float,
    history: int,
    ax_aspect: float,
    gap: float = 0.35,
) -> float:
    """Compute loop duration [s] so the image keeps its aspect ratio on screen."""
    if rows_per_s <= 0 or pix.shape[1] <= 0 or nfft <= 0:
        return 2.0
    w_frac = cols / float(nfft)
    h_frac = w_frac * (pix.shape[0] / float(pix.shape[1])) * max(0.1, ax_aspect)
    return float(h_frac * history / rows_per_s * (1.0 + gap))


def compute_spectrum_db(iq: np.ndarray, nfft: int, win: np.ndarray) -> np.ndarray | None:
    """Average windowed FFT power spectrum of `iq` in dB."""
    n = len(iq) // nfft
    if n <= 0:
        return None
    x = iq[: n * nfft].reshape(n, nfft) * win
    p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2, axis=0)
    return (10.0 * np.log10(p + 1e-12)).astype(np.float32)


def check_snr(x: np.ndarray, tx_nfft: int, cols_used: int, dc_gap: int = 2) -> float:
    """Measure peak in-band power above out-of-band median floor [dB]."""
    m = int(tx_nfft)
    n_blocks = len(x) // m
    if n_blocks <= 0:
        return 0.0
    blocks = x[: m * n_blocks].reshape(n_blocks, m)
    win = np.hanning(m).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft(blocks * win, axis=1), axes=1)) ** 2
    P = P.mean(axis=0)
    c = m // 2
    h = min(c - 1, cols_used // 2)
    inb = np.r_[max(0, c - h) : max(0, c - dc_gap), min(m, c + dc_gap) : min(m, c + h)]
    outb = np.r_[0 : max(1, c - h - 4), min(m - 1, c + h + 4) : m]
    if inb.size == 0 or outb.size == 0:
        return 0.0
    floor = float(np.median(P[outb])) + 1e-18
    peak = float(np.max(P[inb])) + 1e-18
    return float(10.0 * np.log10(peak / floor))


def get_colormap_lut(name: str = "inferno") -> np.ndarray:
    """Return a (256, 3) uint8 RGB lookup table for waterfall rendering."""
    try:
        import matplotlib

        cmap = matplotlib.colormaps.get_cmap(name)
        vals = cmap(np.linspace(0.0, 1.0, 256))[:, :3]
        return np.clip(np.round(vals * 255.0), 0, 255).astype(np.uint8)
    except Exception:
        # Pure-NumPy inferno-like fallback
        t = np.linspace(0.0, 1.0, 256)
        r = np.clip(255 * np.power(t, 0.55), 0, 255)
        g = np.clip(255 * np.power(np.maximum(0, (t - 0.25) / 0.75), 1.4), 0, 255)
        b = np.clip(255 * np.sin(np.pi * np.power(t, 0.85)) * 0.75 + 255 * np.power(t, 4.0) * 0.6, 0, 255)
        return np.stack([r, g, b], axis=1).astype(np.uint8)
