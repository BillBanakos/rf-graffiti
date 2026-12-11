#!/usr/bin/env python3
"""
RF Graffiti - paint live text & photos into the radio spectrum with SDR.

Launch with no arguments to open the live interactive studio:
  - Auto-discovers connected SDRs (ADALM-Pluto / Pluto+ / IIO, SoapySDR)
  - Reads hardware attributes (LO range, sample rate, gains, channels, firmware)
  - Auto-calibrates loopback gain, SNR, and cyclic buffer ratio (no manual tests!)
  - Live text input inside the window (Enter = transmit)
  - Drag & drop any photo (or Ctrl+V paste) directly onto the window

SETUP (keep it cabled - nothing radiates):
    Pluto TX1 --[30 dB attenuator]--> Pluto RX1   (or -> spectrum analyzer)

EXAMPLES:
    python rf_graffiti.py                               # auto-find SDR + live UI
    python rf_graffiti.py --text "IEEE\\nSB\\nPATRAS"     # preload text
    python rf_graffiti.py --image logo.png              # preload photo/logo
    python rf_graffiti.py --dry-run                     # simulation mode
    python rf_graffiti.py --tx-only                     # headless TX (for SA)
    python rf_graffiti.py --scan                        # list detected SDRs & attrs
    python rf_graffiti.py --text "HELLO" --save out.png # headless PNG preview
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from rfg.dsp import (
    auto_duration,
    check_snr,
    load_image,
    prepare,
    synthesize,
    text_to_image,
)
from rfg.sdr import (
    SimSource,
    discover_sdrs,
    open_source,
)


def _save_preview_png(a: argparse.Namespace) -> None:
    """Headless render of one simulated waterfall screen to PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    cols_used = min(a.cols, int(a.tx_nfft * 0.85))
    if a.image:
        img = load_image(a.image, invert=a.invert, autocontrast=True)
        binary = a.binary
        perceptual_db = 0.0 if binary else 26.0
    else:
        img = text_to_image(a.text or "IEEE")
        binary = True
        perceptual_db = 0.0

    pix = prepare(img, cols_used, a.rows, binary=binary)
    rows_per_s = 30.0
    ax_aspect = 0.65
    dur = a.duration or auto_duration(pix, cols_used, a.tx_nfft, rows_per_s, a.history, ax_aspect)
    dur = float(np.clip(dur, 0.3, 8.0))
    iq, _ = synthesize(
        pix,
        fs=a.fs,
        nfft=a.tx_nfft,
        duration=dur,
        dc_gap=a.dc_gap,
        flip=a.flip,
        perceptual_db=perceptual_db,
    )

    nfft, fs, fc, H = a.rx_nfft, a.fs, a.freq, a.history
    win = np.hanning(nfft).astype(np.float32)
    data = np.full((H, nfft), np.nan, dtype=np.float32)
    rng = np.random.default_rng(42)

    for k in range(H):
        pos = int(k * fs / rows_per_s) % len(iq)
        x = np.take(iq, np.arange(pos, pos + a.rx_buf), mode="wrap")
        noise = (rng.standard_normal(a.rx_buf) + 1j * rng.standard_normal(a.rx_buf)).astype(np.complex64) * 0.0025
        sig = x + noise
        n = len(sig) // nfft
        blocks = sig[: n * nfft].reshape(n, nfft) * win
        p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(blocks, axis=1), axes=1)) ** 2, axis=0)
        data = np.roll(data, 1, axis=0)
        data[0] = 10.0 * np.log10(p + 1e-12)

    fmhz = (fc + (np.arange(nfft) - nfft / 2) / nfft * fs) / 1e6
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(5.4, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 6.0], hspace=0.08)
    ax_sp = fig.add_subplot(gs[0])
    ax_wf = fig.add_subplot(gs[1], sharex=ax_sp)

    lo, hi = np.percentile(data[np.isfinite(data)], [25, 99.6])
    if hi - lo < 6.0:
        hi = lo + 6.0
    ax_wf.imshow(
        data,
        aspect="auto",
        cmap="inferno",
        extent=[fmhz[0], fmhz[-1], H / rows_per_s, 0],
        vmin=lo,
        vmax=hi,
        interpolation="bilinear",
    )
    sp = np.nanmean(data[:3], axis=0)
    ax_sp.plot(fmhz, sp, lw=1.1, color="#ffb000")
    ax_sp.set_ylim(lo - 6, max(hi, float(np.nanmax(sp))) + 5)
    ax_sp.set_ylabel("dB")
    ax_sp.grid(alpha=0.25)
    ax_sp.tick_params(labelbottom=False)

    ax_wf.set_xlabel("Frequency (MHz)")
    ax_wf.set_ylabel("Time (s ago)")
    ax_wf.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_wf.grid(axis="x", alpha=0.2, color="w")

    bw = cols_used / a.tx_nfft * fs
    ax_sp.set_title(
        f"{a.title}\nTX {fc / 1e6:.3f} MHz  |  BW {bw / 1e3:.0f} kHz",
        fontsize=11,
        pad=8,
    )
    fig.subplots_adjust(left=0.15, right=0.96, top=0.92, bottom=0.07)
    fig.savefig(a.save, dpi=150)
    plt.close(fig)
    print(f"Saved preview to {a.save} ({pix.shape[1]}x{pix.shape[0]} bins, loop {dur:.2f} s)")


def _run_tx_only(a: argparse.Namespace) -> None:
    """Headless TX-only mode with automatic SDR discovery & attribute detection."""
    if a.dry_run:
        sys.exit("--tx-only requires SDR hardware (remove --dry-run)")

    print("Scanning for connected SDR hardware...")
    devices = discover_sdrs(preferred_uri=a.uri)
    if not devices:
        sys.exit("No TX-capable SDR found. Connect your Pluto/SDR and retry (or pass --uri).")

    info = devices[0]
    print("\n".join(info.summary_lines()))
    src = open_source(
        info=info,
        fs=a.fs,
        freq=a.freq,
        rx_buf=a.rx_buf,
        tx_gain=a.tx_gain,
        rx_gain=a.rx_gain,
        buf_fix=a.buf_fix,
        auto_calibrate=not a.no_autocal,
        status_cb=print,
    )

    cols_used = min(a.cols, int(a.tx_nfft * 0.85))
    fs = getattr(src, "fs", a.fs)
    freq = getattr(src, "freq", a.freq)

    def send_payload(text_val=None, image_val=None):
        if image_val:
            img = load_image(image_val, invert=a.invert, autocontrast=True)
            binary = a.binary
            perceptual_db = 0.0 if binary else 26.0
        else:
            img = text_to_image(text_val or "IEEE")
            binary = True
            perceptual_db = 0.0
        pix = prepare(img, cols_used, a.rows, binary=binary)
        dur = a.duration or auto_duration(pix, cols_used, a.tx_nfft, 30.0, a.history, 0.65)
        dur = float(np.clip(dur, 0.4, 7.5))
        iq, _ = synthesize(
            pix,
            fs=fs,
            nfft=a.tx_nfft,
            duration=dur,
            dc_gap=a.dc_gap,
            flip=a.flip,
            perceptual_db=perceptual_db,
            max_samples=src.max_iq_samples,
        )
        src.set_iq(iq)
        print(f"Transmitting {pix.shape[1]}x{pix.shape[0]} | loop {dur:.2f} s @ {freq/1e6:.3f} MHz")

    try:
        send_payload(text_val=a.text, image_val=a.image)
        print(
            f"Set spectrum analyzer to spectrogram, center {freq/1e6:.3f} MHz, "
            f"span ~{fs/1e6:.2f} MHz, RBW 1-3 kHz."
        )
        print("Type new text (or an image file path) + Enter to update live, or empty Enter to stop:")
        while True:
            line = input("> ").strip()
            if not line:
                break
            p = Path(line.strip('"').strip("'"))
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}:
                send_payload(image_val=str(p))
            else:
                send_payload(text_val=line)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        src.close()
        print("TX stopped.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--text", help="initial text to paint (use \\n for new line)")
    p.add_argument("--image", help="initial photo/image file (png/jpg/webp/...) to paint")
    p.add_argument("--uri", default=None, help="optional SDR URI override (default: auto-discover)")
    p.add_argument("--freq", type=float, default=1.0e9, help="centre frequency [Hz]")
    p.add_argument("--fs", type=float, default=1.0e6, help="sample rate / displayed span [Hz]")
    p.add_argument("--duration", type=float, default=None, help="seconds per loop (default: auto)")
    p.add_argument("--history", type=int, default=240, help="waterfall rows on screen")
    p.add_argument("--cols", type=int, default=200, help="image width in FFT bins")
    p.add_argument("--rows", type=int, default=140, help="max image height in rows")
    p.add_argument("--tx-nfft", type=int, default=256, help="TX IFFT size")
    p.add_argument("--rx-nfft", type=int, default=256, help="RX FFT size")
    p.add_argument("--rx-buf", type=int, default=8192, help="RX samples per read")
    p.add_argument("--tx-gain", type=float, default=-20.0, help="initial TX gain [dB]")
    p.add_argument("--rx-gain", type=float, default=20.0, help="initial RX gain [dB]")
    p.add_argument("--dc-gap", type=int, default=2, help="bins blanked around DC")
    p.add_argument("--binary", action="store_true", help="threshold image (crisper for logos)")
    p.add_argument("--invert", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--flip", action="store_true", help="flip image vertically")
    p.add_argument("--title", default="RF Graffiti — IEEE SB Patras", help="title above plot")
    p.add_argument(
        "--buf-fix",
        type=int,
        default=None,
        help="manual TX buffer tiling multiplier (default: auto-detected via calibration)",
    )
    p.add_argument("--no-autocal", action="store_true", help="skip automatic startup calibration")
    p.add_argument("--scan", action="store_true", help="auto-detect SDRs, print attributes, and exit")
    p.add_argument("--tx-only", action="store_true", help="transmit only, no GUI (for spectrum analyzer)")
    p.add_argument("--dry-run", action="store_true", help="start in simulation mode (no hardware)")
    p.add_argument("--save", help="simulate one screen and save as PNG (headless)")
    return p


def main() -> int:
    a = build_parser().parse_args()

    if a.scan:
        print("Scanning for connected SDR hardware...")
        devices = discover_sdrs(preferred_uri=a.uri)
        if not devices:
            print("No physical TX-capable SDRs detected.")
            return 0
        for idx, info in enumerate(devices, 1):
            print(f"\n[{idx}] " + "\n    ".join(info.summary_lines()))
        return 0

    if a.save:
        _save_preview_png(a)
        return 0

    if a.tx_only:
        _run_tx_only(a)
        return 0

    from rfg.gui import GUIConfig, launch_gui

    cfg = GUIConfig(
        text=a.text,
        image=a.image,
        uri=a.uri,
        freq=a.freq,
        fs=a.fs,
        duration=a.duration,
        history=a.history,
        cols=a.cols,
        rows=a.rows,
        tx_nfft=a.tx_nfft,
        rx_nfft=a.rx_nfft,
        rx_buf=a.rx_buf,
        tx_gain=a.tx_gain,
        rx_gain=a.rx_gain,
        dc_gap=a.dc_gap,
        binary=a.binary,
        invert=a.invert,
        flip=a.flip,
        title=a.title,
        buf_fix=a.buf_fix,
        dry_run=a.dry_run,
        auto_calibrate=not a.no_autocal,
    )
    return launch_gui(cfg)


if __name__ == "__main__":
    sys.exit(main())
