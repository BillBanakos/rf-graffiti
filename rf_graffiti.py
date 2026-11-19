#!/usr/bin/env python3
"""
RF Graffiti - write text / images into the radio spectrum (Pluto SDR waterfall).

Each image row -> one time slice. Each image column -> one frequency bin.
Row spectrum (pixel brightness = bin amplitude, random phase) -> IFFT -> IQ.
TX runs as a cyclic buffer; the same Pluto receives and draws a live waterfall.

SETUP (keep it cabled - nothing radiates):
    Pluto TX1 --[30 dB attenuator]--> Pluto RX1   (or -> spectrum analyzer)
    Level at RX with defaults: ~+7 dBm max TX -20 dB gain -30 dB att = ~-43 dBm (safe)

INSTALL:
    pip install -r requirements.txt   (+ libiio, see README)

LIVE: type new text in the box at the bottom of the window and press Enter.

EXAMPLES:
    python rf_graffiti.py --text "IEEE"              # live TX + waterfall
    python rf_graffiti.py --image ieee_logo.png
    python rf_graffiti.py --text "IEEE SB PATRAS" --dry-run   # no hardware
    python rf_graffiti.py --text "IEEE" --tx-only   # view on SA instead
"""
import argparse
import gc
import time
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ---------------------------------------------------------------- image prep
def text_to_image(text, height=120):
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", height)
    except OSError:
        try:
            font = ImageFont.truetype("arialbd.ttf", height)
        except OSError:
            font = ImageFont.load_default()
    text = text.replace("\\n", "\n")
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    l, t, r, b = (int(v) for v in tmp.multiline_textbbox((0, 0), text, font=font, align="center",
                                        spacing=height // 5))
    pad = height // 6
    img = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(img).multiline_text((pad - l, pad - t), text, fill=255, font=font,
                                       align="center", spacing=height // 5)
    return img


def load_image(path, invert):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))  # transparent -> white
    img = Image.alpha_composite(bg, img).convert("L")
    if invert == "auto":
        invert = np.asarray(img).mean() > 127  # dark logo on light bg -> invert
    return ImageOps.invert(img) if invert else img


def prepare(img, n_cols, n_rows_max, binary):
    # keep aspect ratio: width -> n_cols bins, height scaled accordingly
    w, h = img.size
    rows = max(8, min(n_rows_max, int(round(h * n_cols / w))))
    img = img.resize((n_cols, rows), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    if binary:
        a = (a > 0.5).astype(np.float32)
    a[a < 0.05] = 0.0
    return a  # shape (rows, cols), 1 = bright


# ---------------------------------------------------------------- IQ synthesis
def synthesize(pix, fs, nfft, duration, dc_gap, flip, gap=0.35, seed=0):
    rng = np.random.default_rng(seed)
    # blank gap after the image so repeats are separated while looping
    pad = np.zeros((int(round(pix.shape[0] * gap)), pix.shape[1]), np.float32)
    pix = np.vstack([pix, pad])
    rows, cols = pix.shape
    # waterfall shows newest row on top -> send bottom row first so image is upright
    order = pix[::-1] if not flip else pix
    bins = np.arange(cols) - cols // 2            # centred around DC
    bins_idx = bins % nfft
    dc_mask = np.abs(bins) < dc_gap               # avoid LO leakage / RX DC spike
    hop = nfft // 2
    total = int(round(fs * duration / hop)) * hop
    n_sym = total // hop
    win = np.hanning(nfft + 1)[:-1].astype(np.float32)  # 50% OLA -> constant sum
    out = np.zeros(total + nfft, dtype=np.complex64)
    for k in range(n_sym):
        r = min(rows - 1, k * rows // n_sym)
        amp = order[r].copy()
        amp[dc_mask] = 0
        S = np.zeros(nfft, dtype=np.complex64)
        S[bins_idx] = amp * np.exp(2j * np.pi * rng.random(cols))
        out[k * hop:k * hop + nfft] += np.fft.ifft(S) * win
    out[:nfft] += out[total:total + nfft]          # wrap tail -> seamless cyclic loop
    out = out[:total]
    # normalise: RMS ~0.2 FS, soft limit rare peaks (multicarrier PAPR)
    rms = np.sqrt(np.mean(np.abs(out) ** 2)) + 1e-12
    out = out / rms * 0.2
    mag = np.abs(out)
    over = mag > 0.95
    out[over] *= 0.95 / mag[over]
    return out, rows


def auto_duration(pix, cols, nfft, rows_per_s, history, ax_aspect, gap=0.35):
    """seconds so the image keeps its aspect ratio on screen."""
    w_frac = cols / nfft
    h_frac = w_frac * (pix.shape[0] / pix.shape[1]) * ax_aspect  # of axes height
    return h_frac * history / rows_per_s * (1 + gap)


# ---------------------------------------------------------------- sources
class SimSource:
    """fake Pluto: samples taken at real-time position (drops like hardware)."""
    def __init__(self, a):
        self.a, self.iq, self.t0 = a, None, time.time()

    def set_iq(self, iq):
        self.iq, self.t0 = iq, time.time()

    def rx(self):
        n = self.a.rx_buf
        pos = int((time.time() - self.t0) * self.a.fs) % len(self.iq)
        x = np.take(self.iq, np.arange(pos, pos + n), mode="wrap")
        return x + (np.random.randn(n) + 1j * np.random.randn(n)) * 0.002

    def close(self):
        pass


class PlutoSource:
    def __init__(self, a):
        self.a, self.sdr = a, None
        self._open()

    def _open(self):
        import adi
        a = self.a
        s = adi.Pluto(a.uri)
        s.sample_rate = int(a.fs)
        s.tx_lo = int(a.freq)
        s.rx_lo = int(a.freq)
        s.tx_hardwaregain_chan0 = a.tx_gain
        s.gain_control_mode_chan0 = "manual"
        s.rx_hardwaregain_chan0 = a.rx_gain
        s.rx_buffer_size = a.rx_buf
        s.tx_cyclic_buffer = True
        self.sdr, self.tx_on = s, False

    def set_iq(self, iq):
        if self.tx_on:  # re-TX in same context doesn't update -> reconnect
            self.close()
            self.sdr = None
            gc.collect()
            self._open()
        self.sdr.tx(np.tile(iq, self.a.buf_fix) * 2 ** 14)
        self.tx_on = True
        for _ in range(3):
            self.sdr.rx()

    def rx(self):
        x = self.sdr.rx()
        if np.max(np.abs(x)) > 0.9 * 2 ** 11:
            print("WARNING: RX near clipping -> lower --rx-gain / --tx-gain")
        return x / 2 ** 11

    def close(self):
        for f in ("tx_destroy_buffer", "rx_destroy_buffer"):
            try:
                getattr(self.sdr, f)()
            except Exception:
                pass


# ---------------------------------------------------------------- waterfall UI
class Waterfall:
    def __init__(self, a, on_submit=None, save=None):
        import matplotlib
        if save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FormatStrFormatter
        self.plt, self.a, self.save = plt, a, save
        nfft, fs, fc, H = a.rx_nfft, a.fs, a.freq, a.history
        self.nfft = nfft
        self.data = np.full((H, nfft), np.nan, dtype=np.float32)
        self.win = np.hanning(nfft).astype(np.float32)
        self.fmhz = (fc + (np.arange(nfft) - nfft / 2) / nfft * fs) / 1e6
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(5.4, 9.6))  # 9:16 for reels
        try:
            self.fig.canvas.manager.set_window_title("RF Graffiti")
        except Exception:
            pass
        gs = self.fig.add_gridspec(3, 1, height_ratios=[1.3, 6, 0.35], hspace=0.08)
        self.ax_sp = self.fig.add_subplot(gs[0])
        self.ax = self.fig.add_subplot(gs[1], sharex=self.ax_sp)
        ext = [self.fmhz[0], self.fmhz[-1], H, 0]
        self.im = self.ax.imshow(self.data, aspect="auto", cmap="inferno",
                                 extent=ext, interpolation="bilinear")
        self.line, = self.ax_sp.plot(self.fmhz, np.full(nfft, np.nan), lw=1, color="#ffb000")
        self.ax_sp.set_ylabel("dB")
        self.ax_sp.grid(alpha=0.25)
        self.ax_sp.tick_params(labelbottom=False)
        self.ax.set_xlabel("Frequency (MHz)")
        self.ax.set_ylabel("Time (s ago)")
        self.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        self.ax.grid(axis="x", alpha=0.2, color="w")
        bw = a.cols_used / a.tx_nfft * fs
        self.ax_sp.set_title(f"{a.title}\nTX {fc/1e6:.3f} MHz  |  BW {bw/1e3:.0f} kHz",
                             fontsize=11, pad=8)
        if on_submit is not None:
            from matplotlib.widgets import TextBox
            axb = self.fig.add_subplot(gs[2])
            self.box = TextBox(axb, "Text ", initial=a.text_live,
                               color="#222222", hovercolor="#333333")
            self.box.on_submit(on_submit)
        self.fig.subplots_adjust(left=0.15, right=0.96, top=0.93, bottom=0.04)
        pos = self.ax.get_position()
        fw, fh = self.fig.get_size_inches()
        self.aspect = (pos.width * fw) / (pos.height * fh)  # waterfall axes w/h

    def set_time_axis(self, rows_per_s):
        H = self.data.shape[0]
        self.im.set_extent([self.fmhz[0], self.fmhz[-1], H / rows_per_s, 0])

    def push(self, iq):
        n = len(iq) // self.nfft
        if n == 0:
            return
        x = iq[: n * self.nfft].reshape(n, self.nfft) * self.win
        p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2, 0)
        self.data = np.roll(self.data, 1, axis=0)
        self.data[0] = 10 * np.log10(p + 1e-12)

    def draw(self):
        v = self.data[np.isfinite(self.data)]
        if v.size:
            lo, hi = np.percentile(v, [30, 99.7])
            self.im.set_clim(lo, hi)
            sp = np.nanmean(self.data[:3], 0)
            self.line.set_ydata(sp)
            self.ax_sp.set_ylim(lo - 8, max(hi, np.nanmax(sp)) + 5)
        self.im.set_data(self.data)
        if self.save:
            self.fig.savefig(self.save, dpi=150)
        else:
            self.plt.pause(0.001)

    def clear(self):
        self.data[:] = np.nan

    def alive(self):
        return bool(self.save) or self.plt.fignum_exists(self.fig.number)


def check_snr(x, a):
    m = a.tx_nfft
    P = np.abs(np.fft.fftshift(np.fft.fft(x[:m * (len(x) // m)].reshape(-1, m), axis=1),
                               axes=1)) ** 2
    P = P.mean(0)
    c, h = m // 2, a.cols_used // 2
    inb = np.r_[c - h:c - a.dc_gap, c + a.dc_gap:c + h]
    outb = np.r_[0:max(1, c - h - 4), min(m - 1, c + h + 4):m]
    return 10 * np.log10(P[inb].max() / np.median(P[outb]))


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text", help='text to paint (use \\n for new line)')
    p.add_argument("--image", help="image file (png/jpg) to paint")
    p.add_argument("--uri", default="ip:192.168.2.1", help="Pluto URI")
    p.add_argument("--freq", type=float, default=1.0e9, help="centre freq [Hz]")
    p.add_argument("--fs", type=float, default=1.0e6, help="sample rate [Hz]")
    p.add_argument("--duration", type=float, help="seconds per loop (default: auto)")
    p.add_argument("--history", type=int, default=200, help="waterfall rows on screen")
    p.add_argument("--cols", type=int, default=200, help="image width in FFT bins")
    p.add_argument("--rows", type=int, default=120, help="image height in rows")
    p.add_argument("--tx-nfft", type=int, default=256, help="TX IFFT size")
    p.add_argument("--rx-nfft", type=int, default=256, help="RX FFT size")
    p.add_argument("--rx-buf", type=int, default=8192, help="RX samples per waterfall row")
    p.add_argument("--tx-gain", type=float, default=-20, help="TX gain dB (-89..0)")
    p.add_argument("--rx-gain", type=float, default=20, help="RX gain dB")
    p.add_argument("--dc-gap", type=int, default=2, help="bins blanked around DC")
    p.add_argument("--binary", action="store_true", help="threshold image (crisper)")
    p.add_argument("--invert", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--flip", action="store_true", help="flip if upside down on your SA")
    p.add_argument("--title", default="IEEE SB Patras", help="title above plot")
    p.add_argument("--buf-fix", type=int, default=4,
                   help="tile TX buffer N times (workaround: only 1/4 of cyclic buffer plays "
                        "with mismatched libiio). Use 1 if libiio is fixed.")
    p.add_argument("--tx-only", action="store_true",
                   help="transmit only, no waterfall (view on a spectrum analyzer)")
    p.add_argument("--dry-run", action="store_true", help="no hardware, simulate")
    p.add_argument("--save", help="simulate one screen and save it as PNG (no hardware)")
    a = p.parse_args()
    if not a.text and not a.image:
        a.text = "IEEE"
    a.cols_used = min(a.cols, int(a.tx_nfft * 0.85))
    a.text_live = (a.text or "").replace("\\n", "\n").replace("\n", "\\n")

    state = {"pending": None, "rows_per_s": None}

    def build_iq(text=None):
        if text is not None:
            img, binary = text_to_image(text), True
        elif a.text:
            img, binary = text_to_image(a.text), True
        else:
            inv = {"auto": "auto", "yes": True, "no": False}[a.invert]
            img, binary = load_image(a.image, inv), a.binary
        pix = prepare(img, a.cols_used, a.rows, binary)
        dur = a.duration or auto_duration(pix, a.cols_used, a.tx_nfft,
                                          state["rows_per_s"], a.history, state["aspect"])
        dur = float(np.clip(dur, 0.2, 8.0))
        iq, _ = synthesize(pix, a.fs, a.tx_nfft, dur, a.dc_gap, a.flip)
        print(f"image {pix.shape[1]}x{pix.shape[0]} | loop {dur:.2f} s | "
              f"{state['rows_per_s']:.0f} rows/s")
        return iq

    def on_submit(txt):
        txt = txt.strip()
        if txt:
            state["pending"] = txt

    if a.tx_only:
        if a.dry_run or a.save:
            sys.exit("--tx-only needs hardware")
        state["rows_per_s"], state["aspect"] = a.fs / a.rx_buf, 0.56
        src = PlutoSource(a)
        src.set_iq(build_iq())
        print(f"check: {check_snr(src.rx(), a):.1f} dB above floor (>15 dB = OK)")
        print(f"transmitting at {a.freq/1e6:.3f} MHz. Set SA to spectrogram, "
              f"span ~{a.fs/1e6:.1f} MHz, RBW 1-3 kHz.")
        try:
            input("Enter to stop\n")
        except KeyboardInterrupt:
            pass
        finally:
            src.close()
            print("TX stopped.")
        return

    wf = Waterfall(a, on_submit=None if a.save else on_submit, save=a.save)
    state["aspect"] = wf.aspect

    # waterfall speed (drawing limits it), measured without touching the Pluto
    if a.save:
        a.dry_run = True
    print("calibrating waterfall speed (2 s)...")
    fake = (np.random.randn(a.rx_buf) + 1j * np.random.randn(a.rx_buf)).astype(np.complex64)
    t0, n = time.time(), 0
    while time.time() - t0 < (0.2 if a.save else 2.0):
        wf.push(fake)
        wf.draw()
        n += 1
    t_proc = (time.time() - t0) / n
    state["rows_per_s"] = 25.0 if a.save else 1.0 / (t_proc + a.rx_buf / a.fs)
    wf.clear()
    wf.set_time_axis(state["rows_per_s"])

    src = SimSource(a) if a.dry_run else PlutoSource(a)
    src.set_iq(build_iq())
    if not a.dry_run:
        print(f"check: {check_snr(src.rx(), a):.1f} dB above floor (>15 dB = OK)")
    print("running. Type in the box + Enter to change text. Close window to stop.")

    try:
        if a.save:  # render one full screen (simulated time) and save
            iq = src.iq
            for k in range(a.history):
                pos = int(k * a.fs / state["rows_per_s"])
                x = np.take(iq, np.arange(pos, pos + a.rx_buf), mode="wrap")
                wf.push(x + (np.random.randn(a.rx_buf) + 1j * np.random.randn(a.rx_buf)) * 0.002)
            wf.draw()
            print("saved", a.save)
            return
        while wf.alive():
            if state["pending"] is not None:
                txt, state["pending"] = state["pending"], None
                print(f"new text: {txt!r}")
                src.set_iq(build_iq(txt.replace("\\n", "\n")))
            wf.push(src.rx())
            wf.draw()
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        print("TX stopped.")


if __name__ == "__main__":
    main()
