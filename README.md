# RF Graffiti 📡🎨

**Write live text and drag-and-drop photos into the radio spectrum with an SDR (ADALM-Pluto / Pluto+ / AD936x, or SoapySDR).**

The SDR transmits a signal whose *spectrogram* is your text or photo. The same SDR receives it and renders a smooth live waterfall in real time. Just run `python rf_graffiti.py` — it automatically discovers your SDR, reads its hardware attributes, calibrates gain & cyclic buffer ratio (no separate test scripts needed!), and opens the live studio window.

<p align="center">
  <img src="docs/real_capture.png" height="420" alt="Real capture on a Pluto+ (loopback)">
  &nbsp;&nbsp;
  <img src="docs/demo.png" height="420" alt="Simulated waterfall with frequency and time axes">
</p>
<p align="center"><sub>Left: real Pluto+ loopback capture. Right: waterfall with frequency and time axes.</sub></p>

Made by the IEEE Student Branch, University of Patras: Electronics SIG (RF/analog track).

---

## Highlights

- **Live interactive desktop studio** (`PySide6` / `PyQt`): smooth 30+ FPS spectrum + waterfall display with hover crosshair readout (`MHz`, `dB`, `seconds ago`), colormaps, DC-spike suppression, and live TX preview.
- **Write live inside the window**: type single- or multi-line text (`Shift+Enter` for new line) and press **Enter** (or click **Transmit Text**) to transmit immediately without freezing the UI.
- **Drag & drop any photo**: drop any `.png`, `.jpg`, `.webp`, `.bmp`, or `.gif` anywhere onto the running window (or press **`Ctrl+V`** to paste a screenshot, or click **Photo...**). Handles phone EXIF rotation, transparent logos, auto-contrast, and perceptual dB grayscale mapping so real photos look crisp in the waterfall.
- **Automatic SDR discovery & attribute detection**: scans USB & network IIO contexts (`iio.scan_contexts()`, `ip:192.168.2.1`, `ip:pluto.local`, `ip:192.168.3.1`, plus optional `SoapySDR`), reads exact hardware capabilities (chip/model, channels, LO range, sample rate range, TX/RX gain ranges, RF bandwidth, firmware, temperature), and automatically clamps controls to hardware limits.
- **Zero-test built-in auto-calibration**: on connect, a fast (~1.2 s) single-pass probe automatically checks loopback SNR, tunes RX/TX gain out of clipping, and measures the cyclic TX buffer playback ratio (`--buf-fix 1/2/4`) — no need to run `tools/tone_test.py` or `tools/loop_test.py` first.
- **Zero-config Windows `pylibiio` fix**: automatically patches the `find_library("c") -> None` bug on Windows at runtime.
- **Seamless Simulation fallback**: if no SDR is plugged in, starts immediately in Simulation Mode; plug in your SDR later and click **Rescan**.

---

## How it works

A waterfall shows **time on one axis and frequency on the other**, with brightness = power. So to draw a picture, we choose how much power each frequency gets at each moment:

| Image | Signal |
|---|---|
| column | a subcarrier (one FFT bin, ~3.9 kHz wide at 1 MSPS / 256-pt) |
| row | one moment in time (one OFDM symbol) |
| pixel brightness | amplitude of that subcarrier (perceptually dB-mapped for photos) |

For every row:

1. Build a spectrum: pixel brightness → subcarrier amplitude, **random phase** for each subcarrier (keeps peak-to-average power ratio low).
2. **IFFT** → time-domain IQ samples.
3. Window and **overlap-add** consecutive symbols (clean spectral edges).

This is OFDM with amplitude-modulated subcarriers (an **inverse STFT**): we synthesize a signal from the target spectrogram, and the receiver's FFT waterfall turns it back into your text or photo.

## Hardware setup

> ⚠️ **Keep it cabled.** Transmitting over the air without a licence is illegal in most places. This project is meant for a closed loopback.

```
Pluto TX1 ──[ 30 dB attenuator ]──▶ Pluto RX1        (or ▶ spectrum analyzer)
```

- With the defaults (TX gain −20 dB, max Pluto output ≈ +7 dBm), RX1 sees about **−43 dBm**, well within safe limits.
- Use **TX1 → RX1**. On a Pluto+ the TX2/RX2 ports are not used by default.
- Tested with a **Pluto+** over USB (`ip:192.168.2.1` / `usb:`).

## Installation

### 1. libiio (system library, for Pluto / IIO SDRs)

- **Windows:** install `libiio-0.25-…-setup.exe` from the [libiio releases](https://github.com/analogdevicesinc/libiio/releases) and open a **new** terminal afterwards.
- **Linux:** `sudo apt install libiio0 libiio-utils` (or build from source).
- **macOS:** install the `.pkg` from the libiio releases.

### 2. Python packages

```bash
git clone https://github.com/<your-user>/rf-graffiti.git
cd rf-graffiti
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Just run it! Auto-discovers SDR, reads attributes, auto-calibrates, opens live GUI
python rf_graffiti.py

# Preload text or a photo/logo
python rf_graffiti.py --text "IEEE\nSB\nPATRAS"
python rf_graffiti.py --image logo.png

# Inspect all connected SDRs and their auto-detected attributes
python rf_graffiti.py --scan

# Transmit only (headless, for viewing on a spectrum analyzer; supports live text/image paths in terminal)
python rf_graffiti.py --tx-only

# Start directly in simulation mode, or save a headless PNG preview
python rf_graffiti.py --dry-run
python rf_graffiti.py --text "HELLO" --save preview.png
```

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--text` / `--image` | `IEEE` | initial text or photo/logo to paint |
| `--uri` | auto | optional SDR URI override (`ip:192.168.2.1`, `usb:...`) |
| `--freq` | `1e9` | centre frequency [Hz] (auto-clamped to SDR range) |
| `--fs` | `1e6` | sample rate / displayed span [Hz] |
| `--tx-gain` / `--rx-gain` | `-20` / `20` | initial gains [dB] (auto-tuned on connect) |
| `--buf-fix` | auto | cyclic-buffer multiplier (auto-detected on connect) |
| `--no-autocal` | off | skip the ~1.2 s startup auto-calibration |
| `--cols` / `--rows` | `200` / `140` | spectrogram resolution in FFT bins × rows |
| `--duration` | auto | loop length [s] |
| `--binary` | off | threshold image to crisp on/off pixels |
| `--invert` | `auto` | invert image brightness (`auto`/`yes`/`no`) |
| `--flip` | off | flip image vertically |
| `--scan` | off | list detected SDRs & hardware attributes and exit |
| `--dry-run` | off | start in simulation mode without scanning hardware |
| `--save` | — | render one simulated waterfall screen to PNG (headless) |

Run `python rf_graffiti.py -h` for all options.

## Repository layout

```
rf_graffiti.py        CLI entry point (live GUI, --tx-only, --scan, --save)
rfg/dsp.py            text/photo loading (EXIF, alpha, contrast), dB-perceptual OFDM IQ synthesis
rfg/sdr.py            SDR auto-discovery, hardware attribute inspection, single-pass auto-calibration
rfg/gui.py            native dark Qt GUI: fast waterfall, live text box, photo drag-and-drop, SDR panel
tools/tone_test.py    standalone legacy loopback tone test (now built into auto-calibration)
tools/loop_test.py    standalone legacy cyclic-buffer test (now built into auto-calibration)
docs/                 images for this README
requirements.txt
LICENSE               MIT
```

## License

[MIT](LICENSE) © 2026 Vasileios Banakos, IEEE Student Branch, University of Patras
