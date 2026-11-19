# RF Graffiti 📡🎨

**Write text and images into the radio spectrum with an ADALM-Pluto / Pluto+ SDR.**

The Pluto transmits a signal whose *spectrogram* is your picture. The same Pluto receives it and draws a live waterfall, and your text appears, scrolling through the spectrum. You can type new text live and it is on air in about a second.

<p align="center">
  <img src="docs/real_capture.png" height="420" alt="Real capture on a Pluto+ (loopback)">
  &nbsp;&nbsp;
  <img src="docs/demo.png" height="420" alt="Simulated waterfall with frequency and time axes">
</p>
<p align="center"><sub>Left: real Pluto+ loopback capture. Right: GUI (simulated): live spectrum, frequency axis in MHz, time axis in seconds.</sub></p>

Made by the IEEE Student Branch, University of Patras: Electronics SIG (RF/analog track).

---

## How it works

A waterfall shows **time on one axis and frequency on the other**, with brightness = power. So to draw a picture, we just choose how much power each frequency gets at each moment:

| Image | Signal |
|---|---|
| column | a subcarrier (one FFT bin, ~3.9 kHz wide) |
| row | one moment in time (one OFDM symbol) |
| pixel brightness | amplitude of that subcarrier |

For every row:

1. Build a spectrum: pixel brightness → subcarrier amplitude, **random phase** for each subcarrier (keeps the peak-to-average power ratio low).
2. **IFFT** → time-domain IQ samples.
3. Window and **overlap-add** consecutive symbols (no splatter at symbol edges).

This is OFDM with on-off keyed subcarriers (the same idea as Wi-Fi/4G, but every subcarrier carries a *pixel* instead of data). In signal-processing terms it is an **inverse STFT**: we synthesize a signal from the spectrogram we want, and the receiver's FFT waterfall turns it back into the picture. Ham radio's *Hellschreiber* (1920s) paints text in time and frequency in a similar way.

The whole image is transmitted from a **cyclic TX buffer**, so it loops forever without the PC having to stream samples.

## Hardware setup

> ⚠️ **Keep it cabled.** Transmitting over the air without a licence is illegal in most places. This project is meant for a closed loopback.

```
Pluto TX1 ──[ 30 dB attenuator ]──▶ Pluto RX1        (or ▶ spectrum analyzer)
```

- With the defaults (TX gain −20 dB, max Pluto output ≈ +7 dBm), RX1 sees about **−43 dBm**, well within safe limits.
- Use **TX1 → RX1**. On a Pluto+ the TX2/RX2 ports are not used by default.
- Tested with a **Pluto+** over USB (`ip:192.168.2.1`).

## Installation

### 1. libiio (system library)

- **Windows:** install `libiio-0.25-…-setup.exe` from the [libiio releases](https://github.com/analogdevicesinc/libiio/releases) and open a **new** terminal afterwards. Check with `Test-Path C:\Windows\System32\libiio.dll`.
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

### 3. Check the link

```bash
ping 192.168.2.1
python tools/tone_test.py          # expect: "... dB above floor -> OK"
```

## Usage

```bash
# Text (use \n for a new line)
python rf_graffiti.py --text "IEEE\nSB\nPATRAS"

# An image (logos with a transparent/white background work best)
python rf_graffiti.py --image logo.png

# Transmit only, and watch it on a spectrum analyzer in spectrogram mode
python rf_graffiti.py --text "IEEE" --tx-only

# No hardware: simulate, or save one screen as PNG
python rf_graffiti.py --text "HELLO" --dry-run
python rf_graffiti.py --text "HELLO" --save preview.png
```

**Live text:** click the box at the bottom of the window, type, press **Enter**. The Pluto reconnects and transmits the new text (~1 s pause).

The first ~2 s after start are a speed calibration: the script measures how fast your PC draws the waterfall and sets the loop length so the letters keep their proportions.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--text` / `--image` | `IEEE` | what to paint |
| `--freq` | `1e9` | centre frequency [Hz] |
| `--fs` | `1e6` | sample rate [Hz] = displayed span |
| `--tx-gain` / `--rx-gain` | `-20` / `20` | gains [dB] |
| `--cols` | `200` | image width in subcarriers (bandwidth = cols × fs / 256) |
| `--duration` | auto | loop length [s] |
| `--title` | `IEEE SB Patras` | title above the plot |
| `--flip` | off | flip the image if it is upside down on your analyzer |
| `--invert` | `auto` | invert image brightness (`yes`/`no`/`auto`) |
| `--dc-gap` | `2` | bins left empty around DC (hides the LO leakage spike) |
| `--buf-fix` | `4` | cyclic-buffer workaround, see Troubleshooting |
| `--uri` | `ip:192.168.2.1` | Pluto address (`usb:` also works) |

Run `python rf_graffiti.py -h` for all options.

## Troubleshooting

**`TypeError: argument of type 'NoneType' is not iterable` on `import adi` (Windows)**
The Python libiio bindings call `find_library("c")`, which returns `None` on modern Windows. Patch it:
```powershell
(Get-Content .venv\Lib\site-packages\iio\__init__.py) -replace 'find_library\("c"\)', '"msvcrt"' | Set-Content .venv\Lib\site-packages\iio\__init__.py
```

**`Fatal: program compiled against libxml 2 using libxml 20`**
A libxml DLL version clash on Windows. It is usually harmless. If it bothers you, look for a stray `C:\Windows\System32\libxml.dll` (not `libxml2.dll`) and rename it.

**The waterfall shows only noise and a centre line (no letters)**
On our setup only **the first 1/4 of a cyclic TX buffer was played**, most likely because the Python bindings and the installed libiio are different versions. Pure tones still look fine, but the picture (which starts with silence) disappears. Measure it:
```bash
python tools/loop_test.py --n 2000000
```
- reports ~25% → keep the default `--buf-fix 4` (the buffer is sent 4× so the played quarter is one full copy)
- reports ~100% → use `--buf-fix 1`

**Text is faint** → raise `--rx-gain` (e.g. 30). **"RX near clipping" warning** → lower `--rx-gain` or `--tx-gain`.

**Upside down on a spectrum analyzer** → `--flip`. Set the SA to spectrogram/waterfall mode, span ≈ `fs`, RBW 1–3 kHz.

## Repository layout

```
rf_graffiti.py        main script: image → IQ, TX, live waterfall GUI, live text
tools/tone_test.py    loopback sanity check (single tone)
tools/loop_test.py    measures how much of a cyclic TX buffer is actually played
docs/                 images for this README
requirements.txt
LICENSE               MIT
```

## Ideas / contributions

- Stream continuously instead of a cyclic buffer (instant text updates)
- Animated GIF → spectrum video
- Same trick on other SDRs (HackRF, USRP, LimeSDR)

Pull requests welcome.

## License

[MIT](LICENSE) © 2026 Vasileios Banakos, IEEE Student Branch, University of Patras
