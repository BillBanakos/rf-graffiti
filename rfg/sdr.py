"""Automatic SDR discovery, hardware attribute inspection, single-pass auto-calibration,
and thread-safe SDR sources (ADALM-Pluto / Pluto+ / IIO, optional SoapySDR, Simulation).
"""
from __future__ import annotations

import concurrent.futures
import ctypes.util
import gc
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


# ---------------------------------------------------------------- Windows libiio fix
_LIBIIO_PATCHED = False


def patch_windows_libiio() -> None:
    """Fix pylibiio crash on Windows where ctypes.util.find_library('c') returns None."""
    global _LIBIIO_PATCHED
    if _LIBIIO_PATCHED or sys.platform != "win32":
        return
    _orig = ctypes.util.find_library

    def _patched(name: str):
        res = _orig(name)
        if res is None and name == "c":
            return "msvcrt"
        return res

    ctypes.util.find_library = _patched
    _LIBIIO_PATCHED = True


# ---------------------------------------------------------------- Data models
@dataclass
class SDRInfo:
    """Hardware attributes automatically discovered from an SDR device."""

    backend: str  # "pluto", "soapy", "sim"
    uri: str
    name: str
    model: str = "Unknown"
    serial: str = ""
    firmware: str = ""
    tx_channels: int = 1
    rx_channels: int = 1
    full_duplex: bool = True
    freq_range_hz: tuple[float, float] = (70e6, 6.0e9)
    fs_range_hz: tuple[float, float] = (520_834.0, 61_440_000.0)
    tx_gain_range_db: tuple[float, float] = (-89.0, 0.0)
    rx_gain_range_db: tuple[float, float] = (0.0, 71.0)
    rf_bw_range_hz: tuple[float, float] = (200_000.0, 56_000_000.0)
    temperature_c: Optional[float] = None
    extra: dict[str, str] = field(default_factory=dict)

    def clamp_freq(self, freq_hz: float) -> float:
        lo, hi = self.freq_range_hz
        return float(np.clip(freq_hz, lo, hi))

    def clamp_fs(self, fs_hz: float) -> float:
        lo, hi = self.fs_range_hz
        return float(np.clip(fs_hz, lo, hi))

    def clamp_tx_gain(self, gain_db: float) -> float:
        lo, hi = self.tx_gain_range_db
        return float(np.clip(gain_db, lo, hi))

    def clamp_rx_gain(self, gain_db: float) -> float:
        lo, hi = self.rx_gain_range_db
        return float(np.clip(gain_db, lo, hi))

    def clamp_rf_bw(self, bw_hz: float) -> float:
        lo, hi = self.rf_bw_range_hz
        return float(np.clip(bw_hz, lo, hi))

    def summary_lines(self) -> list[str]:
        f_lo, f_hi = self.freq_range_hz
        fs_lo, fs_hi = self.fs_range_hz
        tx_lo, tx_hi = self.tx_gain_range_db
        rx_lo, rx_hi = self.rx_gain_range_db
        lines = [
            f"Device: {self.name}",
            f"URI: {self.uri}  ({self.backend})",
            f"Channels: {self.tx_channels}TX / {self.rx_channels}RX"
            + (" (Full-Duplex)" if self.full_duplex else " (Half-Duplex)"),
            f"LO Range: {f_lo / 1e6:.1f} – {f_hi / 1e6:.1f} MHz",
            f"Sample Rate: {fs_lo / 1e3:.0f} kSPS – {fs_hi / 1e6:.2f} MSPS",
            f"TX Gain: {tx_lo:.1f} .. {tx_hi:.1f} dB  |  RX Gain: {rx_lo:.1f} .. {rx_hi:.1f} dB",
        ]
        if self.firmware:
            lines.append(f"Firmware: {self.firmware}")
        if self.serial:
            lines.append(f"Serial: {self.serial}")
        if self.temperature_c is not None:
            lines.append(f"Temp: {self.temperature_c:.1f} °C")
        return lines


@dataclass
class CalibrationResult:
    """Results from automatic single-pass loopback & cyclic-buffer calibration."""

    loopback_detected: bool = False
    snr_db: float = 0.0
    rx_peak_fs: float = 0.0
    clipping: bool = False
    tx_gain_db: float = -20.0
    rx_gain_db: float = 20.0
    buf_fix: int = 1
    played_fraction: float = 1.0
    summary: str = "Not calibrated"


def sim_sdr_info() -> SDRInfo:
    return SDRInfo(
        backend="sim",
        uri="sim://local",
        name="Simulation (No Hardware)",
        model="Virtual Loopback SDR",
        firmware="Built-in",
        tx_channels=1,
        rx_channels=1,
        full_duplex=True,
        freq_range_hz=(1e6, 6.0e9),
        fs_range_hz=(100e3, 20.0e6),
        tx_gain_range_db=(-89.0, 0.0),
        rx_gain_range_db=(0.0, 71.0),
        rf_bw_range_hz=(100e3, 20.0e6),
    )


# ---------------------------------------------------------------- Parsing helpers
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _parse_iio_range(raw: str | None, default: tuple[float, float]) -> tuple[float, float]:
    """Parse libiio `*_available` string like '[70000000 1 6000000000]' or discrete values."""
    if not raw:
        return default
    nums = [float(x) for x in _NUM_RE.findall(raw)]
    if len(nums) >= 3 and "[" in raw:
        return (min(nums[0], nums[2]), max(nums[0], nums[2]))
    if len(nums) >= 2:
        return (min(nums), max(nums))
    if len(nums) == 1:
        return (nums[0], nums[0])
    return default


def _read_attr(obj, attr_name: str) -> Optional[str]:
    try:
        attrs = getattr(obj, "attrs", None)
        if attrs and attr_name in attrs:
            val = attrs[attr_name].value
            return str(val).strip()
    except Exception:
        pass
    return None


def _tcp_port_open(host: str, port: int = 30431, timeout: float = 0.35) -> bool:
    """Quick TCP probe for iiod (port 30431) so unreachable IPs don't stall discovery."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------- Discovery
def inspect_iio_uri(uri: str) -> Optional[SDRInfo]:
    """Open an IIO URI and extract all real hardware attributes."""
    patch_windows_libiio()
    try:
        import iio
    except Exception:
        return None

    ctx = None
    try:
        ctx = iio.Context(uri)
    except Exception:
        return None

    try:
        ctx_attrs = {}
        try:
            for k, v in ctx.attrs.items():
                ctx_attrs[str(k)] = str(v)
        except Exception:
            pass

        phy = ctx.find_device("ad9361-phy")
        if phy is None:
            # Look for any compatible RF transceiver device
            for dev in ctx.devices:
                if dev.name and ("ad936" in dev.name.lower() or "adrv" in dev.name.lower()):
                    phy = dev
                    break

        if phy is None:
            return None

        hw_model = ctx_attrs.get("hw_model", "") or ctx.description or "IIO SDR"
        fw_ver = (
            ctx_attrs.get("fw_version", "")
            or ctx_attrs.get("ad9361-phy,xo_correction", "")
            or ctx_attrs.get("uri", "")
        )
        serial = ctx_attrs.get("hw_serial", "")

        # Detect channels (1T1R ADALM-Pluto vs 2T2R Pluto+ / AD9361)
        tx_chs = [
            ch
            for ch in phy.channels
            if ch.output and ch.id.startswith("voltage") and ch.id[7:].isdigit()
        ]
        rx_chs = [
            ch
            for ch in phy.channels
            if (not ch.output) and ch.id.startswith("voltage") and ch.id[7:].isdigit()
        ]
        n_tx = max(1, len(tx_chs))
        n_rx = max(1, len(rx_chs))

        # Check actual frequency, sample rate, gain, and RF bandwidth attributes
        rx_lo_ch = phy.find_channel("altvoltage0", True)
        tx_lo_ch = phy.find_channel("altvoltage1", True)
        rx_v0 = phy.find_channel("voltage0", False)
        tx_v0 = phy.find_channel("voltage0", True)

        rx_lo_range = _parse_iio_range(
            _read_attr(rx_lo_ch, "frequency_available"), (325e6, 3.8e9)
        )
        tx_lo_range = _parse_iio_range(
            _read_attr(tx_lo_ch, "frequency_available"), rx_lo_range
        )
        freq_range = (
            max(rx_lo_range[0], tx_lo_range[0]),
            min(rx_lo_range[1], tx_lo_range[1]),
        )
        if freq_range[0] > freq_range[1]:
            freq_range = rx_lo_range

        fs_raw = _read_attr(rx_v0, "sampling_frequency_available") or _read_attr(
            tx_v0, "sampling_frequency_available"
        )
        fs_range = _parse_iio_range(fs_raw, (520_834.0, 61_440_000.0))
        # adi.Pluto automatically loads the 4x FIR filter below 2.084 MSPS down to 521 kSPS
        if fs_range[0] > 521_000.0 and "ad9361" in (phy.name or "").lower():
            fs_range = (520_834.0, fs_range[1])

        tx_gain_range = _parse_iio_range(
            _read_attr(tx_v0, "hardwaregain_available"), (-89.75, 0.0)
        )
        rx_gain_range = _parse_iio_range(
            _read_attr(rx_v0, "hardwaregain_available"), (-1.0, 73.0)
        )
        rf_bw_range = _parse_iio_range(
            _read_attr(rx_v0, "rf_bandwidth_available"), (200_000.0, 56_000_000.0)
        )

        # Read chip temperature if exposed
        temp_c = None
        temp_ch = phy.find_channel("temp0", False)
        if temp_ch is not None:
            raw_t = _read_attr(temp_ch, "input")
            if raw_t:
                try:
                    t_val = float(raw_t)
                    temp_c = t_val / 1000.0 if t_val > 200 else t_val
                except ValueError:
                    pass

        # Identify chip variant from LO range / channels
        chip = "AD9361" if freq_range[1] >= 5.5e9 else "AD9363"
        if n_tx >= 2 or n_rx >= 2:
            pretty_model = f"Pluto+ / {chip} ({n_tx}T{n_rx}R)"
        elif "pluto" in hw_model.lower():
            pretty_model = f"ADALM-Pluto ({chip})"
        else:
            pretty_model = f"{hw_model} ({chip})"

        transport = "IP" if uri.startswith("ip:") else ("USB" if uri.startswith("usb:") else "IIO")
        extra = {
            "phy": phy.name or "ad9361-phy",
            "hw_model": hw_model,
            "gain_modes": _read_attr(rx_v0, "gain_control_mode_available") or "manual",
            "rx_lo_range": f"{rx_lo_range[0]/1e6:.1f}-{rx_lo_range[1]/1e6:.1f} MHz",
            "tx_lo_range": f"{tx_lo_range[0]/1e6:.1f}-{tx_lo_range[1]/1e6:.1f} MHz",
        }
        return SDRInfo(
            backend="pluto",
            uri=uri,
            name=f"{pretty_model} [{transport}]",
            model=hw_model,
            serial=serial,
            firmware=fw_ver,
            tx_channels=n_tx,
            rx_channels=n_rx,
            full_duplex=True,
            freq_range_hz=freq_range,
            fs_range_hz=fs_range,
            tx_gain_range_db=tx_gain_range,
            rx_gain_range_db=rx_gain_range,
            rf_bw_range_hz=rf_bw_range,
            temperature_c=temp_c,
            extra=extra,
        )
    finally:
        del ctx
        gc.collect()


def _discover_iio(preferred_uri: Optional[str] = None) -> list[SDRInfo]:
    """Auto-discover ADALM-Pluto / Pluto+ / AD936x devices via libiio."""
    patch_windows_libiio()
    try:
        import iio
    except Exception:
        return []

    candidate_uris: list[str] = []
    if preferred_uri:
        candidate_uris.append(preferred_uri)

    # 1. Native libiio scan (USB, Zeroconf/mDNS, local)
    try:
        scanned = iio.scan_contexts()
        if isinstance(scanned, dict):
            # Prefer IP URIs first if present, then USB
            ip_uris = [u for u in scanned if u.startswith("ip:")]
            other_uris = [u for u in scanned if not u.startswith("ip:")]
            for u in ip_uris + other_uris:
                if u not in candidate_uris:
                    candidate_uris.append(u)
    except Exception:
        pass

    # 2. Fast parallel TCP probe of standard Pluto RNDIS/Ethernet hosts
    fallback_hosts = ["192.168.2.1", "pluto.local", "192.168.3.1"]
    hosts_to_probe = [
        h for h in fallback_hosts if f"ip:{h}" not in candidate_uris
    ]
    if hosts_to_probe:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts_to_probe)) as ex:
            futs = {ex.submit(_tcp_port_open, h, 30431, 0.35): h for h in hosts_to_probe}
            for fut, h in futs.items():
                try:
                    if fut.result():
                        candidate_uris.append(f"ip:{h}")
                except Exception:
                    pass

    found: list[SDRInfo] = []
    seen_uris: set[str] = set()
    for uri in candidate_uris:
        if uri in seen_uris:
            continue
        seen_uris.add(uri)
        info = inspect_iio_uri(uri)
        if info is not None:
            found.append(info)
    return found


def _discover_soapy() -> list[SDRInfo]:
    """Optional auto-discovery via SoapySDR (LimeSDR, USRP, BladeRF, HackRF, etc.)."""
    try:
        import SoapySDR
    except Exception:
        return []

    found: list[SDRInfo] = []
    try:
        results = SoapySDR.Device.enumerate()
    except Exception:
        return []

    for r in results:
        args = dict(r)
        driver = str(args.get("driver", "soapy"))
        if driver.lower() in ("audio", "null", "remote"):
            continue
        uri = ",".join(f"{k}={v}" for k, v in args.items())
        dev = None
        try:
            dev = SoapySDR.Device(args)
            n_tx = int(dev.getNumChannels(SoapySDR.SOAPY_SDR_TX))
            n_rx = int(dev.getNumChannels(SoapySDR.SOAPY_SDR_RX))
            if n_tx <= 0:
                continue  # RF Graffiti requires TX capability
            label = str(args.get("label") or dev.getHardwareKey() or driver)
            serial = str(args.get("serial", ""))

            f_ranges = dev.getFrequencyRange(SoapySDR.SOAPY_SDR_TX, 0)
            freq_range = (
                (float(f_ranges[0].minimum()), float(f_ranges[-1].maximum()))
                if f_ranges
                else (70e6, 6e9)
            )
            fs_ranges = dev.getSampleRateRange(SoapySDR.SOAPY_SDR_TX, 0)
            fs_range = (
                (float(fs_ranges[0].minimum()), float(fs_ranges[-1].maximum()))
                if fs_ranges
                else (250e3, 20e6)
            )
            tx_g = dev.getGainRange(SoapySDR.SOAPY_SDR_TX, 0)
            tx_gain_range = (float(tx_g.minimum()), float(tx_g.maximum()))
            if n_rx > 0:
                rx_g = dev.getGainRange(SoapySDR.SOAPY_SDR_RX, 0)
                rx_gain_range = (float(rx_g.minimum()), float(rx_g.maximum()))
                full_duplex = bool(dev.getFullDuplex(SoapySDR.SOAPY_SDR_TX, 0))
            else:
                rx_gain_range = (0.0, 0.0)
                full_duplex = False

            found.append(
                SDRInfo(
                    backend="soapy",
                    uri=uri,
                    name=f"{label} [SoapySDR]",
                    model=str(dev.getHardwareKey()),
                    serial=serial,
                    tx_channels=n_tx,
                    rx_channels=n_rx,
                    full_duplex=full_duplex,
                    freq_range_hz=freq_range,
                    fs_range_hz=fs_range,
                    tx_gain_range_db=tx_gain_range,
                    rx_gain_range_db=rx_gain_range,
                )
            )
        except Exception:
            continue
        finally:
            del dev
    return found


def discover_sdrs(preferred_uri: Optional[str] = None) -> list[SDRInfo]:
    """Scan for all connected TX-capable SDRs and inspect their hardware attributes."""
    devices: list[SDRInfo] = []
    devices.extend(_discover_iio(preferred_uri=preferred_uri))
    devices.extend(_discover_soapy())
    return devices


# ---------------------------------------------------------------- SDR Sources
class BaseSource:
    """Common interface for real and simulated SDR backends."""

    info: SDRInfo
    calibration: CalibrationResult
    max_iq_samples: int = 4_000_000

    def set_iq(self, iq: np.ndarray) -> None:
        raise NotImplementedError

    def stop_tx(self) -> None:
        pass

    def rx(self) -> tuple[np.ndarray, float]:
        """Return (complex64 samples normalized to ~[-1, 1], peak_fs in [0, 1])."""
        raise NotImplementedError

    def set_freq(self, freq_hz: float) -> None:
        pass

    def set_fs(self, fs_hz: float) -> None:
        pass

    def set_tx_gain(self, gain_db: float) -> None:
        pass

    def set_rx_gain(self, gain_db: float) -> None:
        pass

    def close(self) -> None:
        pass


class SimSource(BaseSource):
    """Virtual loopback SDR for testing/previewing without hardware."""

    def __init__(self, fs: float = 1e6, freq: float = 1e9, rx_buf: int = 8192,
                 tx_gain: float = -20.0, rx_gain: float = 20.0):
        self.info = sim_sdr_info()
        self.fs = float(fs)
        self.freq = float(freq)
        self.rx_buf = int(rx_buf)
        self.tx_gain = float(tx_gain)
        self.rx_gain = float(rx_gain)
        self.iq: Optional[np.ndarray] = None
        self.tx_muted = False
        self.t0 = time.perf_counter()
        self.calibration = CalibrationResult(
            loopback_detected=True,
            snr_db=42.0,
            rx_peak_fs=0.35,
            clipping=False,
            tx_gain_db=self.tx_gain,
            rx_gain_db=self.rx_gain,
            buf_fix=1,
            played_fraction=1.0,
            summary="Simulation loopback (virtual)",
        )

    def set_iq(self, iq: np.ndarray) -> None:
        self.iq = np.asarray(iq, dtype=np.complex64)
        self.tx_muted = False
        self.t0 = time.perf_counter()

    def stop_tx(self) -> None:
        self.tx_muted = True

    def set_freq(self, freq_hz: float) -> None:
        self.freq = self.info.clamp_freq(freq_hz)

    def set_fs(self, fs_hz: float) -> None:
        self.fs = self.info.clamp_fs(fs_hz)

    def set_tx_gain(self, gain_db: float) -> None:
        self.tx_gain = self.info.clamp_tx_gain(gain_db)

    def set_rx_gain(self, gain_db: float) -> None:
        self.rx_gain = self.info.clamp_rx_gain(gain_db)

    def rx(self) -> tuple[np.ndarray, float]:
        n = self.rx_buf
        noise = (
            (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64)
            * np.float32(0.0025)
        )
        if self.iq is None or len(self.iq) == 0 or self.tx_muted:
            return noise, float(np.max(np.abs(noise)))

        # Scale amplitude subtly with (tx_gain + rx_gain) so live gain sliders feel real
        gain_scale = float(np.clip(10.0 ** ((self.tx_gain + self.rx_gain) / 40.0), 0.05, 2.5))
        pos = int((time.perf_counter() - self.t0) * self.fs) % len(self.iq)
        x = np.take(self.iq, np.arange(pos, pos + n), mode="wrap") * np.float32(gain_scale)
        y = x + noise
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            y = np.clip(y.real, -1.0, 1.0) + 1j * np.clip(y.imag, -1.0, 1.0)
            y = y.astype(np.complex64)
        return y, min(1.0, peak)

    def close(self) -> None:
        pass


class PlutoSource(BaseSource):
    """ADALM-Pluto / Pluto+ / AD936x source with automatic hardware attribute
    clamping and single-pass loopback + gain + cyclic-buffer auto-calibration.
    """

    MAX_DMA_SAMPLES = 8_000_000

    def __init__(
        self,
        info: SDRInfo,
        fs: float = 1e6,
        freq: float = 1e9,
        rx_buf: int = 8192,
        tx_gain: float = -20.0,
        rx_gain: float = 20.0,
        buf_fix: Optional[int] = None,
        auto_calibrate: bool = True,
        status_cb: Optional[Callable[[str], None]] = None,
    ):
        patch_windows_libiio()
        self.info = info
        self.fs = info.clamp_fs(fs)
        self.freq = info.clamp_freq(freq)
        self.rx_buf = int(rx_buf)
        self.tx_gain = info.clamp_tx_gain(tx_gain)
        self.rx_gain = info.clamp_rx_gain(rx_gain)
        self._forced_buf_fix = buf_fix
        self.buf_fix = int(buf_fix) if buf_fix is not None else 4
        self.sdr = None
        self.tx_on = False
        self.calibration = CalibrationResult(
            tx_gain_db=self.tx_gain,
            rx_gain_db=self.rx_gain,
            buf_fix=self.buf_fix,
            summary="Skipped auto-calibration",
        )

        if auto_calibrate:
            self.run_auto_calibration(status_cb=status_cb)

        self._open()
        self._update_max_samples()

    def _update_max_samples(self) -> None:
        self.max_iq_samples = max(65536, self.MAX_DMA_SAMPLES // max(1, self.buf_fix))

    def _open(self) -> None:
        import adi

        s = adi.Pluto(self.info.uri)
        s.sample_rate = int(round(self.fs))
        bw = int(round(self.info.clamp_rf_bw(self.fs)))
        try:
            s.tx_rf_bandwidth = bw
            s.rx_rf_bandwidth = bw
        except Exception:
            pass
        s.tx_lo = int(round(self.freq))
        s.rx_lo = int(round(self.freq))
        s.tx_hardwaregain_chan0 = float(self.tx_gain)
        s.gain_control_mode_chan0 = "manual"
        s.rx_hardwaregain_chan0 = float(self.rx_gain)
        s.rx_buffer_size = int(self.rx_buf)
        s.tx_cyclic_buffer = True
        self.sdr = s
        self.tx_on = False

    def run_auto_calibration(
        self, status_cb: Optional[Callable[[str], None]] = None
    ) -> CalibrationResult:
        """Single-pass probe that replaces BOTH tools/tone_test.py and tools/loop_test.py.

        Transmits a stepped-frequency ramp from -0.40*fs to +0.40*fs across ~1.0 s:
          1) Detects whether TX->RX loopback is connected & measures SNR.
          2) Auto-tunes RX gain (and TX gain if clipping) into the optimal non-clipping window.
          3) Measures what fraction of the cyclic TX buffer actually plays -> sets buf_fix.
        """
        if status_cb:
            status_cb("Auto-calibrating SDR loopback, gain & buffer ratio...")

        self.close()
        self._open()

        fs = self.fs
        n_probe = int(np.clip(round(fs * 1.0), 400_000, 1_200_000))
        span = 0.40 * fs
        step = max(512, n_probe // 1000)
        k = np.arange(n_probe, dtype=np.float64)
        f_inst = -span + 2.0 * span * ((k // step) * step) / float(n_probe)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / fs
        probe = (0.45 * (2**14) * np.exp(1j * phase)).astype(np.complex64)

        def measure_rx_frame():
            x = self.sdr.rx()
            peak_fs = float(np.max(np.abs(x))) / 2048.0
            n = len(x)
            win = np.hanning(n).astype(np.float32)
            spec = np.abs(np.fft.fftshift(np.fft.fft(x * win)))
            c = n // 2
            spec[max(0, c - 4) : min(n, c + 5)] = 0.0  # mask DC / LO leakage
            pk_idx = int(np.argmax(spec))
            pk_val = float(spec[pk_idx]) + 1e-12
            med_val = float(np.median(spec)) + 1e-12
            snr = float(20.0 * np.log10(pk_val / med_val))
            f_det = (pk_idx - c) * fs / n
            return peak_fs, snr, f_det

        try:
            self.sdr.tx(probe)
            self.tx_on = True
            for _ in range(4):
                self.sdr.rx()

            # Phase 1: Auto-tune gain (up to 4 iterations, ~100 ms total)
            peak_fs, snr_db = 0.0, 0.0
            for _ in range(4):
                peak_fs, snr_db, _ = measure_rx_frame()
                changed = False
                if peak_fs > 0.72:
                    new_rx = self.info.clamp_rx_gain(self.rx_gain - 12.0)
                    if new_rx < self.rx_gain - 0.5:
                        self.rx_gain = new_rx
                        self.sdr.rx_hardwaregain_chan0 = self.rx_gain
                        changed = True
                    else:
                        new_tx = self.info.clamp_tx_gain(self.tx_gain - 10.0)
                        if new_tx < self.tx_gain - 0.5:
                            self.tx_gain = new_tx
                            self.sdr.tx_hardwaregain_chan0 = self.tx_gain
                            changed = True
                elif snr_db >= 10.0 and peak_fs < 0.08:
                    cap_rx = min(60.0, self.info.rx_gain_range_db[1])
                    new_rx = self.info.clamp_rx_gain(min(cap_rx, self.rx_gain + 12.0))
                    if new_rx > self.rx_gain + 0.5:
                        self.rx_gain = new_rx
                        self.sdr.rx_hardwaregain_chan0 = self.rx_gain
                        changed = True
                if not changed:
                    break
                for _ in range(2):
                    self.sdr.rx()

            # Final gain / loopback check
            peaks, snrs, freqs = [], [], []
            for _ in range(4):
                p, s, fd = measure_rx_frame()
                peaks.append(p)
                snrs.append(s)
                if s >= 12.0:
                    freqs.append(fd)
            peak_fs = float(np.median(peaks))
            snr_db = float(np.median(snrs))
            loopback_ok = snr_db >= 12.0

            # Phase 2: Measure cyclic buffer played fraction (~1.1 s)
            played_frac = 1.0
            detected_buf_fix = self._forced_buf_fix if self._forced_buf_fix is not None else 4
            if loopback_ok:
                t_start = time.perf_counter()
                obs_time = min(1.5, max(0.8, 1.25 * n_probe / fs))
                while time.perf_counter() - t_start < obs_time:
                    p, s, fd = measure_rx_frame()
                    if s >= 12.0:
                        freqs.append(fd)
                        snrs.append(s)
                        peaks.append(p)
                if freqs:
                    f_arr = np.array(freqs, dtype=np.float64)
                    # 98th percentile resists occasional noise spikes
                    f_hi = float(np.percentile(f_arr, 98))
                    played_frac = float(np.clip((f_hi + span) / (2.0 * span), 0.05, 1.0))
                    if self._forced_buf_fix is None:
                        if played_frac >= 0.78:
                            detected_buf_fix = 1
                        elif played_frac >= 0.40:
                            detected_buf_fix = 2
                        elif played_frac >= 0.18:
                            detected_buf_fix = 4
                        else:
                            detected_buf_fix = int(np.clip(round(1.0 / played_frac), 1, 8))
                    snr_db = float(np.median(snrs))
                    peak_fs = float(np.median(peaks))

            self.buf_fix = int(detected_buf_fix)
            self._update_max_samples()

            if loopback_ok:
                summary = (
                    f"Loopback OK | SNR {snr_db:.1f} dB | RX {peak_fs*100:.0f}% FS | "
                    f"Gain TX {self.tx_gain:.0f} / RX {self.rx_gain:.0f} dB | "
                    f"Buffer {played_frac*100:.0f}% -> {self.buf_fix}x"
                )
            else:
                summary = (
                    f"No loopback detected (SNR {snr_db:.1f} dB) — external SA mode | "
                    f"Gain TX {self.tx_gain:.0f} / RX {self.rx_gain:.0f} dB | buf_fix={self.buf_fix}x"
                )

            self.calibration = CalibrationResult(
                loopback_detected=loopback_ok,
                snr_db=snr_db,
                rx_peak_fs=peak_fs,
                clipping=peak_fs > 0.85,
                tx_gain_db=self.tx_gain,
                rx_gain_db=self.rx_gain,
                buf_fix=self.buf_fix,
                played_fraction=played_frac,
                summary=summary,
            )
            if status_cb:
                status_cb(summary)
        except Exception as exc:
            self.calibration = CalibrationResult(
                loopback_detected=False,
                tx_gain_db=self.tx_gain,
                rx_gain_db=self.rx_gain,
                buf_fix=self.buf_fix,
                summary=f"Auto-cal fallback ({exc})",
            )
        finally:
            # Tear down probe context cleanly so real TX starts fresh
            self.close()

        return self.calibration

    def set_iq(self, iq: np.ndarray) -> None:
        if self.tx_on:
            # Re-TX in the same libiio context often stalls on Pluto/libiio 0.25 -> clean reconnect
            self.close()
            self._open()
        elif self.sdr is None:
            self._open()

        iq_arr = np.asarray(iq, dtype=np.complex64)
        if len(iq_arr) > self.max_iq_samples:
            iq_arr = iq_arr[: self.max_iq_samples]

        tx_buf = np.tile(iq_arr, self.buf_fix) * np.float32(2**14)
        self.sdr.tx(tx_buf)
        self.tx_on = True
        for _ in range(3):
            self.sdr.rx()

    def stop_tx(self) -> None:
        if self.sdr is not None and self.tx_on:
            try:
                self.sdr.tx_destroy_buffer()
            except Exception:
                pass
            self.tx_on = False

    def set_freq(self, freq_hz: float) -> None:
        self.freq = self.info.clamp_freq(freq_hz)
        if self.sdr is not None:
            self.sdr.tx_lo = int(round(self.freq))
            self.sdr.rx_lo = int(round(self.freq))

    def set_fs(self, fs_hz: float) -> None:
        self.fs = self.info.clamp_fs(fs_hz)
        if self.sdr is not None:
            self.sdr.sample_rate = int(round(self.fs))
            bw = int(round(self.info.clamp_rf_bw(self.fs)))
            try:
                self.sdr.tx_rf_bandwidth = bw
                self.sdr.rx_rf_bandwidth = bw
            except Exception:
                pass

    def set_tx_gain(self, gain_db: float) -> None:
        self.tx_gain = self.info.clamp_tx_gain(gain_db)
        if self.sdr is not None:
            self.sdr.tx_hardwaregain_chan0 = float(self.tx_gain)

    def set_rx_gain(self, gain_db: float) -> None:
        self.rx_gain = self.info.clamp_rx_gain(gain_db)
        if self.sdr is not None:
            self.sdr.rx_hardwaregain_chan0 = float(self.rx_gain)

    def rx(self) -> tuple[np.ndarray, float]:
        if self.sdr is None:
            self._open()
        x = self.sdr.rx()
        norm = (x / np.float32(2048.0)).astype(np.complex64, copy=False)
        peak_fs = float(np.max(np.abs(norm))) if norm.size else 0.0
        return norm, peak_fs

    def close(self) -> None:
        if self.sdr is not None:
            for fn in ("tx_destroy_buffer", "rx_destroy_buffer"):
                try:
                    getattr(self.sdr, fn)()
                except Exception:
                    pass
            self.sdr = None
            self.tx_on = False
            gc.collect()


class SoapySource(BaseSource):
    """Optional SoapySDR backend (LimeSDR, USRP, BladeRF, HackRF TX-only)."""

    def __init__(
        self,
        info: SDRInfo,
        fs: float = 1e6,
        freq: float = 1e9,
        rx_buf: int = 8192,
        tx_gain: float = 20.0,
        rx_gain: float = 20.0,
    ):
        import SoapySDR

        self._soapy = SoapySDR
        self.info = info
        self.fs = info.clamp_fs(fs)
        self.freq = info.clamp_freq(freq)
        self.rx_buf = int(rx_buf)
        self.tx_gain = info.clamp_tx_gain(tx_gain)
        self.rx_gain = info.clamp_rx_gain(rx_gain)
        self._iq: Optional[np.ndarray] = None
        self._iq_lock = threading.Lock()
        self._tx_stop = threading.Event()
        self._tx_thread: Optional[threading.Thread] = None

        args = dict(kv.split("=", 1) for kv in info.uri.split(",") if "=" in kv)
        self.dev = SoapySDR.Device(args)
        self.dev.setSampleRate(SoapySDR.SOAPY_SDR_TX, 0, self.fs)
        self.dev.setFrequency(SoapySDR.SOAPY_SDR_TX, 0, self.freq)
        self.dev.setGain(SoapySDR.SOAPY_SDR_TX, 0, self.tx_gain)
        self._tx_stream = self.dev.setupStream(SoapySDR.SOAPY_SDR_TX, SoapySDR.SOAPY_SDR_CF32, [0])

        self._rx_stream = None
        if info.full_duplex and info.rx_channels > 0:
            self.dev.setSampleRate(SoapySDR.SOAPY_SDR_RX, 0, self.fs)
            self.dev.setFrequency(SoapySDR.SOAPY_SDR_RX, 0, self.freq)
            self.dev.setGain(SoapySDR.SOAPY_SDR_RX, 0, self.rx_gain)
            self._rx_stream = self.dev.setupStream(
                SoapySDR.SOAPY_SDR_RX, SoapySDR.SOAPY_SDR_CF32, [0]
            )
            self.dev.activateStream(self._rx_stream)

        self.calibration = CalibrationResult(
            loopback_detected=info.full_duplex,
            tx_gain_db=self.tx_gain,
            rx_gain_db=self.rx_gain,
            buf_fix=1,
            played_fraction=1.0,
            summary="SoapySDR streaming"
            + (" (full-duplex)" if info.full_duplex else " (TX-only, local monitor)"),
        )

    def _tx_loop(self) -> None:
        self.dev.activateStream(self._tx_stream)
        chunk = 16384
        pos = 0
        try:
            while not self._tx_stop.is_set():
                with self._iq_lock:
                    buf = self._iq
                if buf is None or len(buf) == 0:
                    time.sleep(0.01)
                    continue
                n = len(buf)
                idx = np.arange(pos, pos + chunk) % n
                pos = (pos + chunk) % n
                block = np.ascontiguousarray(buf[idx], dtype=np.complex64)
                self.dev.writeStream(self._tx_stream, [block], len(block), timeoutUs=200_000)
        finally:
            try:
                self.dev.deactivateStream(self._tx_stream)
            except Exception:
                pass

    def set_iq(self, iq: np.ndarray) -> None:
        with self._iq_lock:
            self._iq = np.asarray(iq, dtype=np.complex64)
        if self._tx_thread is None or not self._tx_thread.is_alive():
            self._tx_stop.clear()
            self._tx_thread = threading.Thread(target=self._tx_loop, daemon=True)
            self._tx_thread.start()

    def stop_tx(self) -> None:
        self._tx_stop.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=1.0)
            self._tx_thread = None

    def set_freq(self, freq_hz: float) -> None:
        self.freq = self.info.clamp_freq(freq_hz)
        self.dev.setFrequency(self._soapy.SOAPY_SDR_TX, 0, self.freq)
        if self._rx_stream is not None:
            self.dev.setFrequency(self._soapy.SOAPY_SDR_RX, 0, self.freq)

    def set_tx_gain(self, gain_db: float) -> None:
        self.tx_gain = self.info.clamp_tx_gain(gain_db)
        self.dev.setGain(self._soapy.SOAPY_SDR_TX, 0, self.tx_gain)

    def set_rx_gain(self, gain_db: float) -> None:
        self.rx_gain = self.info.clamp_rx_gain(gain_db)
        if self._rx_stream is not None:
            self.dev.setGain(self._soapy.SOAPY_SDR_RX, 0, self.rx_gain)

    def rx(self) -> tuple[np.ndarray, float]:
        if self._rx_stream is not None:
            buf = np.zeros(self.rx_buf, dtype=np.complex64)
            sr = self.dev.readStream(self._rx_stream, [buf], self.rx_buf, timeoutUs=500_000)
            if sr.ret > 0:
                out = buf[: sr.ret]
                return out, float(np.max(np.abs(out)))
        # Half-duplex TX-only fallback: show local TX preview monitor
        with self._iq_lock:
            iq = self._iq
        n = self.rx_buf
        noise = (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64) * np.float32(0.002)
        if iq is None or len(iq) == 0:
            return noise, 0.005
        pos = int(time.perf_counter() * self.fs) % len(iq)
        x = np.take(iq, np.arange(pos, pos + n), mode="wrap") + noise
        return x, float(np.max(np.abs(x)))

    def close(self) -> None:
        self.stop_tx()
        if self._rx_stream is not None:
            try:
                self.dev.deactivateStream(self._rx_stream)
                self.dev.closeStream(self._rx_stream)
            except Exception:
                pass
        try:
            self.dev.closeStream(self._tx_stream)
        except Exception:
            pass
        self.dev = None


def open_source(
    info: SDRInfo,
    fs: float = 1e6,
    freq: float = 1e9,
    rx_buf: int = 8192,
    tx_gain: float = -20.0,
    rx_gain: float = 20.0,
    buf_fix: Optional[int] = None,
    auto_calibrate: bool = True,
    status_cb: Optional[Callable[[str], None]] = None,
) -> BaseSource:
    """Instantiate the appropriate SDR source from an SDRInfo descriptor."""
    if info.backend == "pluto":
        return PlutoSource(
            info=info,
            fs=fs,
            freq=freq,
            rx_buf=rx_buf,
            tx_gain=tx_gain,
            rx_gain=rx_gain,
            buf_fix=buf_fix,
            auto_calibrate=auto_calibrate,
            status_cb=status_cb,
        )
    if info.backend == "soapy":
        return SoapySource(
            info=info,
            fs=fs,
            freq=freq,
            rx_buf=rx_buf,
            tx_gain=tx_gain,
            rx_gain=rx_gain,
        )
    return SimSource(fs=fs, freq=freq, rx_buf=rx_buf, tx_gain=tx_gain, rx_gain=rx_gain)
