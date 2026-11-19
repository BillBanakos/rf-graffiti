#!/usr/bin/env python3
"""
Loopback sanity check: transmit one tone, measure it on RX.

Setup: Pluto TX1 --[30 dB attenuator]--> Pluto RX1

    python tools/tone_test.py                    # 200 kHz tone, 500k-sample buffer
    python tools/tone_test.py --freq 400e3 --n 2000000

Expected: peak at the tone frequency, ~50-60 dB above the noise floor -> "OK".
Run each test in a fresh process (a second tx() in the same context may not update).
"""
import argparse
import numpy as np
import adi

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--uri", default="ip:192.168.2.1")
p.add_argument("--lo", type=float, default=1e9, help="LO frequency [Hz]")
p.add_argument("--fs", type=float, default=1e6, help="sample rate [Hz]")
p.add_argument("--freq", type=float, default=200e3, help="tone offset [Hz]")
p.add_argument("--n", type=int, default=500000, help="TX buffer length [samples]")
p.add_argument("--tx-gain", type=float, default=-20)
p.add_argument("--rx-gain", type=float, default=20)
a = p.parse_args()

s = adi.Pluto(a.uri)
s.sample_rate = int(a.fs)
s.tx_lo = s.rx_lo = int(a.lo)
s.tx_hardwaregain_chan0 = a.tx_gain
s.gain_control_mode_chan0 = "manual"
s.rx_hardwaregain_chan0 = a.rx_gain
s.rx_buffer_size = 4096
s.tx_cyclic_buffer = True

n = np.arange(a.n)
s.tx((0.5 * 2**14 * np.exp(2j * np.pi * a.freq * n / a.fs)).astype(np.complex64))
for _ in range(5):
    s.rx()
x = s.rx()
s.tx_destroy_buffer()

f = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(x))) + 1)
c = len(x) // 2
f[c - 3:c + 4] = 0  # ignore DC / LO leakage
k = int(np.argmax(f))
peak = (k - c) * a.fs / len(x)
ok = abs(peak - a.freq) < 2 * a.fs / len(x) + 1e3
print(f"N={a.n:>8}  tone {a.freq/1e3:7.1f} kHz -> peak {peak/1e3:7.1f} kHz, "
      f"{f[k] - np.median(f):5.1f} dB above floor  ->  {'OK' if ok else 'FAIL'}")
