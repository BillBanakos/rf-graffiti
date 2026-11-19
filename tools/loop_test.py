#!/usr/bin/env python3
"""
Measure how much of a cyclic TX buffer the Pluto actually plays.

Transmits a stepped tone whose frequency rises from -0.45*fs to +0.45*fs
across the buffer. The highest frequency seen on RX tells how far into the
buffer the hardware gets before it loops.

Setup: Pluto TX1 --[30 dB attenuator]--> Pluto RX1

    python tools/loop_test.py --n 2000000

If it reports ~25% of the buffer, run rf_graffiti.py with --buf-fix 4 (default).
If it reports ~100%, you can use --buf-fix 1.
"""
import argparse
import numpy as np
import adi

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--uri", default="ip:192.168.2.1")
p.add_argument("--lo", type=float, default=1e9)
p.add_argument("--fs", type=float, default=1e6)
p.add_argument("--n", type=int, default=2000000, help="TX buffer length [samples]")
a = p.parse_args()

span = 0.45 * a.fs
step = 1000
k = np.arange(a.n)
f = -span + 2 * span * (k // step * step) / a.n
data = (0.5 * 2**14 * np.exp(1j * 2 * np.pi * np.cumsum(f) / a.fs)).astype(np.complex64)

s = adi.Pluto(a.uri)
s.sample_rate = int(a.fs)
s.tx_lo = s.rx_lo = int(a.lo)
s.tx_hardwaregain_chan0 = -20
s.gain_control_mode_chan0 = "manual"
s.rx_hardwaregain_chan0 = 20
s.rx_buffer_size = 8192
s.tx_cyclic_buffer = True
s.tx(data)
for _ in range(5):
    s.rx()

seen = []
for _ in range(int(1.5 * a.n / 8192) + 50):
    x = s.rx()
    F = np.abs(np.fft.fftshift(np.fft.fft(x)))
    c = len(x) // 2
    F[c - 3:c + 4] = 0
    seen.append((np.argmax(F) - c) * a.fs / len(x))
s.tx_destroy_buffer()

seen = np.array(seen)
played = (seen.max() + span) / (2 * span) * a.n
print(f"N={a.n:,}: freqs seen {seen.min()/1e3:.0f} .. {seen.max()/1e3:.0f} kHz "
      f"-> ~{played:,.0f} samples ({100 * played / a.n:.0f}%) actually loop")
