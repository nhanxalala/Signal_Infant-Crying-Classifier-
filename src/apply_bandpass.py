"""
apply_bandpass.py — Apply 60 Hz HPF to all training WAV files.

Simulates the INMP441 microphone's built-in analog high-pass filter (~60 Hz).
The mic applies this filter on every real capture, so training data should
match. No on-device firmware filter is needed — the hardware already does it.

Saves filtered files to "<source> Filtered/" preserving label folder structure.

Usage:
  python apply_bandpass.py                    # processes "Training Data/" by default
  python apply_bandpass.py /path/to/dataset   # explicit path
"""

import math
import os
import shutil
import struct
import sys
import wave
from pathlib import Path

# ---- Filter coefficients ----
SAMPLE_RATE = 16000
DT = 1.0 / SAMPLE_RATE

# High-pass 60 Hz (INMP441 built-in analog HPF approximation):
# alpha = RC / (RC + dt)
RC_HP    = 1.0 / (2.0 * math.pi * 60.0)
ALPHA_HP = RC_HP / (RC_HP + DT)   # ≈ 0.9763


def apply_bandpass(samples):
    """Apply 60 Hz HPF. Input/output: list of int."""
    hp_prev_in  = 0.0
    hp_prev_out = 0.0
    out = []
    for s in samples:
        x = float(s)
        # HPF: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
        hp_out      = ALPHA_HP * (hp_prev_out + x - hp_prev_in)
        hp_prev_in  = x
        hp_prev_out = hp_out
        # Clamp to int16 range
        out.append(max(-32768, min(32767, int(hp_out))))
    return out


def process_file(src: Path, dst: Path):
    with wave.open(str(src), 'rb') as wf:
        sr     = wf.getframerate()
        ch     = wf.getnchannels()
        bps    = wf.getsampwidth()
        frames = wf.getnframes()
        raw    = wf.readframes(frames)

    if sr != SAMPLE_RATE:
        print(f"  SKIP (sample rate {sr} Hz != {SAMPLE_RATE} Hz): {src.name}")
        shutil.copy2(src, dst)
        return

    fmt     = f"<{frames * ch}h"
    samples = list(struct.unpack(fmt, raw))

    if ch == 1:
        filtered = apply_bandpass(samples)
    else:
        # Deinterleave → filter each channel → reinterleave
        channels    = [samples[i::ch] for i in range(ch)]
        filtered_ch = [apply_bandpass(c) for c in channels]
        filtered    = [s for frame in zip(*filtered_ch) for s in frame]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), 'wb') as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(bps)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(fmt, *filtered))


def main():
    script_dir = Path(__file__).parent
    src_root   = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir.parent / "Training Data"
    dst_root   = src_root.parent / (src_root.name + " Filtered")

    if not src_root.exists():
        print(f"ERROR: directory not found: {src_root}")
        sys.exit(1)

    wavs = sorted(list(src_root.rglob("*.wav")) + list(src_root.rglob("*.WAV")))
    if not wavs:
        print("No WAV files found.")
        sys.exit(1)

    print(f"Source : {src_root}")
    print(f"Output : {dst_root}")
    print(f"Files  : {len(wavs)}")
    print(f"HPF    : 60 Hz (INMP441 analog approximation, alpha = {ALPHA_HP:.4f})")
    print()

    for i, src in enumerate(wavs, 1):
        dst = dst_root / src.relative_to(src_root)
        process_file(src, dst)
        if i % 200 == 0 or i == len(wavs):
            print(f"  {i}/{len(wavs)} files processed...")

    print(f"\nDone. Filtered dataset at:\n  {dst_root}")
    print("\nNext steps:")
    print("  1. Upload the filtered WAV files to Edge Impulse Studio")
    print("  2. Retrain the model")
    print("  3. Export the new library and replace lib/nhanhihi-project-1_inferencing/")


if __name__ == "__main__":
    main()
