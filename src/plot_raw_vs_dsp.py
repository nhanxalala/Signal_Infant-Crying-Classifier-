import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter


# Match current Edge Impulse DSP settings in this project.
SAMPLE_RATE = 16000
FRAME_LENGTH_SEC = 0.025
FRAME_STRIDE_SEC = 0.01
FFT_LENGTH = 512
NUM_FILTERS = 40
LOW_FREQ = 0.0
HIGH_FREQ = 8000.0


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    n_freq_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0, sr / 2, n_freq_bins)

    mel_min = hz_to_mel(np.array([fmin]))[0]
    mel_max = hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freq_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left = hz_points[m - 1]
        f_center = hz_points[m]
        f_right = hz_points[m + 1]

        left = (fft_freqs - f_left) / (f_center - f_left + 1e-12)
        right = (f_right - fft_freqs) / (f_right - f_center + 1e-12)
        fb[m - 1, :] = np.maximum(0.0, np.minimum(left, right))

    return fb


def frame_signal(x: np.ndarray, frame_len: int, frame_step: int) -> np.ndarray:
    if len(x) < frame_len:
        pad = frame_len - len(x)
        x = np.pad(x, (0, pad))

    n_frames = 1 + (len(x) - frame_len) // frame_step
    trimmed = x[: frame_len + (n_frames - 1) * frame_step]

    shape = (n_frames, frame_len)
    strides = (trimmed.strides[0] * frame_step, trimmed.strides[0])
    return np.lib.stride_tricks.as_strided(trimmed, shape=shape, strides=strides)


def dc_block_filter(x: np.ndarray, alpha: float = 0.9921768) -> np.ndarray:
    # Same form as firmware: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    b = np.array([alpha, -alpha], dtype=np.float32)
    a = np.array([1.0, -alpha], dtype=np.float32)
    y = lfilter(b, a, x.astype(np.float32))
    return y.astype(np.float32)


def compute_mfe_like(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    frame_len = int(round(FRAME_LENGTH_SEC * sr))
    frame_step = int(round(FRAME_STRIDE_SEC * sr))

    frames = frame_signal(x, frame_len, frame_step).copy()
    frames *= np.hamming(frame_len).astype(np.float32)

    spec = np.fft.rfft(frames, n=FFT_LENGTH, axis=1)
    power = (np.abs(spec) ** 2) / FFT_LENGTH

    mel_fb = build_mel_filterbank(sr, FFT_LENGTH, NUM_FILTERS, LOW_FREQ, HIGH_FREQ)
    mel_energy = np.dot(power, mel_fb.T)
    log_mel = np.log10(np.maximum(mel_energy, 1e-10))

    times = (np.arange(log_mel.shape[0]) * frame_step + frame_len / 2) / sr
    return log_mel, times


def load_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(path)

    if data.ndim == 2:
        data = data[:, 0]

    if np.issubdtype(data.dtype, np.integer):
        max_abs = np.iinfo(data.dtype).max
        x = data.astype(np.float32) / max_abs
    else:
        x = data.astype(np.float32)

    return sr, x


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot raw audio vs post-DSP (MFE-like) features."
    )
    parser.add_argument("wav", type=Path, help="Path to mono WAV file")
    parser.add_argument(
        "--no-dc-block",
        action="store_true",
        help="Skip DC-block filter before DSP",
    )
    args = parser.parse_args()

    sr, raw = load_wav_mono(args.wav)
    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz WAV (model setting), got {sr} Hz: {args.wav}"
        )

    x_for_dsp = raw if args.no_dc_block else dc_block_filter(raw)

    log_mel, frame_times = compute_mfe_like(x_for_dsp, sr)

    frame_len = int(round(FRAME_LENGTH_SEC * sr))
    frame_step = int(round(FRAME_STRIDE_SEC * sr))
    framed = frame_signal(x_for_dsp, frame_len, frame_step)
    raw_rms = np.sqrt(np.mean(framed**2, axis=1) + 1e-12)
    dsp_energy = np.mean(log_mel, axis=1)

    t = np.arange(len(raw)) / sr

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)

    axes[0].plot(t, raw, linewidth=0.8)
    axes[0].set_title("Raw Microphone Waveform")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(t, x_for_dsp, linewidth=0.8, color="tab:orange")
    axes[1].set_title("Signal Used by DSP (After DC-Block HPF)")
    axes[1].set_ylabel("Amplitude")

    im = axes[2].imshow(
        log_mel.T,
        origin="lower",
        aspect="auto",
        extent=[frame_times[0], frame_times[-1], 0, NUM_FILTERS],
        cmap="magma",
    )
    axes[2].set_title("Post-DSP Features (Log Mel Filterbank, 40 bins)")
    axes[2].set_ylabel("Mel Bin")
    fig.colorbar(im, ax=axes[2], pad=0.01, label="Log Energy")

    axes[3].plot(frame_times, raw_rms, label="Raw Frame RMS", linewidth=1.2)
    axes[3].plot(frame_times, dsp_energy, label="DSP Mean Log Energy", linewidth=1.2)
    axes[3].set_title("Raw vs DSP Energy Trend")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="best")

    plt.show()


if __name__ == "__main__":
    main()
