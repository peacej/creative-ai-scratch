#!/usr/bin/env python3
"""
Convert a Nano Banana generated spectrogram image into a soothing 30-second
alarm clock audio file (WAV + MP3) with a smooth linear volume increase.
"""

import argparse
import subprocess
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image
from scipy.ndimage import gaussian_filter1d


def image_to_intensity(img_rgb: np.ndarray) -> np.ndarray:
    """
    Convert an RGB spectrogram image (magma-like colormap) to a 2D normalized
    intensity array in [0, 1] using perceptual luminance, with light edge trim
    to remove any dark vignette borders.
    """
    h, w, _ = img_rgb.shape
    # Trim 2% borders to avoid edge vignette/frame artifacts
    y0, y1 = int(h * 0.02), int(h * 0.98)
    x0, x1 = int(w * 0.02), int(w * 0.98)
    cropped = img_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0

    # Perceptual luminance (Rec. 709) works cleanly and monotonically on magma
    lum = 0.2126 * cropped[:, :, 0] + 0.7152 * cropped[:, :, 1] + 0.0722 * cropped[:, :, 2]

    # Flip vertically so index 0 is lowest frequency (bottom of image)
    lum = np.flipud(lum)

    # Normalize to [0, 1]
    lum_min, lum_max = np.percentile(lum, 1), np.percentile(lum, 99.8)
    lum = np.clip((lum - lum_min) / max(lum_max - lum_min, 1e-6), 0.0, 1.0)
    return lum


def spectrogram_to_audio(
    image_path: Path,
    wav_path: Path,
    mp3_path: Path,
    plot_path: Path,
    duration_sec: float = 30.0,
    sr: int = 44100,
    n_fft: int = 2048,
    hop_length: int = 512,
    max_freq_hz: float = 3200.0,
    dynamic_range_db: float = 65.0,
    griffinlim_iters: int = 32,
) -> None:
    print(f"Loading spectrogram image: {image_path}")
    img = Image.open(image_path).convert("RGB")
    img_rgb = np.array(img)
    intensity = image_to_intensity(img_rgb)

    # Target STFT dimensions
    n_freq_bins = n_fft // 2 + 1
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    active_bins = int(np.searchsorted(freqs, max_freq_hz))
    active_bins = min(active_bins, n_freq_bins)

    n_samples = int(round(duration_sec * sr))
    n_frames = 1 + n_samples // hop_length

    print(
        f"Mapping image ({intensity.shape[0]}x{intensity.shape[1]}) -> "
        f"STFT ({active_bins} active bins up to {freqs[active_bins - 1]:.1f} Hz, "
        f"{n_frames} frames for {duration_sec:.1f}s)"
    )

    # Resize intensity map smoothly to (active_bins, n_frames)
    # PIL expects (width, height) = (n_frames, active_bins)
    pil_int = Image.fromarray((intensity * 65535.0).astype(np.uint16))
    pil_resized = pil_int.resize((n_frames, active_bins), resample=Image.Resampling.BICUBIC)
    mag_norm = np.array(pil_resized, dtype=np.float32) / 65535.0
    mag_norm = np.clip(mag_norm, 0.0, 1.0)

    # Normalize each time column's local spectral contrast so the quiet left side
    # retains crisp harmonic structure during Griffin-Lim reconstruction, before
    # we apply the exact linear volume ramp from 0s to 30s.
    col_peak = np.percentile(mag_norm, 99.5, axis=0)
    col_peak_smooth = gaussian_filter1d(col_peak, sigma=15)
    # Regularize so near-zero columns don't blow up noise
    col_norm = mag_norm / np.maximum(col_peak_smooth[np.newaxis, :], 0.04)
    col_norm = np.clip(col_norm, 0.0, 1.0)

    # Subtract column median (background haze) gently so harmonic bands sing cleanly
    col_floor = np.percentile(col_norm, 35, axis=0)
    col_clean = np.clip((col_norm - col_floor[np.newaxis, :] * 0.75) / (1.0 - col_floor[np.newaxis, :] * 0.75 + 1e-6), 0.0, 1.0)
    mag_clean = np.power(col_clean, 1.5)

    # Convert normalized [0, 1] intensity to linear STFT magnitude via dB scale
    db_spec = (mag_clean - 1.0) * dynamic_range_db
    active_mag = librosa.db_to_amplitude(db_spec)

    # Gentle warm spectral tilt (softens upper harmonics for a soothing alarm tone)
    active_freqs = freqs[:active_bins]
    tilt = 1.0 / (1.0 + (active_freqs / 1300.0) ** 1.5)
    # Roll off sub-60Hz rumble to keep smartphone speakers clean
    hp = np.clip((active_freqs - 45.0) / 45.0, 0.0, 1.0)
    active_mag *= (tilt * hp)[:, np.newaxis]

    # Place into full STFT magnitude matrix
    full_mag = np.zeros((n_freq_bins, n_frames), dtype=np.float32)
    full_mag[:active_bins, :] = active_mag

    print(f"Running Griffin-Lim phase reconstruction ({griffinlim_iters} iterations)...")
    audio = librosa.griffinlim(
        full_mag,
        n_iter=griffinlim_iters,
        hop_length=hop_length,
        win_length=n_fft,
        length=n_samples,
        rng=42,
    )

    # Level the slow RMS trend so the reconstructed harmonic bed has steady baseline loudness
    win = int(0.5 * sr)
    rms_raw = np.sqrt(
        np.convolve(audio ** 2, np.ones(win) / win, mode="same") + 1e-12
    )
    rms_trend = gaussian_filter1d(rms_raw, sigma=sr * 0.8)
    audio_leveled = audio / np.maximum(rms_trend, np.percentile(rms_trend, 5) * 0.5)

    # Apply exact linear volume increase from almost silent (0.015, ~-36 dB) at 0s
    # to full normal volume (1.0) at 30s
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    linear_ramp = 0.015 + 0.985 * t
    audio_shaped = audio_leveled * linear_ramp

    # Apply tiny anti-click fade-in (100ms) and gentle fade-out (300ms) at very end
    fade_in = int(0.10 * sr)
    fade_out = int(0.30 * sr)
    audio_shaped[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    audio_shaped[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    # Normalize to comfortable normal smartphone alarm loudness (~ -1.5 dBFS peak)
    peak = np.max(np.abs(audio_shaped))
    if peak > 0:
        target_peak = 10 ** (-1.5 / 20.0)  # ~0.841
        audio_shaped = audio_shaped * (target_peak / peak)

    # Compute final RMS in 3-second segments for verification
    print("\nFinal volume progression (RMS dBFS in 3-second windows):")
    for sec in range(0, int(duration_sec), 3):
        seg = audio_shaped[sec * sr : (sec + 3) * sr]
        seg_rms = np.sqrt(np.mean(seg ** 2) + 1e-12)
        seg_db = 20.0 * np.log10(seg_rms)
        print(f"  {sec:2d}s - {sec+3:2d}s: RMS = {seg_rms:.4f} ({seg_db:6.1f} dBFS)")

    # Write WAV
    sf.write(str(wav_path), audio_shaped, sr, subtype="PCM_16")
    print(f"\nSaved WAV: {wav_path} ({duration_sec:.2f}s, {sr} Hz)")

    # Encode to MP3 via ffmpeg
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "192k",
        "-metadata",
        "title=Gentle Morning Alarm (Nano Banana Spectrogram)",
        "-metadata",
        "artist=Nano Banana 3 + Griffin-Lim",
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved MP3: {mp3_path}")

    # Generate verification plot (waveform + RMS envelope + reconstructed spectrogram)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    times = np.linspace(0, duration_sec, n_samples)

    # Downsample for plotting speed
    step = max(1, n_samples // 15000)
    axes[0].plot(times[::step], audio_shaped[::step], color="#5b8def", alpha=0.6, linewidth=0.6, label="Waveform")
    rms_final = np.sqrt(np.convolve(audio_shaped ** 2, np.ones(win) / win, mode="same") + 1e-12)
    axes[0].plot(times[::step], rms_final[::step], color="#ff7f0e", linewidth=2.0, label="RMS Envelope (0.5s window)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Gentle Alarm Audio — Waveform & Linear Volume Envelope (0–30s)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.25)

    S_out = np.abs(librosa.stft(audio_shaped, n_fft=2048, hop_length=512))
    S_db = librosa.amplitude_to_db(S_out, ref=np.max)
    librosa.display.specshow(
        S_db, sr=sr, hop_length=512, x_axis="time", y_axis="hz", ax=axes[1], cmap="magma"
    )
    axes[1].set_ylim(0, max_freq_hz * 1.1)
    axes[1].set_title("Reconstructed Audio Spectrogram (0–3.5 kHz)")
    axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    plt.savefig(str(plot_path), dpi=130)
    plt.close(fig)
    print(f"Saved verification plot: {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert spectrogram image to MP3 audio.")
    parser.add_argument("image", type=Path, help="Input spectrogram image path")
    parser.add_argument("--wav", type=Path, default=Path("gentle_alarm.wav"))
    parser.add_argument("--mp3", type=Path, default=Path("gentle_alarm.mp3"))
    parser.add_argument("--plot", type=Path, default=Path("verification_plot.png"))
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()

    spectrogram_to_audio(
        image_path=args.image,
        wav_path=args.wav,
        mp3_path=args.mp3,
        plot_path=args.plot,
        duration_sec=args.duration,
    )
