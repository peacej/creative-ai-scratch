#!/usr/bin/env python3
"""
Compose and render a genuinely soothing, pleasant 30-second morning alarm piece
using real sampled instruments (Orchestral Harp, Soft Grand Piano, Celesta, and
Warm Pad) via FluidSynth + MuseScore General SoundFont, with a smooth linear
volume increase from almost silent (0s) to normal volume (30s).
"""

import argparse
import os
import subprocess
from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
from mido import Message, MetaMessage, MidiFile, MidiTrack
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt


BPM = 64.0
TICKS_PER_BEAT = 480
BEATS_PER_BAR = 4
TOTAL_BARS = 8  # 32 beats at 64 BPM = exactly 30.00 seconds
DURATION_SEC = (TOTAL_BARS * BEATS_PER_BAR) * (60.0 / BPM)


def beat_to_tick(beat: float) -> int:
    return int(round(beat * TICKS_PER_BEAT))


def add_events_to_track(track: MidiTrack, events: list[tuple[int, Message | MetaMessage]]) -> None:
    """Sort (abs_tick, msg) pairs and convert to delta-time MIDI messages."""
    # Ensure note_off happens before note_on at identical tick, and CC/program before note_on
    def sort_key(item: tuple[int, Message | MetaMessage]) -> tuple[int, int]:
        tick, msg = item
        if msg.is_meta:
            prio = 0
        elif msg.type == "program_change":
            prio = 1
        elif msg.type == "control_change":
            prio = 2
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            prio = 3
        else:
            prio = 4
        return (tick, prio)

    events.sort(key=sort_key)
    last_tick = 0
    for tick, msg in events:
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = tick


def build_midi(midi_path: Path) -> None:
    """
    Compose an 8-bar (30.0s) sunlit F-major morning piece:
      Ch 0: Orchestral Harp (Program 46) — gentle flowing arpeggios
      Ch 1: Acoustic Grand Piano (Program 0) — soft mellow chords + lyrical melody
      Ch 2: Celesta (Program 8) — delicate morning shimmer notes
      Ch 3: Pad 2 Warm (Program 89) — whisper-soft harmonic bed
    """
    mid = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    rng = np.random.default_rng(7)

    # Meta tempo track
    tempo_track = MidiTrack()
    mid.tracks.append(tempo_track)
    tempo_track.append(MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM), time=0))
    tempo_track.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    # 8-bar sunrise progression in F major (each bar = 4 beats = 3.75s)
    # Notes are MIDI numbers: F3=53, G3=55, A3=57, Bb3=58, C4=60, D4=62, E4=64, F4=65,
    # G4=67, A4=69, Bb4=70, C5=72, D5=74, E5=76, F5=77, G5=79, A5=81
    chords = [
        # Bar 0: Fmaj7 (0.00s - 3.75s)
        {"bass": 53, "harp": [53, 60, 65, 69, 72, 76, 72, 69], "piano": [53, 60, 64, 69], "pad": [53, 60, 65, 69]},
        # Bar 1: Dm9 (3.75s - 7.50s)
        {"bass": 50, "harp": [50, 57, 62, 65, 69, 76, 69, 65], "piano": [50, 57, 64, 65], "pad": [50, 57, 62, 65]},
        # Bar 2: Bbmaj7 (7.50s - 11.25s)
        {"bass": 46, "harp": [58, 62, 65, 69, 74, 77, 74, 69], "piano": [58, 62, 65, 69], "pad": [58, 62, 65, 69]},
        # Bar 3: C6 -> Csus4 warmth (11.25s - 15.00s)
        {"bass": 48, "harp": [48, 55, 60, 64, 67, 72, 69, 67], "piano": [48, 55, 60, 64], "pad": [48, 55, 60, 67]},
        # Bar 4: Fmaj9 (15.00s - 18.75s)
        {"bass": 53, "harp": [53, 60, 65, 67, 69, 72, 76, 72], "piano": [53, 60, 65, 67, 69], "pad": [53, 60, 65, 69]},
        # Bar 5: Am7 (18.75s - 22.50s)
        {"bass": 57, "harp": [57, 60, 64, 67, 72, 76, 72, 67], "piano": [57, 60, 64, 67], "pad": [57, 60, 64, 72]},
        # Bar 6: Bbmaj9 (22.50s - 26.25s)
        {"bass": 58, "harp": [58, 62, 65, 69, 72, 74, 77, 74], "piano": [58, 62, 65, 69], "pad": [58, 62, 65, 69]},
        # Bar 7: C9sus4 -> Fmaj7 peaceful resolution (26.25s - 30.00s)
        {"bass": 53, "harp": [53, 60, 65, 69, 72, 77, 81, 77], "piano": [53, 60, 65, 69, 72], "pad": [53, 60, 65, 69, 72]},
    ]

    # --- Track 1: Orchestral Harp (Ch 0, Program 46) ---
    harp_track = MidiTrack()
    mid.tracks.append(harp_track)
    harp_events: list[tuple[int, Message | MetaMessage]] = [
        (0, Message("program_change", channel=0, program=46)),
        (0, Message("control_change", channel=0, control=7, value=108)),   # Volume
        (0, Message("control_change", channel=0, control=10, value=48)),   # Pan slight left
        (0, Message("control_change", channel=0, control=91, value=82)),   # Reverb send
        (0, Message("control_change", channel=0, control=93, value=18)),   # Gentle chorus
    ]

    for bar_idx, chord in enumerate(chords):
        bar_start = bar_idx * BEATS_PER_BAR
        arp_notes = chord["harp"]
        # Gentle sustain pedal per bar so harp strings ring naturally into each other
        harp_events.append((beat_to_tick(bar_start), Message("control_change", channel=0, control=64, value=110)))
        harp_events.append((beat_to_tick(bar_start + 3.92), Message("control_change", channel=0, control=64, value=0)))

        # 8 eighth-note harp plucks per bar
        for i, note in enumerate(arp_notes):
            onset_beat = bar_start + i * 0.5
            # Subtle human rubato (+/- 10 ms)
            human_offset = float(rng.uniform(-0.012, 0.012)) if (bar_idx > 0 or i > 0) else 0.0
            start_tick = max(0, beat_to_tick(onset_beat + human_offset))
            dur_beats = 1.6 if bar_idx < 7 else max(0.45, 3.85 - i * 0.45)
            end_tick = beat_to_tick(min(bar_start + 3.95, onset_beat + dur_beats))

            # Gentle phrasing contour across each bar (arch shape)
            contour = [0, 4, 8, 12, 14, 10, 8, 6][i]
            vel = int(np.clip(54 + contour + rng.integers(-3, 4), 40, 78))
            harp_events.append((start_tick, Message("note_on", channel=0, note=note, velocity=vel)))
            harp_events.append((end_tick, Message("note_off", channel=0, note=note, velocity=0)))

    add_events_to_track(harp_track, harp_events)

    # --- Track 2: Soft Grand Piano (Ch 1, Program 0) ---
    piano_track = MidiTrack()
    mid.tracks.append(piano_track)
    piano_events: list[tuple[int, Message | MetaMessage]] = [
        (0, Message("program_change", channel=1, program=0)),
        (0, Message("control_change", channel=1, control=7, value=102)),
        (0, Message("control_change", channel=1, control=10, value=64)),   # Center
        (0, Message("control_change", channel=1, control=91, value=75)),   # Lush reverb
    ]

    # Soft rolled left-hand / mid-register piano chords on beat 1 of each bar
    for bar_idx, chord in enumerate(chords):
        bar_start = bar_idx * BEATS_PER_BAR
        piano_events.append((beat_to_tick(bar_start), Message("control_change", channel=1, control=64, value=120)))
        piano_events.append((beat_to_tick(bar_start + 3.90), Message("control_change", channel=1, control=64, value=0)))

        for k, note in enumerate(chord["piano"]):
            # Gentle upward roll (~35ms between notes)
            onset = bar_start + k * 0.045
            vel = int(np.clip(46 + k * 2 + rng.integers(-2, 3), 38, 60))
            piano_events.append((beat_to_tick(onset), Message("note_on", channel=1, note=note, velocity=vel)))
            piano_events.append((beat_to_tick(bar_start + 3.85), Message("note_off", channel=1, note=note, velocity=0)))

    # Lyrical, peaceful sunrise melody in F major pentatonic/diatonic (upper register)
    # Format: (beat_start, duration_beats, midi_note, velocity)
    melody = [
        # Bar 0 (Fmaj7): gentle opening phrase
        (0.5, 1.5, 69, 52),   # A4
        (2.0, 1.0, 72, 56),   # C5
        (3.0, 1.0, 74, 54),   # D5
        # Bar 1 (Dm9): tender answer
        (4.0, 2.0, 72, 56),   # C5
        (6.0, 1.0, 69, 50),   # A4
        (7.0, 1.0, 67, 48),   # G4
        # Bar 2 (Bbmaj7): hopeful rise
        (8.0, 1.5, 69, 55),   # A4
        (9.5, 0.5, 72, 54),   # C5
        (10.0, 2.0, 74, 58),  # D5
        # Bar 3 (C6): gentle pause
        (12.0, 2.5, 72, 56),  # C5
        (14.5, 1.5, 69, 52),  # A4
        # Bar 4 (Fmaj9): sunlit bloom (slightly higher)
        (16.0, 1.5, 77, 60),  # F5
        (17.5, 0.5, 76, 56),  # E5
        (18.0, 1.0, 72, 58),  # C5
        (19.0, 1.0, 74, 56),  # D5
        # Bar 5 (Am7): warm float
        (20.0, 2.0, 76, 60),  # E5
        (22.0, 1.0, 72, 55),  # C5
        (23.0, 1.0, 69, 52),  # A4
        # Bar 6 (Bbmaj9): luminous peak
        (24.0, 1.5, 74, 62),  # D5
        (25.5, 0.5, 76, 58),  # E5
        (26.0, 1.0, 77, 64),  # F5
        (27.0, 1.0, 79, 60),  # G5
        # Bar 7 (Fmaj7): serene resolution with warm sunrise bloom to the end
        (28.0, 3.8, 77, 62),  # F5
        (29.5, 2.3, 81, 58),  # A5
        (30.5, 1.4, 84, 56),  # C6 (gentle sunlit halo)
    ]

    for beat_start, dur, note, vel in melody:
        jitter = float(rng.uniform(-0.01, 0.01))
        st = max(0, beat_to_tick(beat_start + jitter))
        en = beat_to_tick(min(TOTAL_BARS * BEATS_PER_BAR - 0.05, beat_start + dur))
        piano_events.append((st, Message("note_on", channel=1, note=note, velocity=vel)))
        piano_events.append((en, Message("note_off", channel=1, note=note, velocity=0)))

    add_events_to_track(piano_track, piano_events)

    # --- Track 3: Celesta Morning Sparkle (Ch 2, Program 8) ---
    celesta_track = MidiTrack()
    mid.tracks.append(celesta_track)
    celesta_events: list[tuple[int, Message | MetaMessage]] = [
        (0, Message("program_change", channel=2, program=8)),
        (0, Message("control_change", channel=2, control=7, value=76)),
        (0, Message("control_change", channel=2, control=10, value=82)),   # Slight right
        (0, Message("control_change", channel=2, control=91, value=95)),   # Shimmering reverb
    ]

    sparkles = [
        (2.0, 1.8, 84, 46),   # C6
        (6.0, 1.8, 81, 44),   # A5
        (10.0, 2.0, 86, 48),  # D6
        (12.0, 2.5, 84, 46),  # C6
        (16.0, 2.0, 89, 52),  # F6
        (18.0, 1.8, 84, 48),  # C6
        (20.0, 2.0, 88, 52),  # E6
        (24.0, 1.8, 86, 54),  # D6
        (26.0, 2.0, 89, 56),  # F6
        (28.0, 3.8, 89, 56),  # F6
        (29.5, 2.4, 93, 52),  # A6
        (30.5, 1.4, 96, 48),  # C7
    ]
    for beat_start, dur, note, vel in sparkles:
        st = beat_to_tick(beat_start)
        en = beat_to_tick(min(TOTAL_BARS * BEATS_PER_BAR - 0.05, beat_start + dur))
        celesta_events.append((st, Message("note_on", channel=2, note=note, velocity=vel)))
        celesta_events.append((en, Message("note_off", channel=2, note=note, velocity=0)))

    add_events_to_track(celesta_track, celesta_events)

    # --- Track 4: Warm Ambient Pad (Ch 3, Program 89) ---
    pad_track = MidiTrack()
    mid.tracks.append(pad_track)
    pad_events: list[tuple[int, Message | MetaMessage]] = [
        (0, Message("program_change", channel=3, program=89)),
        (0, Message("control_change", channel=3, control=7, value=54)),    # Subtle warm cushion
        (0, Message("control_change", channel=3, control=10, value=64)),
        (0, Message("control_change", channel=3, control=91, value=90)),
    ]

    for bar_idx, chord in enumerate(chords):
        bar_start = bar_idx * BEATS_PER_BAR
        bar_end = (bar_idx + 1) * BEATS_PER_BAR - 0.04
        for note in chord["pad"]:
            pad_events.append((beat_to_tick(bar_start), Message("note_on", channel=3, note=note, velocity=48)))
            pad_events.append((beat_to_tick(bar_end), Message("note_off", channel=3, note=note, velocity=0)))

    add_events_to_track(pad_track, pad_events)

    mid.save(str(midi_path))
    print(f"Saved MIDI composition: {midi_path} ({DURATION_SEC:.2f}s at {BPM:.0f} BPM)")


def find_soundfont(explicit_path: Path | None = None) -> Path:
    if explicit_path is not None:
        if explicit_path.exists():
            return explicit_path
        raise FileNotFoundError(f"Specified SoundFont not found: {explicit_path}")

    env_path = os.environ.get("SOUNDFONT_PATH")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    home = Path.home()
    candidates = [
        # Local project / user directories (macOS & Linux)
        Path("MuseScore_General.sf3"),
        Path("soundfonts/MuseScore_General.sf3"),
        home / "SoundFonts" / "MuseScore_General.sf3",
        home / "SoundFonts" / "FluidR3_GM.sf2",
        # macOS Homebrew (Apple Silicon & Intel)
        Path("/opt/homebrew/share/soundfonts/MuseScore_General.sf3"),
        Path("/opt/homebrew/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/local/share/soundfonts/MuseScore_General.sf3"),
        Path("/usr/local/share/soundfonts/FluidR3_GM.sf2"),
        # Linux system SoundFonts
        Path("/usr/share/sounds/sf3/MuseScore_General.sf3"),
        Path("/usr/share/sounds/sf2/MuseScore_General.sf2"),
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
    ]
    for p in candidates:
        if p.exists():
            return p

    search_dirs = [
        Path("soundfonts"),
        home / "SoundFonts",
        Path("/opt/homebrew/share/soundfonts"),
        Path("/usr/local/share/soundfonts"),
        Path("/usr/share/sounds/sf3"),
        Path("/usr/share/sounds/sf2"),
    ]
    for root in search_dirs:
        if root.exists():
            for f in sorted(root.glob("*")):
                if f.suffix.lower() in {".sf2", ".sf3"}:
                    return f

    raise FileNotFoundError(
        "No SoundFont (.sf2/.sf3) found. Download MuseScore_General.sf3 into "
        "~/SoundFonts/ or pass --soundfont /path/to/soundfont.sf3 (see README.md)."
    )


def render_and_master(
    midi_path: Path,
    raw_wav: Path,
    final_wav: Path,
    mp3_path: Path,
    plot_path: Path,
    soundfont: Path | None = None,
    sr: int = 44100,
) -> None:
    sf_path = find_soundfont(soundfont)
    print(f"Rendering MIDI with FluidSynth using SoundFont: {sf_path}")

    cmd = [
        "fluidsynth",
        "-ni",
        "-g", "0.75",            # Clean headroom, zero internal clipping
        "-r", str(sr),
        "-R", "1",               # Built-in reverb ON
        "-C", "1",               # Built-in chorus ON
        "-o", "synth.reverb.room-size=0.72",
        "-o", "synth.reverb.damp=0.45",
        "-o", "synth.reverb.width=0.9",
        "-o", "synth.reverb.level=0.55",
        "-F", str(raw_wav),
        str(sf_path),
        str(midi_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    audio, file_sr = sf.read(str(raw_wav), dtype="float64")
    assert file_sr == sr, f"Expected {sr} Hz, got {file_sr} Hz"
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)

    target_samples = int(round(DURATION_SEC * sr))
    if len(audio) < target_samples:
        pad = np.zeros((target_samples - len(audio), audio.shape[1]), dtype=np.float64)
        audio = np.vstack([audio, pad])
    else:
        audio = audio[:target_samples]

    # Gentle high-pass at 70 Hz so smartphone speakers stay crystal clear
    b_hp, a_hp = butter(2, 70.0 / (sr / 2.0), btype="highpass")
    audio = filtfilt(b_hp, a_hp, audio, axis=0)

    # Gentle low-pass at 12.5 kHz for silky warm morning tone (no brittle highs)
    b_lp, a_lp = butter(2, 12500.0 / (sr / 2.0), btype="lowpass")
    audio = filtfilt(b_lp, a_lp, audio, axis=0)

    # Apply exact linear volume increase from almost silent (0.02, ~-34 dB) at 0s
    # to full normal volume (1.00) at 30s
    t = np.linspace(0.0, 1.0, target_samples, dtype=np.float64)
    linear_ramp = 0.02 + 0.98 * t
    audio *= linear_ramp[:, np.newaxis]

    # Smooth 80ms anti-click fade-in and gentle 400ms natural fade-out at 30s
    fade_in = int(0.08 * sr)
    fade_out = int(0.40 * sr)
    audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, np.newaxis]
    audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, np.newaxis]

    # Transparent soft-knee peak taming so normal smartphone loudness (~ -14 dBFS RMS
    # at the end) is achieved cleanly without clipping or sacrificing dynamics
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
        # Very gentle warmth/peak control: drive only 1.35x into smooth tanh limiter
        audio = np.tanh(audio * 1.35) / np.tanh(1.35)
        target_peak = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS true peak headroom
        audio = audio * target_peak

    # Log 3-second RMS progression
    mono = np.mean(audio, axis=1)
    print("\nFinal volume progression (RMS dBFS in 3-second windows):")
    for sec in range(0, int(DURATION_SEC), 3):
        seg = mono[sec * sr : (sec + 3) * sr]
        seg_rms = np.sqrt(np.mean(seg ** 2) + 1e-12)
        seg_db = 20.0 * np.log10(seg_rms)
        print(f"  {sec:2d}s - {sec+3:2d}s: RMS = {seg_rms:.4f} ({seg_db:6.1f} dBFS)")

    # Save stereo WAV
    sf.write(str(final_wav), audio, sr, subtype="PCM_16")
    print(f"\nSaved WAV: {final_wav} ({DURATION_SEC:.2f}s, {sr} Hz stereo)")

    # Encode stereo MP3 at 192 kbps
    mp3_cmd = [
        "ffmpeg",
        "-y",
        "-i", str(final_wav),
        "-codec:a", "libmp3lame",
        "-b:a", "192k",
        "-metadata", "title=Gentle Sunrise Alarm (Harp & Piano)",
        "-metadata", "artist=FluidSynth + MuseScore General",
        str(mp3_path),
    ]
    subprocess.run(mp3_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved MP3: {mp3_path}")

    # Plot waveform + true musical spectrogram
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    times = np.linspace(0, DURATION_SEC, target_samples)
    step = max(1, target_samples // 15000)
    win = int(0.5 * sr)
    rms_env = np.sqrt(np.convolve(mono ** 2, np.ones(win) / win, mode="same") + 1e-12)

    axes[0].plot(times[::step], mono[::step], color="#5b8def", alpha=0.55, linewidth=0.6, label="Waveform (Mono Mix)")
    axes[0].plot(times[::step], rms_env[::step], color="#ff7f0e", linewidth=2.0, label="RMS Envelope (0.5s window)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Gentle Sunrise Alarm (Harp, Piano, Celesta & Warm Pad) — Linear Volume Ramp (0–30s)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.25)

    S = np.abs(librosa.stft(mono.astype(np.float32), n_fft=2048, hop_length=512))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis="time", y_axis="hz", ax=axes[1], cmap="magma")
    axes[1].set_ylim(0, 4500)
    axes[1].set_title("Real Musical Spectrogram (Discrete Plucks, Chords & Harmonics, 0–4.5 kHz)")
    axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    plt.savefig(str(plot_path), dpi=130)
    plt.close(fig)
    print(f"Saved spectrogram & waveform plot: {plot_path}")

    # Remove intermediate raw render
    if raw_wav.exists():
        raw_wav.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compose and render a 30-second gentle morning alarm MP3 using FluidSynth."
    )
    parser.add_argument(
        "--soundfont",
        type=Path,
        default=None,
        help="Path to a .sf2 or .sf3 SoundFont file (auto-detected if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Directory where output MIDI, WAV, MP3, and plot will be written.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    midi_file = args.out_dir / "gentle_sunrise_alarm.mid"
    raw_wav = args.out_dir / "gentle_sunrise_raw.wav"
    final_wav = args.out_dir / "gentle_sunrise_alarm.wav"
    mp3_file = args.out_dir / "gentle_sunrise_alarm.mp3"
    plot_file = args.out_dir / "gentle_sunrise_verification.png"

    build_midi(midi_file)
    render_and_master(midi_file, raw_wav, final_wav, mp3_file, plot_file, soundfont=args.soundfont)
