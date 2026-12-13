# creative-ai-scratch

Fun creative AI & audio synthesis scripts by Jerry Chi.

## Scripts

| Script | Description |
| :--- | :--- |
| `compose_gentle_alarm.py` | Composes a soothing 30-second F-major morning alarm (Orchestral Harp, Grand Piano, Celesta, and Warm Pad) in MIDI, renders it with **FluidSynth** + a General MIDI SoundFont, applies smartphone-friendly EQ and a smooth linear volume ramp (`0s → 30s`), and exports stereo WAV, MP3, and a waveform/spectrogram verification plot. |
| `spectrogram_to_audio.py` | Converts a spectrogram image (e.g., from an image generator) into a 30-second audio file (WAV + MP3) using **Griffin-Lim** phase reconstruction (`librosa`), a linear volume ramp, and a verification plot. |

---

## Installation on macOS

### Prerequisites
- **macOS** (Apple Silicon or Intel)
- **Homebrew** ([brew.sh](https://brew.sh))
- **Python 3.10+**

### 1. Install system tools (`fluidsynth` and `ffmpeg`)

```bash
brew install fluid-synth ffmpeg
```

### 2. Download the MuseScore General HQ SoundFont (`.sf3`)

`compose_gentle_alarm.py` renders MIDI using real sampled instruments from a General MIDI SoundFont. Download `MuseScore_General.sf3` (~38–82 MB) into `~/SoundFonts/` (which the script auto-detects):

```bash
mkdir -p ~/SoundFonts
curl -L -o ~/SoundFonts/MuseScore_General.sf3 \
  https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3
```

> **Tip:** You can also use any other General MIDI `.sf2` or `.sf3` SoundFont (such as `FluidR3_GM.sf2`) by placing it in `~/SoundFonts/`, setting `SOUNDFONT_PATH`, or passing `--soundfont /path/to/file.sf2`.

### 3. Clone the repository and install Python dependencies

```bash
git clone https://github.com/peacej/creative-ai-scratch.git
cd creative-ai-scratch

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage

### 1. Compose & Render the Gentle Sunrise Alarm (`compose_gentle_alarm.py`)

```bash
python3 compose_gentle_alarm.py
```

Optional flags:

```bash
# Specify a custom SoundFont and output directory
python3 compose_gentle_alarm.py \
  --soundfont ~/SoundFonts/MuseScore_General.sf3 \
  --out-dir ./output
```

Outputs generated:
- `gentle_sunrise_alarm.mp3` — 30-second stereo MP3 (44.1 kHz, 192 kbps) ready to transfer to your smartphone as an alarm sound
- `gentle_sunrise_alarm.wav` — Uncompressed 16-bit stereo WAV
- `gentle_sunrise_alarm.mid` — Editable 4-track MIDI score
- `gentle_sunrise_verification.png` — Waveform, RMS envelope, and spectrogram plot

### 2. Convert a Spectrogram Image to Audio (`spectrogram_to_audio.py`)

```bash
python3 spectrogram_to_audio.py path/to/spectrogram.jpg \
  --wav output.wav \
  --mp3 output.mp3 \
  --plot verification.png \
  --duration 30.0
```
