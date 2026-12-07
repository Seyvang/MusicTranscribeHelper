# SongTranscribe — Implementation Plan

A desktop music transcription assistant designed to make isolating sounds, slowing down passages without altering pitch, looping sections instantaneously, and inspecting harmonies easier.

---

## 1. Language & Tech Stack

**Language:** Python 3.11+ (with C/C++-backed DSP, plotting, and audio I/O libraries).

Python gives direct access to music information retrieval (MIR), MusicXML, and future ML stem-separation packages (`demucs`, `basic-pitch`) without needing a second backend service. To keep UI and audio playback responsive, heavy DSP runs in background worker threads and real-time playback reads pre-rendered `float32` NumPy buffers directly in a PortAudio callback.

### Stage 1 Packages (Core Player)
| Package | Purpose |
| :--- | :--- |
| `PySide6` | Desktop GUI framework (windows, toolbars, layouts, hotkeys, worker threads) |
| `pyqtgraph` | Fast waveform rendering, zoom/pan, playhead cursor, markers, and loop region |
| `numpy` | Canonical `float32` audio buffers, downsampled peak pyramids, sample slicing |
| `sounddevice` | Callback-based low-latency audio output via PortAudio |
| `soundfile` | Fast decoding of WAV, FLAC, and OGG into NumPy arrays |
| `av` (PyAV) | Bundled FFmpeg wheels for MP3, M4A, and AAC decoding without manual `PATH` setup |
| `pyrubberband` | Pitch-preserving time-stretching (requires `rubberband` CLI binary on `PATH` or in `bin/`) |

### Stage 2–4 Packages (Added Incrementally)
| Package | Stage | Purpose |
| :--- | :---: | :--- |
| `scipy` | 3 | Linkwitz-Riley crossovers (Bass/Mid/Treble split) and parametric EQ filters |
| `librosa` | 2–3 | Constant-Q Transform (CQT) for piano-key spectrogram, peak picking, optional BPM/key hints |
| `music21` | 4 | MusicXML (`.musicxml`) export with tempo, time signature, key, measures, and staves |
| `demucs` *(optional)* | 4 | ML source separation (drums, bass, vocals, other); CPU-capable offline, faster with GPU |

---

## 2. Project File Structure

Focused on **Stage 1**, with clean module boundaries so Stages 2–4 plug in without rewriting the audio engine.

```text
D:\Code\SongTranscribe\
├── PLAN.md                        # This implementation plan
├── pyproject.toml                 # Dependencies, Python version, entry point
├── README.md                      # Setup instructions (including rubberband binary)
├── bin/                           # Optional local rubberband.exe for Windows
└── src/
    └── transcribe/
        ├── __init__.py
        ├── main.py                # Application bootstrap & Qt event loop
        ├── state.py               # Central AppState (song metadata, playhead, A/B loop, markers, speed)
        │
        ├── audio/
        │   ├── __init__.py
        │   ├── loader.py          # Decode WAV/FLAC/OGG/MP3/M4A -> canonical float32 stereo + sample rate
        │   ├── tracks.py          # Track/Stem abstraction (Stage 1: Master; Stage 3+: Bass/Mid/Treble/ML Stems)
        │   ├── processor.py       # Background QThread worker: time-stretch via pyrubberband
        │   └── engine.py          # sounddevice OutputStream callback + zero-gap sample-accurate A/B loop
        │
        ├── analysis/
        │   ├── __init__.py
        │   └── waveform.py        # Multi-resolution min/max peak pyramid for fast timeline zooming
        │
        ├── ui/
        │   ├── __init__.py
        │   ├── main_window.py     # Main layout, Open File dialog, hotkeys (Space, S, A/B, Loop toggle)
        │   ├── timeline_widget.py # pyqtgraph waveform, draggable playhead, A/B shaded loop, S markers
        │   └── transport_bar.py   # Play/Pause, speed slider (0.25x-1.50x), loop controls, marker list
        │
        └── export/
            └── __init__.py        # Reserved for Stage 4 MusicXML / MuseScore exporter
```

---

## 3. Stage 1: Core Player Design

### 3.1 Audio Loading & Peak Pyramid (`loader.py`, `waveform.py`)
* Decode any supported audio file into a contiguous `numpy.ndarray` of shape `(num_frames, channels)` (`float32`), storing `sample_rate` and `duration_sec`.
* Build a multi-resolution min/max peak cache (e.g., block sizes `64`, `256`, `1024`, `4096` samples) so `timeline_widget.py` selects the closest resolution for the current zoom level and stays responsive on full-length songs.

### 3.2 Track Abstraction for Future Isolation (`tracks.py`)
* Define a `TrackBuffer` / `TrackSet` container holding named audio buffers (`Master` in Stage 1) with `gain`, `mute`, and `solo` flags.
* The playback engine mixes enabled tracks into the active playback buffer—allowing Stage 3 (Bass/Mid/Treble EQ tracks) and Stage 4 (`demucs` instrument stems) to plug directly into the existing mixer and timeline.

### 3.3 Pre-Rendered Time-Stretching (`processor.py`)
* Keep all markers, loop waypoints, and the timeline anchored to **canonical song time** (seconds in the original audio).
* At `1.0x` speed, `active_audio` points directly to the unstretched buffer.
* When speed changes (e.g., `0.25x` to `1.50x`), a background worker runs `pyrubberband.time_stretch` and swaps `active_audio` once buffering completes.
* Time mapping between UI/markers and the active playback buffer uses:
  * `active_sample = int(song_time * sample_rate / speed)`
  * `song_time = (active_sample / sample_rate) * speed`

### 3.4 Instant Sample-Accurate A/B Looping (`engine.py`)
* `sounddevice.OutputStream` runs a lightweight callback reading frames sequentially from `active_audio` at `frame_cursor`.
* When `loop_enabled` is active and `frame_cursor + frames_needed > loop_end_sample`:
  1. Copy the tail slice `[frame_cursor : loop_end_sample]` into the output buffer.
  2. Immediately wrap `frame_cursor = loop_start_sample` and copy the remaining frames in the **same callback**.
* Result: seamless, instant looping with no disk I/O or seek latency.

### 3.5 Timeline, Markers & Controls (`state.py`, `ui/`)
* **Open Audio:** File menu / button supporting WAV, FLAC, OGG, MP3, M4A.
* **Play / Pause (`Space`):** Pause preserves the exact `song_time` playhead position.
* **Drop Marker (`S`):** Records a timestamped marker at the current `song_time` whether playing or paused.
* **Loop Waypoints (`A` / `B`):**
  * Set `A` and `B` directly at the playhead, drag region handles on the waveform, or click two markers to set `[A, B]`.
  * Toggle loop playback on/off; when paused inside/at a loop and resumed, playback repeats `[A, B]` indefinitely until stopped or unlooped.
* **Speed Slider:** Preset/continuous speed adjustment (`0.25x` – `1.50x`) with transient-preserving stretching.

---

## 4. Roadmap Beyond Stage 1

### Stage 2: Musical Grid, Key & Pitch Shifting
* **Steady-BPM Rhythm Grid:**
  * Tap-tempo hotkey/button (rolling average interval), manual BPM input, Time Signature selector (`4/4`, `3/4`, `6/8`, etc.), and a Downbeat (`Beat 1`) anchor on the timeline.
  * Auto-draw bar and beat markers across the waveform using `(t - downbeat_offset) * bpm / 60`.
  * Optional snap-to-beat/measure when setting `A`/`B` loop points.
* **Key & Pitch Shifting:**
  * Define the song's key (e.g., `C minor`, `F# major`) for display and scale reference.
  * Pitch shift in semitones (`-12` to `+12`) via `pyrubberband`, keeping `A4 = 440 Hz` standard tuning (with optional fine-tune cents offset if needed).

### Stage 3: EQ Isolation & Piano-Aligned Spectrogram
* **Frequency Isolation (Bass / Mid / Treble):**
  * Crossover filters (`scipy.signal`) splitting the track into `Bass`, `Mid`, and `Treble` waveforms stacked in the timeline with independent Mute/Solo/Gain controls, plus parametric EQ notches/boosts.
* **Bottom Piano-Key Spectrogram:**
  * Compute a **Constant-Q Transform (CQT)** tuned to `A4 = 440 Hz` so frequency bins map 1:1 to piano semitones.
  * Render an interactive piano keyboard along the bottom with the spectrum plotted directly above each key.
  * While paused, analyze the **designated short window around the playhead** and highlight the **top N peaks** on the piano keys (with an optional toggle to average across a dragged selection for sustained chords).

### Stage 4: MuseScore Integration & ML Stems (Stretch Goal)
* **MusicXML Export (`music21`):**
  * Export either the full song or the active `[A, B]` loop measures to `.musicxml` containing the defined tempo, time signature, key signature, and one staff/template per isolated track (blank measures, key-root placeholders, or inferred notes).
  * One-click **"Open in MuseScore"** via MuseScore CLI, plus optional MuseScore QML plugin integration if live in-app import triggers are desired.
* **ML Stem & Drum Transcription:**
  * Plug `demucs` stems (drums, bass, vocals, other) into `tracks.py` and optionally `basic-pitch` for melodic MIDI/MusicXML note suggestions.
