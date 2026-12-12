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
| `scipy` *(planned, not needed)* | 3 | Linkwitz-Riley crossovers — implemented with NumPy FFT masks instead (zero-phase, perfect reconstruction) |
| `librosa` *(planned, not needed)* | 2–3 | CQT for piano-key spectrogram — implemented with Hann-windowed rFFT summed into semitone bands instead |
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
        │   ├── eq.py              # Stage 3: EqSettings, presets, FFT Bass/Mid/Treble split, EQ coordinator
        │   ├── processor.py       # Background workers: time-stretch + pitch shift via pyrubberband
        │   └── engine.py          # sounddevice OutputStream callback + zero-gap sample-accurate A/B loop
        │
        ├── analysis/
        │   ├── __init__.py
        │   ├── waveform.py        # Multi-resolution min/max peak pyramid for fast timeline zooming
        │   ├── tempo.py           # Stage 2: steady BPM grid, time signatures, downbeats, keys, tap tempo
        │   └── spectrogram.py     # Stage 3: piano-semitone spectrum + top-peak picking
        │
        ├── ui/
        │   ├── __init__.py
        │   ├── main_window.py     # Main layout, Open File dialog, hotkeys (Space, S, A/B, Loop toggle)
        │   ├── timeline_widget.py # pyqtgraph waveform (+ Stage 3 band rows), playhead, A/B loop, S markers
        │   ├── tempo_panel.py     # Stage 2: tap/manual BPM, time signature, downbeat/grid/snap, key & pitch
        │   ├── eq_panel.py        # Stage 3: presets, crossover sliders, per-band gain/mute/solo
        │   ├── piano_widget.py    # Stage 3: piano-key spectrogram with top-N highlighting
        │   └── transport_bar.py   # Play/Pause, loop controls, marker list (speed presets live in the Speed menu)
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
* Speeds are fixed presets (`0.25x`, `0.50x`, `0.75x`, `1.00x`) chosen from the **Speed** menu next to **View**. On load the coordinator precompiles `0.50x`, `1.00x`, and `0.25x` in the background and caches each stretched buffer, so preset switches are instant; `0.75x` is stretched lazily on first use and then cached.
* The cache is keyed to the current source mix (object identity + sample rate): loading a song or changing the EQ mix clears it and re-precompiles the presets for the new mix.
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
* **Speed Menu:** Exclusive preset dropdown next to **View** (`0.25x`, `0.50x`, `0.75x`, `1.00x`) with transient-preserving stretching; `0.25x`/`0.50x`/`1.00x` are precompiled at load, `0.75x` on first use.

---

## 4. Roadmap Beyond Stage 1

### Stage 2: Musical Grid, Key & Pitch Shifting — ✅ Implemented
* **Steady-BPM Rhythm Grid** (`src/transcribe/analysis/tempo.py`, `ui/tempo_panel.py`, timeline grid):
  * Tap tempo (`T` hotkey or panel button; rolling average of recent tap intervals, resetting after a >2 s gap), manual BPM slider/spinbox (20–300 BPM), and a Time Signature selector (`4/4`, `3/4`, `2/4`, `6/8`, `9/8`, `12/8`, `5/4`, `7/8`, `5/8`, `2/2`) plus a **+ Custom…** dialog (numerator 1–32, denominator 1/2/4/8/16) whose signatures join the combo, apply to the active section, and persist per-song in the session sidecar. The panel opens as a separate popup window toggled from the **Tempo** menu (between **Speed** and **EQ**), mirroring the Stage 3 EQ panel.
  * The waveform grid is **off by default** (enable it in the panel): faint quarter-note **beat lines** and bold orange **downbeat (bar) lines** labelled with global bar numbers when zoomed in, computed piecewise for the visible range from `(t - downbeat_offset) * bpm / 60` per section. The orange **Beat 1** anchor is draggable on the timeline, settable at the playhead (`D` hotkey / panel button), and nudgable by ±1 beat; the panel reports the Bar/Beat at the playhead.
  * **Multiple tempos/keys/time signatures mid-song:** a tempo map (`TempoMap`/`TempoSegment` in `tempo.py`) chains sections that each carry their own BPM, time signature, and key. The panel lists every section, adds one at the playhead, removes the selected one, and seeks on row click; the BPM/time-signature/key controls always edit the section sounding at the playhead, tap tempo retunes that section, and section boundaries are downbeats with bar numbers counting continuously across them. Keys left unset in a section inherit the previous section's key. Session files are v2 (`tempo_changes` list; v1 files still load).
  * Optional **Snap A/B points** to the nearest Beat or Bar when setting loop points at the playhead or dragging the loop region (marker-derived loops stay exact).
* **Key & Pitch Shifting** (`audio/processor.py`: `PitchSettings`/`PitchCoordinator`):
  * Key selector covering all 24 major/minor keys, displayed with its scale (natural minor); after a pitch shift the panel shows the **heard (transposed) key**.
  * Pitch shift of `-12` to `+12` semitones plus a `±100` cents fine-tune via `pyrubberband` at `A4 = 440 Hz`, rendered in the background in the EQ → pitch → time-stretch pipeline, so changing pitch (or EQ, with a pitch active) re-renders and re-precompiles the speed presets while playback continues on the previous buffer; `0 st` passes audio through with no rubberband call.
* **Per-Song Session Persistence** (`src/transcribe/session.py`):
  * Markers, speed, pitch, tempo grid, key, loop, and playhead autosave (400 ms debounce, flushed on close/opening another song) to a JSON sidecar next to the audio file (`<song>.songtranscribe.json`, written atomically) and restore on reopen — pitch/speed re-apply through the normal EQ → pitch → stretch pipeline.
  * The sidecar carries a fingerprint (sample rate + duration); mismatched, corrupt, or unsupported-version files are ignored rather than applied to the wrong song.

### Stage 3: EQ Isolation & Piano-Aligned Spectrogram — ✅ Implemented
* **Frequency Isolation (Bass / Mid / Treble)** (`src/transcribe/audio/eq.py`, `ui/eq_panel.py`):
  * Zero-phase FFT masks with raised-cosine (half-octave transition) crossovers (NumPy only; no `scipy` needed) split the master into `Bass`/`Mid`/`Treble` buffers whose sum reconstructs the original exactly. Splits run in a background `EqCoordinator` thread and are swapped into the engine/track mixer preserving playhead, loop, and speed (the speed cache is rebuilt for the new mix: current speed re-applied, load presets re-precompiled in the background).
  * Interactive panel (separate popup window toggled from the **EQ** menu, not docked in the main layout): preset dropdown (**Flat, Isolate Bass/Mids/Treble, Cut Bass, Cut Treble, Bass Boost, Presence Boost, Vocal Focus, Piano - Left/Right Hand**), log-scale Bass|Mid (40 Hz–1 kHz) and Mid|Treble (500 Hz–12 kHz) crossover sliders with numeric spinboxes, and per-band gain (−24…+12 dB) + Mute/Solo controls. Manual tweaks switch the preset to *Custom*; sliders are debounced, presets apply immediately. Bands are frequency ranges, not instrument stems — sounds sharing a range stay mixed.
  * The timeline shows **stacked Bass/Mid/Treble waveform rows** (X-linked to the master row) whenever a non-flat EQ is active.
* **Bottom Piano-Key Spectrogram** (`src/transcribe/analysis/spectrogram.py`, `ui/piano_widget.py`):
  * Hann-windowed rFFT (zero-padded for low-note resolution) summed into semitone bands for MIDI 21 (A0) – 108 (C8) at `A4 = 440 Hz` — the plan's Constant-Q layout without a `librosa` dependency.
  * Custom-painted 88-key keyboard with spectrum bars plotted directly above each key; the **top N peaks** (default 8, neighbour-suppressed) are highlighted in orange with note names/frequencies listed, and clicking a key reports its note.
  * Analysis runs on the **EQ'd mix** around the playhead (1 s window; refreshed on seek/pause/EQ change and throttled while playing), so muted bands' notes drop out of the peaks, with an optional toggle to **average across the A/B loop region** for sustained chords.

### Stage 4: MuseScore Integration & ML Stems (Stretch Goal)
* **MusicXML Export (`music21`):**
  * Export either the full song or the active `[A, B]` loop measures to `.musicxml` containing the defined tempo, time signature, key signature, and one staff/template per isolated track (blank measures, key-root placeholders, or inferred notes).
  * One-click **"Open in MuseScore"** via MuseScore CLI, plus optional MuseScore QML plugin integration if live in-app import triggers are desired.
* **ML Stem & Drum Transcription:**
  * Plug `demucs` stems (drums, bass, vocals, other) into `tracks.py` and optionally `basic-pitch` for melodic MIDI/MusicXML note suggestions.
