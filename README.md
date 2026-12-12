# SongTranscribe

A desktop music transcription assistant designed for isolating sounds, slowing down passages without altering pitch, instant sample-accurate A/B looping, and inspecting harmonies.

## Stage 1 Features (Core Player)

- **Audio Loading:** Supports WAV, FLAC, OGG (`soundfile`) and MP3, M4A, AAC (`PyAV` / bundled FFmpeg).
- **Multi-Resolution Waveform Timeline:** Responsive zoom & pan using a precomputed min/max peak pyramid.
- **Sample-Accurate A/B Looping:** Instant zero-gap loop wrap inside the PortAudio (`sounddevice`) callback.
- **Pitch-Preserving Time-Stretching:** Fixed speed presets (`0.25x`, `0.50x`, `0.75x`, `1.00x`) in the **Speed** menu next to **View**, rendered in a background worker via `pyrubberband`. On load, `0.25x`, `0.50x`, and `1.00x` are precompiled so switching is instant; `0.75x` is compiled on first use and then cached.
- **Markers:** Drop timestamped markers (`S`), jump directly to markers, or select two markers to define the `[A, B]` loop region.

## Stage 2 Features (Tempo Grid, Key & Pitch Shifting)

- **Musical Grid on the Waveform:** Faint quarter-note beat lines plus bold orange downbeat (bar) lines with bar numbers, drawn from the steady BPM and the Beat 1 anchor. The grid is off by default — enable it with the panel checkbox. Drag the orange anchor on the timeline (or press `D` / use the panel button to anchor Beat 1 at the playhead, ±1 beat buttons to nudge).
- **Multiple Tempos & Keys:** Add tempo sections at any point in the song ("Add at Playhead" in the Tempo panel); each section has its own BPM, time signature, and key, grid spacing/bar numbering adjust at boundaries, and the panel controls always edit the section at the playhead (click a section row to jump there). Keys left unset inherit the previous section's key.
- **Tempo Panel (Tempo menu, between Speed and EQ):** Tap tempo (`T` key or button, rolling average), manual BPM (20–300), time-signature selector (4/4, 3/4, 6/8, 12/8, …) with custom signatures via “+ Custom…”, grid on/off, optional snap of A/B loop points to Beat or Bar, and a live Bar/Beat readout for the playhead. Opens as a separate popup window, like the EQ panel.
- **Key & Pitch Shifting:** Pick the song's key (all 24 major/minor keys, scale shown) and pitch-shift by −12…+12 semitones plus ±100 cents fine-tune via Rubber Band at A4 = 440 Hz. The panel shows the key as heard after transposition; 0 st passes audio through untouched. Speed presets keep working on the shifted audio.
- **Per-Song Sessions:** Markers, speed, pitch, tempo sections/key/downbeat, loop, and playhead autosave to a `<song>.songtranscribe.json` sidecar next to the audio file and restore on reopen (matched by a sample-rate/duration fingerprint, so a session never applies to a different song that shares the filename).

## Stage 3 Features (EQ Isolation & Piano Spectrogram)

- **EQ Isolation:** Split the song into Bass/Mid/Treble frequency ranges (zero-phase FFT crossovers) and hear any range soloed or toned down — note these are frequency bands, not separated instruments. The panel opens as a separate popup window from the **EQ** menu. Presets include *Isolate Bass/Mids/Treble*, *Cut Bass*, *Cut Treble*, *Vocal Focus*, and *Piano - Left/Right Hand*; crossover frequencies (log sliders + numeric entry) and per-band gain/mute/solo are fully adjustable live. Band waveforms stack under the master timeline.
- **Piano Spectrogram:** An 88-key piano (A0–C8) with the spectrum plotted above each key at `A4 = 440 Hz`. The top notes around the playhead are highlighted (or averaged across the A/B loop region); click any key to identify its pitch. Analysis runs on the EQ'd mix, so muted bands' notes disappear from the peaks.

## Setup

### 1. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Install the `rubberband` CLI binary (required for speed != 1.0x)

`pyrubberband` delegates DSP time-stretching to the Rubber Band CLI (`rubberband.exe` on Windows, `rubberband` on macOS/Linux):

- **Windows:** Download the Rubber Band Library command-line utility from [breakfastquay.com/rubberband](https://breakfastquay.com/rubberband/) and place `rubberband.exe` (and any accompanying `.dll` files) into the local [`bin/`](bin/) directory, or add it to your system `PATH`.
- **macOS:** `brew install rubberband`
- **Linux (Debian/Ubuntu):** `sudo apt install rubberband-cli`

> Playback at `1.00x` works without `rubberband` installed.

## Running the App

Double-click [`SongTranscribe.bat`](SongTranscribe.bat) (or run `.venv\Scripts\transcribe.exe`), or launch from a terminal:

```powershell
.venv\Scripts\python.exe -m transcribe
```

Or using the installed entry point:

```powershell
.venv\Scripts\transcribe.exe
```

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause (preserves playhead position) |
| `S` | Drop marker at current playhead |
| `A` | Set loop start `A` at current playhead |
| `B` | Set loop end `B` at current playhead |
| `L` | Toggle A/B loop on / off |
| `T` | Tap tempo (tap along to the beat to set BPM) |
| `D` | Anchor Beat 1 (downbeat) at the current playhead |
| `Left` / `Right` | Seek backward / forward by 2 seconds (`Shift` for 10 seconds) |
| `Ctrl+O` | Open audio file |

## Running Tests

```powershell
.venv\Scripts\pytest.exe
```
