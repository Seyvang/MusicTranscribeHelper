# SongTranscribe

A desktop music transcription assistant designed for isolating sounds, slowing down passages without altering pitch, instant sample-accurate A/B looping, and inspecting harmonies.

## Stage 1 Features (Core Player)

- **Audio Loading:** Supports WAV, FLAC, OGG (`soundfile`) and MP3, M4A, AAC (`PyAV` / bundled FFmpeg).
- **Multi-Resolution Waveform Timeline:** Responsive zoom & pan using a precomputed min/max peak pyramid.
- **Sample-Accurate A/B Looping:** Instant zero-gap loop wrap inside the PortAudio (`sounddevice`) callback.
- **Pitch-Preserving Time-Stretching:** Continuous speed control (`0.25x` – `1.50x`) rendered in a background worker via `pyrubberband`.
- **Markers:** Drop timestamped markers (`S`), jump directly to markers, or select two markers to define the `[A, B]` loop region.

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
| `Left` / `Right` | Seek backward / forward by 2 seconds (`Shift` for 10 seconds) |
| `Ctrl+O` | Open audio file |

## Running Tests

```powershell
.venv\Scripts\pytest.exe
```
