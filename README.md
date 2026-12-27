# `vidpolish`

Single-command Rust video optimization pipeline for macOS / Apple Silicon recordings (screen captures & OBS talking-head videos).

## What One Command Does

1. **VFR → CFR normalization & 1080p cap:** Detects variable frame rate recordings (`r_frame_rate != avg_frame_rate`) and converts cleanly to CFR (`30 fps`, `h264_videotoolbox`, preserving `bt709` color metadata). Caps the short edge at `1080 px` by default (`--max-res 1080`: `4096×2304 → 1920×1080`, `2160×3840 → 1080×1920`, while leaving `990×1906` iOS Simulator and `1080×1350` LinkedIn 4:5 captures untouched; pass `--max-res 0` to keep 4K).
2. **Neural RNNoise + zero-pumping linear loudness:** Profiles the true 10th/90th-percentile mic levels in Rust, lifts quiet mics into RNNoise's optimal operating range, runs neural `arnndn` (`sh.rnnn`, suppressing room hiss, sighs, and keyboard clacks; falls back to adaptive `afftdn` if offline) + light leveling + strictly fixed linear gain & lookahead true-peak limiter (`-15 LUFS`, `-1.5 dBTP`, zero dynamic AGC noise pumping during pauses).
3. **Hybrid silence + filler/stutter cutting:** Combines pure-Rust PCM silence detection, verbatim `mlx-whisper` word timestamps, a **voiced inter-word island detector** (catches Whisper-suppressed `"um"`/`"uh"` hesitations), 20 ms local RMS valley boundary snapping, and an **Ollama Cloud Editorial Judge** (`glm-5.3-flash:cloud` → `deepseek-v4.1-flash:cloud`) that separates genuine disfluencies from intentional emphasis.
4. **Frame-locked PCM cut & pitch-preserved speedup:** Exact rational frame-to-sample slicing with `15 ms` half-cosine micro-fades (zero clicks, `< 10 ms` A/V drift), balanced binary-tree `select` filtergraph, and `1.20x` speedup (auto-scaling up to `1.25x` if needed to fit `--target-seconds 890`).
5. **Proofread, multi-language translation & Vision-guided captions:** Re-transcribes the final cut with `mlx-whisper`, proofreads ASR typos & drops trailing hallucinations via Ollama Cloud, optionally translates into one or more locales (`--langs pt-BR,en-CA`), analyzes 3 keyframes with **Ollama Cloud Vision** to pick a zero-overlap safe zone + brand accent hex, and burns active-word-highlighted ASS captions (`-c:a copy`).
6. **Automated QA gate:** Verifies A/V drift `< 50 ms`, CFR, integrated loudness within `±1.8 LU`, true peak `≤ -0.8 dBFS`, and valid `.srt` cues.

## Prerequisites

- **Rust** (`>= 1.85`)
- **FFmpeg** (with `libass` and `h264_videotoolbox` on macOS or `libx264` elsewhere)
- **[uv](https://docs.astral.sh/uv/)** (runs `mlx-whisper` on Apple Silicon automatically)
- **Ollama Cloud** (optional — local signed-in `ollama` daemon with `glm-5.3-flash:cloud` / `deepseek-v4.1-flash:cloud`, or `OLLAMA_API_KEY` against `https://ollama.com`; pass `--no-llm` for 100% offline deterministic mode)

## Install

```bash
git clone https://github.com/w3b3/vidpolish.git
cd vidpolish
cargo install --path .
```

## Examples

```bash
# Full automatic pipeline (denoise + loudnorm + filler/silence trim + 1.2x + vision captions)
vidpolish ~/Desktop/Screen*.mov

# OBS LinkedIn 4:5 talk in pt-BR -> emit BOTH pt-BR and en-CA captioned MP4s under 15 min
vidpolish talk.mov --preset linkedin-4x5 --target-seconds 890 --langs pt-BR,en-CA

# Inspect/edit cuts before rendering
vidpolish demo.mov --dry-run --edit-plan /tmp/cuts.json
vidpolish demo.mov --apply-edit-plan /tmp/cuts.json

# Neural RNNoise denoising for very noisy rooms
vidpolish noisy.mov --denoise rnnoise

# 100% deterministic offline mode (no Ollama Cloud calls)
vidpolish demo.mov --no-llm --preset ios-sim --highlight-hex "#34D399"
```

## Ollama Cloud Routing

- Default: routes through your signed-in local Ollama proxy (`http://127.0.0.1:11434/api/chat`) using `glm-5.3-flash:cloud` with cloud-only fallback to `deepseek-v4.1-flash:cloud`.
- Headless / CI: set `--ollama-url https://ollama.com` and `OLLAMA_API_KEY=<token>` (automatically strips `:cloud` suffixes).
