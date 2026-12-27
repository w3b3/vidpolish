# `vidpolish`

Turn one screen recording into two finished videos: a 16:9 one for YouTube and a vertical one for LinkedIn. Built for macOS / Apple Silicon recordings (QuickTime, screen capture, OBS) of code, web pages, slides and app demos.

```bash
vidpolish demo.mov
```

| File | What it is |
| --- | --- |
| `demo_youtube.mp4` | 1920x1080, clean picture |
| `demo_linkedin.mp4` | 1080x1350 (1080x1920 if the recording is phone-shaped), follows the action, captions drawn in |
| `demo_<lang>.srt` | Subtitles to upload with the YouTube video |

## What it does

1. **Finds the voice.** Drops dead or noisy channels, levels the mic, and uses Silero VAD to tell whether anyone speaks. Recordings with no audio or no speech are fine: still-screen time is trimmed instead, and the output has no audio track.
2. **Cleans it.** DeepFilterNet3 (falls back to RNNoise, then FFT denoise), gentle compression, and fixed-gain loudness at -14 LUFS / -1.5 dBTP.
3. **Tightens it.** Cuts silences, filler sounds, stutters and restarted phrases, and plays at 1.2x.
   - If nobody talks but the screen keeps changing (a build, a page load), that stretch is fast-forwarded to about 1.5 s instead of cut. Recordings that include a camera are only cut.
   - Fillers depend on the language: `um` is a filler in English and an article in Portuguese. Ambiguous words (`tipo`, `like`) are cut only if the language model agrees.
   - A sound the transcript does not explain is transcribed with and without the cut, and stays if a word would be lost.
4. **Frames it.** The vertical camera opens on the whole screen, moves in on typing and clicking, lines up with the text column, and pulls back when the page changes. Webcams and tickers are ignored. Captions have their own band and never cover the screen, unless the recording is already vertical.
5. **Renders it once.** One decode and one x264 encode per output. HDR recordings are converted to SDR using the white level measured in the recording.
6. **Checks it.** Size, frame rate, duration, audio/video length, loudness and true peak. Any failure exits non-zero.

## Install

Needs Rust 1.85+, FFmpeg with `libass` and `libx264`, and [uv](https://docs.astral.sh/uv/) (runs `mlx-whisper` and `pysilero-vad`). [Ollama](https://ollama.com) is optional, for reviewing cuts, proofreading and translating.

```bash
git clone https://github.com/w3b3/vidpolish.git
cd vidpolish
cargo install --path .
```

## Examples

```bash
# Quick look at the first 20 seconds
vidpolish demo.mov --preview 20

# Only the vertical one, in 9:16
vidpolish demo.mov --formats vertical

# Portuguese talk with Portuguese and English captions
vidpolish talk.mov --langs pt-BR,en-CA

# Review the cuts, edit `approved` in the JSON, then render
vidpolish demo.mov --dry-run --edit-plan cuts.json
vidpolish demo.mov --apply-edit-plan cuts.json

# Show the whole screen all the time in the vertical video
vidpolish demo.mov --no-follow
```

`vidpolish --help` lists everything else.

## Privacy

Audio and video never leave the machine. By default the **transcript** is sent to the configured Ollama model, which is a cloud model. For client material that must stay local, pass `--no-llm` or point `--ollama-model` and `--ollama-fallback` at local models.

## Coming from 0.1

`_cc.mp4` and `_trimmed.mp4` are replaced by `_youtube.mp4` and `_linkedin.mp4`. Gone: `--preset`, `--margin-h`, `--max-words`, `--max-chars`, `--max-res`, `--encoder`, `--bitrate`, `--output`, `--keep-trimmed`, `--srt-only`, `--preview-only`, `--preview-dir`, `--no-vision`, `--no-proofread`, `--vision-model`, `--min-gap-frames`, `--fade-ms`. Screenshots are no longer sent to a vision model. Saved edit plans must be regenerated.
