use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DenoiseMode {
    /// Neural RNNoise (ffmpeg arnndn with cached sh.rnnn, falls back to afftdn if offline) + fixed linear gain + true-peak limiter
    Auto,
    /// Adaptive FFT denoise (afftdn) + EQ + fixed linear gain + true-peak limiter
    Afftdn,
    /// Neural RNNoise (ffmpeg arnndn with cached sh.rnnn) + EQ + fixed linear gain + true-peak limiter
    Rnnoise,
    /// Skip denoising and loudness normalization
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CaptionPreset {
    /// Use Ollama Cloud Vision on 3 keyframes (falls back to aspect-ratio heuristic if --no-vision/--no-llm)
    Auto,
    /// Portrait iOS Simulator screen recording (captions in lower black bezel below toolbar)
    IosSim,
    /// 4:5 LinkedIn OBS talking-head frame (1080x1350 with bottom footer)
    Linkedin4x5,
    /// 9:16 Reels / Shorts / TikTok vertical safe zone
    Reels9x16,
    /// 16:9 standard landscape video
    Landscape16x9,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EncoderChoice {
    Auto,
    Videotoolbox,
    Libx264,
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "vidpolish",
    version,
    about = "One-command video optimization: denoise, loudnorm, filler/silence trim, speedup, vision-guided captions & translation"
)]
pub struct Cli {
    /// Input video file (.mov, .mp4, .mkv)
    pub input: PathBuf,

    /// Explicit final captioned MP4 output path (default: <out-dir>/<stem>_cc.mp4)
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Output directory for all generated files (default: same directory as input)
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// Persistent working directory to cache intermediate artifacts (speeds up re-runs)
    #[arg(long)]
    pub work_dir: Option<PathBuf>,

    /// Keep intermediate <stem>_trimmed.mp4 alongside captioned output
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub keep_trimmed: bool,

    // --- Audio ---
    /// Audio denoise + cleanup mode
    #[arg(long, value_enum, default_value_t = DenoiseMode::Auto)]
    pub denoise: DenoiseMode,

    /// Target integrated loudness in LUFS (2-pass linear loudnorm)
    #[arg(long, default_value_t = -15.0)]
    pub lufs: f64,

    /// Target true peak ceiling in dBTP
    #[arg(long, default_value_t = -1.5)]
    pub true_peak: f64,

    // --- Pacing & Cuts ---
    /// Base playback speedup multiplier (default 1.20x for natural punchy delivery)
    #[arg(long, default_value_t = 1.20)]
    pub speed: f64,

    /// Target maximum duration in seconds (default 890 = 14m 50s LinkedIn limit).
    /// If trimmed audio exceeds this, speedup auto-scales up to --max-auto-speed.
    #[arg(long, default_value_t = 890.0)]
    pub target_seconds: f64,

    /// Soft cap for automatic speedup scaling when fitting --target-seconds
    #[arg(long, default_value_t = 1.25)]
    pub max_auto_speed: f64,

    /// Target CFR frame rate when normalizing VFR recordings
    #[arg(long, default_value_t = 30)]
    pub fps: u32,

    /// Disable filler/stutter/hesitation detection and cutting
    #[arg(long)]
    pub no_fillers: bool,

    /// Disable silence trimming
    #[arg(long)]
    pub no_silence_trim: bool,

    /// Minimum silence duration in seconds to trim
    #[arg(long, default_value_t = 0.40)]
    pub min_silence: f64,

    /// Seconds kept after speech ends before a silence cut
    #[arg(long, default_value_t = 0.12)]
    pub pad_before: f64,

    /// Seconds kept before next speech starts after a silence cut
    #[arg(long, default_value_t = 0.13)]
    pub pad_after: f64,

    /// Merge gaps shorter than N frames
    #[arg(long, default_value_t = 4)]
    pub min_gap_frames: u64,

    /// Cosine micro-fade duration in ms at cut boundaries
    #[arg(long, default_value_t = 15.0)]
    pub fade_ms: f64,

    /// Analyze audio, detect cuts, print EditPlan, and exit without rendering video
    #[arg(long)]
    pub dry_run: bool,

    /// Save the computed EditPlan JSON to this path
    #[arg(long)]
    pub edit_plan: Option<PathBuf>,

    /// Apply a previously generated (and optionally edited) EditPlan JSON instead of re-detecting cuts
    #[arg(long)]
    pub apply_edit_plan: Option<PathBuf>,

    // --- Video Encoding ---
    /// Video encoder selection
    #[arg(long, value_enum, default_value_t = EncoderChoice::Auto)]
    pub encoder: EncoderChoice,

    /// Target video bitrate for VideoToolbox (e.g. 8000k; default matches source)
    #[arg(long)]
    pub bitrate: Option<String>,

    /// Cap output short edge in pixels (downscale-only, aspect-preserved).
    /// Default 1080 turns 4K landscape into 1920x1080 and 4K portrait into 1080x1920 while
    /// keeping 1080p/4:5/iOS-sim captures untouched. Pass 0 to keep native resolution.
    #[arg(long, default_value_t = 1080)]
    pub max_res: u32,

    // --- Captions & Translation ---
    /// Skip captioning completely (emit trimmed/cleaned video only)
    #[arg(long)]
    pub no_captions: bool,

    /// Source spoken language ISO code (empty or "auto" to auto-detect)
    #[arg(long, default_value = "auto")]
    pub lang: String,

    /// Comma-separated output caption locales (e.g. "en-CA" or "pt-BR,en-CA").
    /// Defaults to the detected/specified source language.
    #[arg(long, value_delimiter = ',')]
    pub langs: Vec<String>,

    /// Caption layout preset
    #[arg(long, value_enum, default_value_t = CaptionPreset::Auto)]
    pub preset: CaptionPreset,

    /// Override caption bottom vertical margin in pixels
    #[arg(long)]
    pub margin_v: Option<u32>,

    /// Override caption horizontal margin in pixels
    #[arg(long)]
    pub margin_h: Option<u32>,

    /// Caption font family name
    #[arg(long, default_value = "Avenir Next")]
    pub font: String,

    /// Override caption font size in ASS units
    #[arg(long)]
    pub font_size: Option<u32>,

    /// Override active-word highlight hex color (e.g. "#34D399")
    #[arg(long)]
    pub highlight_hex: Option<String>,

    /// Max words per caption chunk
    #[arg(long, default_value_t = 5)]
    pub max_words: usize,

    /// Max characters per caption chunk
    #[arg(long, default_value_t = 34)]
    pub max_chars: usize,

    /// Write preview PNGs at 15%/50%/80% and exit before burning final video
    #[arg(long)]
    pub preview_only: bool,

    /// Optional directory to save 3 caption preview PNGs
    #[arg(long)]
    pub preview_dir: Option<PathBuf>,

    /// Emit SRT sidecar(s) only without burning video
    #[arg(long)]
    pub srt_only: bool,

    // --- AI / Ollama Cloud ---
    /// Ollama base URL (local proxy with signed-in :cloud models, or https://ollama.com)
    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_URL",
        default_value = "http://127.0.0.1:11434"
    )]
    pub ollama_url: String,

    /// Optional Ollama Cloud API key (used when targeting https://ollama.com)
    #[arg(long, env = "OLLAMA_API_KEY")]
    pub ollama_api_key: Option<String>,

    /// Primary Ollama Cloud model for editorial judging, vision layout, proofreading & translation
    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_MODEL",
        default_value = "glm-5.3-flash:cloud"
    )]
    pub ollama_model: String,

    /// Secondary Ollama Cloud fallback model
    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_FALLBACK",
        default_value = "deepseek-v4.1-flash:cloud"
    )]
    pub ollama_fallback: String,

    /// Optional separate Ollama Cloud model for Vision layout analysis (defaults to --ollama-model)
    #[arg(long)]
    pub vision_model: Option<String>,

    /// mlx-whisper HuggingFace model repo
    #[arg(long, default_value = "mlx-community/whisper-large-v3-turbo")]
    pub whisper_model: String,

    /// Disable all Ollama Cloud LLM/Vision calls (100% deterministic local mode)
    #[arg(long)]
    pub no_llm: bool,

    /// Disable Ollama Cloud Vision layout detection (still uses LLM for cuts/proofread/translation)
    #[arg(long)]
    pub no_vision: bool,

    /// Disable Ollama Cloud transcript proofreading pass
    #[arg(long)]
    pub no_proofread: bool,

    // --- Verification & Reporting ---
    /// Do not fail with non-zero exit if QA gate flags a warning
    #[arg(long)]
    pub allow_qa_warn: bool,

    /// Print full pipeline QA summary as JSON to stdout
    #[arg(long)]
    pub json_report: bool,
}
