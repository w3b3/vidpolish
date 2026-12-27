use crate::core::layout::Format;
use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DenoiseMode {
    /// DeepFilterNet3, then RNNoise, then FFT denoise, whichever is available first
    Auto,
    Deepfilter,
    Rnnoise,
    Afftdn,
    /// Leave the audio as recorded: no denoise, no loudness normalization
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BurnCaptions {
    /// Vertical outputs only; YouTube gets a clean picture plus the .srt
    Vertical,
    All,
    None,
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "vidpolish",
    version,
    about = "Turn one screen recording into a YouTube (16:9) and a LinkedIn (vertical) video"
)]
pub struct Cli {
    /// Recording to polish (QuickTime, macOS screen capture, OBS...)
    pub input: PathBuf,

    /// Outputs to render
    #[arg(short, long, value_enum, value_delimiter = ',', default_values_t = [Format::Youtube, Format::Linkedin])]
    pub formats: Vec<Format>,

    /// Where to write results (default: next to the input)
    #[arg(short, long)]
    pub out_dir: Option<PathBuf>,

    /// Keep intermediate files here; transcripts are reused on the next run
    #[arg(long)]
    pub work_dir: Option<PathBuf>,

    /// Render only the first N seconds, for a quick look
    #[arg(long, value_name = "SECONDS")]
    pub preview: Option<f64>,

    // --- Picture ---
    /// Always show the whole screen in vertical outputs instead of zooming to the action
    #[arg(long)]
    pub no_follow: bool,

    /// Output frame rate
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(10..=60))]
    pub fps: u32,

    /// x264 quality (lower is better and bigger)
    #[arg(long, default_value_t = 18)]
    pub crf: u32,

    // --- Audio ---
    #[arg(long, value_enum, default_value_t = DenoiseMode::Auto)]
    pub denoise: DenoiseMode,

    /// Integrated loudness target (LUFS)
    #[arg(long, default_value_t = -14.0, allow_hyphen_values = true)]
    pub lufs: f64,

    /// True-peak ceiling (dBTP)
    #[arg(long, default_value_t = -1.5, allow_hyphen_values = true)]
    pub true_peak: f64,

    // --- Pacing & cuts ---
    /// Base playback speed
    #[arg(long, default_value_t = 1.20)]
    pub speed: f64,

    /// Speed up further, to at most --max-auto-speed, to fit this length (LinkedIn allows 15 min)
    #[arg(long, default_value_t = 890.0)]
    pub target_seconds: f64,

    #[arg(long, default_value_t = 1.25)]
    pub max_auto_speed: f64,

    /// Keep fillers, stutters and hesitations
    #[arg(long)]
    pub no_fillers: bool,

    /// Keep silences
    #[arg(long)]
    pub no_silence_trim: bool,

    /// Shortest silence to trim (seconds)
    #[arg(long, default_value_t = 0.40)]
    pub min_silence: f64,

    /// Breath kept after speech ends
    #[arg(long, default_value_t = 0.12)]
    pub pad_before: f64,

    /// Breath kept before speech resumes
    #[arg(long, default_value_t = 0.13)]
    pub pad_after: f64,

    /// Print the cut plan and stop
    #[arg(long)]
    pub dry_run: bool,

    /// Save the cut plan as JSON
    #[arg(long)]
    pub edit_plan: Option<PathBuf>,

    /// Use a saved plan; edit `approved`, `start` or `end` of its candidates to change the cuts
    #[arg(long)]
    pub apply_edit_plan: Option<PathBuf>,

    // --- Captions ---
    /// Which outputs get captions drawn into the picture
    #[arg(long, value_enum, default_value_t = BurnCaptions::Vertical)]
    pub burn: BurnCaptions,

    /// Skip transcription for captions altogether
    #[arg(long)]
    pub no_captions: bool,

    /// Spoken language (e.g. pt, en) or "auto"
    #[arg(long, default_value = "auto")]
    pub lang: String,

    /// Caption languages, e.g. "pt-BR,en-CA" (default: the spoken language)
    #[arg(long, value_delimiter = ',')]
    pub langs: Vec<String>,

    #[arg(long, default_value = "Avenir Next")]
    pub font: String,

    /// Caption size in output pixels
    #[arg(long)]
    pub font_size: Option<u32>,

    /// Distance from the bottom edge in output pixels
    #[arg(long)]
    pub margin_v: Option<u32>,

    /// Colour of the word being spoken
    #[arg(long, default_value = "#38BDF8")]
    pub highlight_hex: String,

    // --- Models ---
    /// Local Ollama (signed in for :cloud models) or https://ollama.com
    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_URL",
        default_value = "http://127.0.0.1:11434"
    )]
    pub ollama_url: String,

    #[arg(long, env = "OLLAMA_API_KEY", hide_env_values = true)]
    pub ollama_api_key: Option<String>,

    /// Model that reviews cuts, proofreads and translates
    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_MODEL",
        default_value = "glm-5.3-flash:cloud"
    )]
    pub ollama_model: String,

    #[arg(
        long,
        env = "VIDPOLISH_OLLAMA_FALLBACK",
        default_value = "deepseek-v4.1-flash:cloud"
    )]
    pub ollama_fallback: String,

    #[arg(long, default_value = "mlx-community/whisper-large-v3-turbo")]
    pub whisper_model: String,

    /// Never send the transcript to a language model; everything stays on this machine
    #[arg(long)]
    pub no_llm: bool,

    // --- Reporting ---
    /// Exit successfully even if the quality checks fail
    #[arg(long)]
    pub allow_qa_warn: bool,

    /// Print a JSON summary to stdout
    #[arg(long)]
    pub json_report: bool,
}
