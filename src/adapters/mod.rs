pub mod ffmpeg;
pub mod ollama;
pub mod python;
pub mod render;
pub mod voice;
pub mod whisper;

use anyhow::{Context, Result};
use std::path::PathBuf;

/// `~/.cache/vidpolish/<name>`, created if missing.
fn cache_dir(name: &str) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    let dir = PathBuf::from(home).join(".cache/vidpolish").join(name);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}
