//! Runs the bundled Python helpers through `uv`.
use crate::adapters::cache_dir;
use anyhow::{Context, Result, bail};
use std::ffi::OsStr;
use std::process::Command;

/// Transitive dependencies are resolved as of this date, so a later upload cannot change them.
const RESOLVED_AS_OF: &str = "2026-12-20T00:00:00Z";

/// Run `script` with exactly pinned `packages`. Paths in `args` must be absolute.
///
/// Recordings often sit in a downloads folder, so nothing in the current directory may influence
/// what is executed: the helper starts in an empty private directory, Python runs isolated (`-I`
/// drops the current directory and `PYTHON*` from the import path) and uv ignores config files.
pub fn run_helper(packages: &[&str], script: &str, args: &[&OsStr]) -> Result<()> {
    // uv also looks for a `.venv` in every parent directory, and anyone can write to `/tmp`.
    let cwd = tempfile::tempdir_in(cache_dir("run")?)?;
    let mut cmd = Command::new("uv");
    cmd.args(["run", "-q", "--no-project", "--no-config", "--no-env-file"])
        .args(["--exclude-newer", RESOLVED_AS_OF]);
    for p in packages {
        cmd.args(["--with", p]);
    }
    let status = cmd
        .args(["python3", "-I", "-c", script])
        .args(args)
        .current_dir(cwd.path())
        .env_remove("OLLAMA_API_KEY")
        .env_remove("VIRTUAL_ENV")
        .env_remove("CONDA_PREFIX")
        .status()
        .context("Failed to launch `uv`")?;
    if !status.success() {
        bail!(
            "Python helper ({}) exited with {status}",
            packages.join(", ")
        );
    }
    Ok(())
}
