use anyhow::Result;
use clap::Parser;
use vidpolish::cli::Cli;
use vidpolish::pipeline;

fn main() -> Result<()> {
    let cli = Cli::parse();
    pipeline::run(cli)
}
