//! Own test binary: it changes the current directory and environment of the process.
use std::ffi::OsStr;
use vidpolish::adapters::python::run_helper;

#[test]
fn files_next_to_the_recording_cannot_run_code_or_change_settings() {
    let planted = tempfile::tempdir().unwrap();
    let dir = planted.path();
    for module in ["json.py", "numpy.py", "sitecustomize.py"] {
        std::fs::write(dir.join(module), "raise SystemExit('planted module ran')").unwrap();
    }
    std::fs::write(dir.join("uv.toml"), "not valid toml [").unwrap();
    std::fs::write(dir.join(".python-version"), "2.6").unwrap();
    std::env::set_current_dir(dir).unwrap();
    // SAFETY: the only test in this binary, and no other thread reads the environment.
    unsafe {
        std::env::set_var("PYTHONPATH", dir);
        std::env::set_var("OLLAMA_API_KEY", "secret");
    }
    let out = dir.join("out.json");
    run_helper(
        &[],
        "import json, os, sys\n\
         open(sys.argv[1], 'w').write(json.dumps([os.getcwd(), os.environ.get('OLLAMA_API_KEY')]))",
        &[out.as_os_str(), OsStr::new("unused")],
    )
    .unwrap();
    let (cwd, key): (String, Option<String>) =
        serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap();
    assert_eq!(key, None);
    assert_ne!(
        std::path::Path::new(&cwd).file_name(),
        dir.file_name(),
        "helper ran in the recording's folder"
    );
}
