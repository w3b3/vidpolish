use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::thread;
use tempfile::TempDir;
use vidpolish::adapters::ffmpeg::{measure_ebur128, probe_media};
use vidpolish::adapters::whisper::{TranscribeMode, Transcriber};
use vidpolish::cli::{CaptionPreset, Cli, DenoiseMode, EncoderChoice};
use vidpolish::core::captions::{TranscriptDoc, TranscriptSegment};
use vidpolish::core::cuts::WordToken;
use vidpolish::core::pcm::{PcmAudio, write_wav};
use vidpolish::pipeline;

struct FakeTranscriber;

impl Transcriber for FakeTranscriber {
    fn transcribe(
        &self,
        _media_path: &Path,
        out_json: &Path,
        _lang: Option<&str>,
        mode: TranscribeMode,
    ) -> anyhow::Result<TranscriptDoc> {
        let doc = match mode {
            TranscribeMode::VerbatimProbe => TranscriptDoc {
                language: "en".into(),
                text: "Hello world what what welcome.".into(),
                segments: vec![TranscriptSegment {
                    id: 0,
                    start: 0.4,
                    end: 4.6,
                    text: "Hello world what what welcome.".into(),
                    words: vec![
                        WordToken {
                            text: "Hello".into(),
                            start: 0.4,
                            end: 0.8,
                        },
                        WordToken {
                            text: "world".into(),
                            start: 0.85,
                            end: 1.3,
                        },
                        // Gap 1.30 -> 2.60 contains a synthetic 0.45s voiced island ("um") at 1.65..2.10!
                        WordToken {
                            text: "what".into(),
                            start: 2.65,
                            end: 2.95,
                        },
                        WordToken {
                            text: "what".into(),
                            start: 3.00,
                            end: 3.30,
                        },
                        WordToken {
                            text: "welcome.".into(),
                            start: 3.35,
                            end: 4.50,
                        },
                    ],
                }],
            },
            TranscribeMode::CleanCaption => TranscriptDoc {
                language: "en".into(),
                text: "Hello world what welcome. Thank you.".into(),
                segments: vec![
                    TranscriptSegment {
                        id: 0,
                        start: 0.1,
                        end: 2.5,
                        text: "Hello world what welcome.".into(),
                        words: vec![
                            WordToken {
                                text: "Hello".into(),
                                start: 0.1,
                                end: 0.5,
                            },
                            WordToken {
                                text: "world".into(),
                                start: 0.55,
                                end: 1.0,
                            },
                            WordToken {
                                text: "what".into(),
                                start: 1.1,
                                end: 1.5,
                            },
                            WordToken {
                                text: "welcome.".into(),
                                start: 1.55,
                                end: 2.4,
                            },
                        ],
                    },
                    TranscriptSegment {
                        id: 1,
                        start: 2.6,
                        end: 2.8,
                        text: "Thank you.".into(),
                        words: vec![
                            WordToken {
                                text: "Thank".into(),
                                start: 2.6,
                                end: 2.7,
                            },
                            WordToken {
                                text: "you.".into(),
                                start: 2.7,
                                end: 2.8,
                            },
                        ],
                    },
                ],
            },
        };
        std::fs::write(out_json, serde_json::to_string_pretty(&doc)?)?;
        Ok(doc)
    }
}

fn spawn_mock_ollama() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = thread::spawn(move || {
        // Expect 3 calls: 1) judge_cuts, 2) proofread_transcript, 3) analyze_layout (Vision)
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 8192];
            // Read headers + Content-Length body cleanly
            let mut content_len: usize = 0;
            let mut header_end: Option<usize> = None;
            loop {
                let n = stream.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let hdr = String::from_utf8_lossy(&req_buf[..pos]);
                    for line in hdr.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(he) = header_end
                    && req_buf.len() >= he + content_len
                {
                    break;
                }
            }
            let body_str = String::from_utf8_lossy(&req_buf);
            let reply_json = if body_str.contains("dialogue editor") {
                r#"{"message":{"content":"{\"decisions\":[{\"id\":0,\"action\":\"cut\",\"reason\":\"voiced filler\"},{\"id\":1,\"action\":\"cut\",\"reason\":\"duplicate word\"}]}"}}"#
            } else if body_str.contains("proofreading") {
                r#"{"message":{"content":"{\"0\":\"Hello world, welcome!\",\"1\":\"\"}"}}"#
            } else {
                r##"{"message":{"content":"{\"layout_name\":\"custom\",\"margin_v\":48,\"margin_h\":40,\"font_size\":42,\"highlight_hex\":\"#34D399\",\"reason\":\"bottom safe zone\"}"}}"##
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply_json.len(),
                reply_json
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    (format!("http://{addr}"), handle)
}

#[test]
fn end_to_end_pipeline_denoises_cuts_speeds_and_burns_captions() {
    let dir = TempDir::new().unwrap();
    let sr = 48_000u32;

    // Synthesize a 5.0s quiet noisy audio track:
    // 0.0-0.4 quiet noise, 0.4-1.3 speech, 1.3-1.65 quiet, 1.65-2.10 "um" island,
    // 2.10-2.65 quiet, 2.65-4.5 speech, 4.5-5.0 trailing quiet
    let mut samples = Vec::new();
    let segs = [
        (0.40, 0.002),
        (0.90, 0.06),
        (0.35, 0.002),
        (0.45, 0.045), // voiced "um" island
        (0.55, 0.002),
        (1.85, 0.06),
        (0.50, 0.002),
    ];
    let mut phase = 0.0f64;
    for (dur, amp) in segs {
        let n = (dur * sr as f64).round() as usize;
        for i in 0..n {
            // Mix low-level broadband-ish hash + 320 Hz tone
            let noise = (((i * 1103515245 + 12345) & 0xFFFF) as f64 / 32768.0 - 1.0) * 0.001;
            let sig = (phase * 2.0 * std::f64::consts::PI * 320.0).sin() * amp + noise;
            let v = (sig.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            samples.push(v);
            samples.push(v);
            phase += 1.0 / sr as f64;
        }
    }
    let wav_path = dir.path().join("src.wav");
    write_wav(
        &wav_path,
        &PcmAudio {
            sample_rate: sr,
            channels: 2,
            samples,
        },
    )
    .unwrap();

    // Mux into a real 5.0s MP4 via ffmpeg
    let input_mp4 = dir.path().join("sample.mp4");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#064E3B:s=540x960:r=30:d=5.0",
            "-i",
        ])
        .arg(&wav_path)
        .args([
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&input_mp4)
        .status()
        .unwrap();
    assert!(status.success(), "failed to build synthetic sample.mp4");

    let (mock_url, server_handle) = spawn_mock_ollama();
    let out_dir = dir.path().join("out");
    let plan_path = dir.path().join("edit_plan.json");

    let cli = Cli {
        input: input_mp4,
        output: None,
        out_dir: Some(out_dir.clone()),
        work_dir: None,
        keep_trimmed: true,
        denoise: DenoiseMode::Auto,
        lufs: -15.0,
        true_peak: -1.5,
        speed: 1.20,
        target_seconds: 890.0,
        max_auto_speed: 1.25,
        fps: 30,
        no_fillers: false,
        no_silence_trim: false,
        min_silence: 0.35,
        pad_before: 0.10,
        pad_after: 0.10,
        min_gap_frames: 3,
        fade_ms: 15.0,
        dry_run: false,
        edit_plan: Some(plan_path.clone()),
        apply_edit_plan: None,
        encoder: EncoderChoice::Libx264,
        bitrate: None,
        max_height: None,
        no_captions: false,
        lang: "en".into(),
        langs: vec![],
        preset: CaptionPreset::Auto,
        margin_v: None,
        margin_h: None,
        font: "Avenir Next".into(),
        font_size: None,
        highlight_hex: None,
        max_words: 5,
        max_chars: 34,
        preview_only: false,
        preview_dir: None,
        srt_only: false,
        ollama_url: mock_url,
        ollama_api_key: None,
        ollama_model: "glm-5.3-flash:cloud".into(),
        ollama_fallback: "deepseek-v4.1-flash:cloud".into(),
        vision_model: None,
        whisper_model: "mlx-community/whisper-large-v3-turbo".into(),
        no_llm: false,
        no_vision: false,
        no_proofread: false,
        allow_qa_warn: false,
        json_report: false,
    };

    pipeline::run_with_transcriber(cli, &FakeTranscriber).unwrap();
    server_handle.join().unwrap();

    let out_cc = out_dir.join("sample_cc.mp4");
    let out_srt = out_dir.join("sample_en.srt");
    assert!(out_cc.exists(), "captioned MP4 missing");
    assert!(out_srt.exists(), "SRT missing");
    assert!(plan_path.exists(), "EditPlan JSON missing");

    // Verify proofread dropped hallucinated "Thank you." and fixed text
    let srt_text = std::fs::read_to_string(&out_srt).unwrap();
    assert!(srt_text.contains("welcome!"), "srt={srt_text}");
    assert!(
        !srt_text.contains("Thank you"),
        "hallucination not stripped: {srt_text}"
    );

    // Verify output video is shorter than 5.0s, CFR, A/V synced, and loudness normalized
    let info = probe_media(&out_cc).unwrap();
    assert!(info.video_duration < 3.6, "dur={}", info.video_duration);
    assert!((info.video_duration - info.audio_duration).abs() < 0.05);
    assert!(!info.is_vfr());

    let loud = measure_ebur128(&out_cc).unwrap();
    assert!(
        (loud.integrated_lufs - -15.0).abs() <= 1.8,
        "lufs={}",
        loud.integrated_lufs
    );
    assert!(loud.true_peak_dbfs <= -0.8, "peak={}", loud.true_peak_dbfs);
}
