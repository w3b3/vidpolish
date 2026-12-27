use clap::Parser;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::thread;
use tempfile::TempDir;
use vidpolish::adapters::ffmpeg::{measure_ebur128, probe_media};
use vidpolish::adapters::whisper::{TranscribeMode, Transcriber};
use vidpolish::cli::Cli;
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

    fn speech_ranges(&self, _: &Path, _: &Path) -> anyhow::Result<Vec<(f64, f64)>> {
        Ok(vec![(0.0, 5.0)])
    }

    fn transcribe_clips(
        &self,
        _media_path: &Path,
        _out_json: &Path,
        _lang: &str,
        clips: &[Vec<(f64, f64)>],
    ) -> anyhow::Result<Vec<String>> {
        Ok(vec!["world what".into(); clips.len()])
    }
}

fn spawn_mock_ollama() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = thread::spawn(move || {
        // Expect 2 calls: judge_cuts, proofread_transcript
        for _ in 0..2 {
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
            } else {
                assert!(body_str.contains("proofreading"));
                r#"{"message":{"content":"{\"0\":\"Hello world, welcome!\",\"1\":\"\"}"}}"#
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
fn one_recording_becomes_youtube_and_linkedin_videos() {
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
            "color=c=white:s=1280x800:r=30:d=5.0",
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

    let cli = Cli::parse_from([
        "vidpolish",
        input_mp4.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--edit-plan",
        plan_path.to_str().unwrap(),
        "--min-silence",
        "0.35",
        "--denoise",
        "afftdn",
        "--ollama-url",
        &mock_url,
    ]);
    pipeline::run_with_transcriber(cli, &FakeTranscriber).unwrap();
    server_handle.join().unwrap();

    let srt = std::fs::read_to_string(out_dir.join("sample_en.srt")).unwrap();
    assert!(srt.contains("welcome!"), "{srt}");
    assert!(!srt.contains("Thank you"), "hallucination kept: {srt}");

    let youtube = out_dir.join("sample_youtube.mp4");
    let linkedin = out_dir.join("sample_linkedin.mp4");
    for (path, size) in [(&youtube, (1920, 1080)), (&linkedin, (1080, 1350))] {
        let info = probe_media(path).unwrap();
        assert_eq!((info.width, info.height), size);
        assert!(info.video_duration < 3.6, "dur={}", info.video_duration);
        assert!((info.video_duration - info.audio_duration.unwrap()).abs() < 0.05);
        assert!(!info.is_vfr());
        let loud = measure_ebur128(path).unwrap();
        assert!((loud.integrated_lufs + 14.0).abs() <= 1.0, "{loud:?}");
        assert!(loud.true_peak_dbfs <= -0.8, "{loud:?}");
    }

    // Captions live in the band under the recording, never on top of it.
    let lk = gray_frame(&linkedin, 1.0, 1080, 1350);
    let bright = |rows: std::ops::Range<usize>| {
        lk[rows.start * 1080..rows.end * 1080]
            .iter()
            .filter(|p| **p > 150)
            .count()
    };
    assert!(bright(1090..1340) > 500, "no caption in the band");
    let mid = &lk[(550 * 1080 + 60)..(550 * 1080 + 1020)];
    assert!(mid.iter().all(|p| *p > 225), "recording is covered");
}

fn gray_frame(video: &Path, at: f64, w: usize, h: usize) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &at.to_string(), "-i"])
        .arg(video)
        .args(["-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert_eq!(out.stdout.len(), w * h);
    out.stdout
}

#[test]
fn silent_screen_recording_drops_idle_time_and_shows_the_right_frames() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("demo.mp4");
    // No audio. A corner blinks during 0-2s and 8-10s; in between the screen is frozen except
    // that it turns bright at 5s, so a wrong time mapping is visible.
    let ok = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
        .arg("color=black:s=640x400:r=30:d=10,format=gray,geq=lum='if(lt(X,80)*lt(Y,80)*(lt(T,2)+gte(T,8)),200*mod(floor(N/3),2),if(lt(T,5),80,200))'")
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&input)
        .status()
        .unwrap();
    assert!(ok.success());

    let cli = Cli::parse_from([
        "vidpolish",
        input.to_str().unwrap(),
        "--formats",
        "youtube",
        "--speed",
        "1",
        "--no-llm",
    ]);
    pipeline::run_with_transcriber(cli, &FakeTranscriber).unwrap();

    let out = dir.path().join("demo_youtube.mp4");
    let info = probe_media(&out).unwrap();
    assert!(info.audio_duration.is_none());
    assert!(
        (4.3..6.0).contains(&info.video_duration),
        "dur={}",
        info.video_duration
    );
    let center = |t: f64| gray_frame(&out, t, 1920, 1080)[540 * 1920 + 960];
    assert!(center(1.0) < 110, "start: {}", center(1.0));
    let end = center(info.video_duration - 0.5);
    assert!(end > 190, "end: {end}");
}

/// A flash and a beep happen together at 1.0, 3.5 and 6.5 s. After a cut, a fast-forward and a
/// speedup they must still happen together, at the times the plan predicts.
#[test]
fn picture_and_sound_stay_in_sync_across_cuts_and_fast_forward() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("sync.mov");
    let on = "between(mod(t,100),1,1.2)+between(t,3.5,3.7)+between(t,6.5,6.7)";
    let ok = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "color=black:s=640x360:r=30:d=8,drawbox=color=white:t=fill:enable='{on}'"
        ))
        .args(["-f", "lavfi", "-i"])
        .arg(format!("aevalsrc='0.4*sin(2*PI*880*t)*({on})':s=48000:d=8"))
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
        .arg(&input)
        .status()
        .unwrap();
    assert!(ok.success());

    let plan = dir.path().join("plan.json");
    let cut = |kind: &str, start: f64, end: f64| {
        serde_json::json!({"id": 0, "kind": kind, "start": start, "end": end, "token": "",
            "context_before": "", "context_after": "", "approved": true, "reason": ""})
    };
    // 1.5-2.5 removed; 4.0-6.1 plays at 2x.
    std::fs::write(
        &plan,
        serde_json::json!({
            "fps": 30, "source_duration": 8.0,
            "pacing": {"speed": 1.2, "target_seconds": 0.0, "max_auto_speed": 1.25, "min_gap_frames": 4},
            "candidates": [cut("silence", 1.5, 2.5), cut("fast_forward", 4.0, 6.1)]
        })
        .to_string(),
    )
    .unwrap();
    let cli = Cli::parse_from([
        "vidpolish",
        input.to_str().unwrap(),
        "--formats",
        "youtube",
        "--denoise",
        "off",
        "--no-captions",
        "--no-llm",
        "--apply-edit-plan",
        plan.to_str().unwrap(),
    ]);
    pipeline::run_with_transcriber(cli, &FakeTranscriber).unwrap();
    let out = dir.path().join("sync_youtube.mp4");

    let onsets = |levels: Vec<bool>, step: f64| -> Vec<f64> {
        (1..levels.len())
            .filter(|&i| levels[i] && !levels[i - 1])
            .map(|i| i as f64 * step)
            .collect()
    };
    let raw = |args: &[&str]| {
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&out)
            .args(args)
            .arg("-")
            .output()
            .unwrap()
            .stdout
    };
    let video = raw(&["-vf", "scale=1:1:flags=area,format=gray", "-f", "rawvideo"]);
    let flashes = onsets(video.iter().map(|p| *p > 128).collect(), 1.0 / 30.0);
    let audio = raw(&["-ac", "1", "-ar", "48000", "-f", "s16le"]);
    let beeps = onsets(
        audio
            .chunks_exact(480)
            .map(|w| {
                w.chunks_exact(2)
                    .any(|s| i16::from_le_bytes([s[0], s[1]]).unsigned_abs() > 3000)
            })
            .collect(),
        0.005,
    );

    let expected = [1.0 / 1.2, 2.5 / 1.2, (3.0 + 2.1 / 2.0 + 0.4) / 1.2];
    assert_eq!(flashes.len(), 3, "{flashes:?}");
    assert_eq!(beeps.len(), 3, "{beeps:?}");
    for i in 0..3 {
        assert!(
            (flashes[i] - expected[i]).abs() < 0.04,
            "{flashes:?} {expected:?}"
        );
        assert!(
            (beeps[i] - flashes[i]).abs() < 0.045,
            "{beeps:?} {flashes:?}"
        );
    }
}
