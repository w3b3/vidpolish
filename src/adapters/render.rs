//! One decode, one composition and one encode per output.
use crate::adapters::ffmpeg::MediaInfo;
use crate::core::activity::{ANALYSIS_FPS, ANALYSIS_WIDTH, ActivityTrack};
use crate::core::camera::Camera;
use crate::core::compose::{Compositor, yuv420_len};
use crate::core::filtergraph::ffmpeg_escape_filter_path;
use crate::core::hdr::{paper_white, pq_to_sdr_cube};
use crate::core::layout::Layout;
use crate::core::timeline::Timeline;
use anyhow::{Context, Result, anyhow, bail};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};

pub struct Target {
    pub layout: Layout,
    pub camera: Camera,
    pub subtitles: Option<PathBuf>,
    pub output: PathBuf,
}

pub struct RenderJob<'a> {
    pub input: &'a Path,
    pub info: &'a MediaInfo,
    pub timeline: &'a Timeline,
    pub audio: Option<&'a Path>,
    pub work_dir: &'a Path,
    pub fps: u32,
    pub crf: u32,
}

struct Frame {
    data: Vec<u8>,
    unchanged: bool,
}

fn raw_video(input: &Path, configure: impl FnOnce(&mut Command)) -> Result<(Child, ChildStdout)> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args(["-map", "0:v:0"]);
    configure(&mut cmd);
    let mut child = cmd
        .args(["-f", "rawvideo", "pipe:1"])
        .stdout(Stdio::piped())
        .spawn()
        .context("Failed to launch ffmpeg")?;
    let out = child.stdout.take().context("ffmpeg has no stdout")?;
    Ok((child, out))
}

/// Fill `buf`; `false` at a clean end of stream.
fn read_frame(src: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut n = 0;
    while n < buf.len() {
        match src.read(&mut buf[n..])? {
            0 if n == 0 => return Ok(false),
            0 => bail!("video decoder stopped in the middle of a frame"),
            k => n += k,
        }
    }
    Ok(true)
}

pub fn analyze_activity(input: &Path, info: &MediaInfo) -> Result<ActivityTrack> {
    let w = ANALYSIS_WIDTH;
    let h = ((w as f64 * info.height as f64 / info.width as f64 / 2.0).round() as usize * 2).max(2);
    let (mut child, mut out) = raw_video(input, |c| {
        c.args(["-vf"]).arg(format!(
            "fps={ANALYSIS_FPS},scale={w}:{h}:flags=area,format=gray"
        ));
    })?;
    let mut track = ActivityTrack::new(w, h);
    let mut prev = vec![0u8; w * h];
    let mut cur = prev.clone();
    if read_frame(&mut out, &mut prev)? {
        track.observe(&prev);
        while read_frame(&mut out, &mut cur)? {
            track.push(&prev, &cur);
            track.observe(&cur);
            std::mem::swap(&mut prev, &mut cur);
        }
    }
    if !child.wait()?.success() {
        bail!("ffmpeg could not decode {}", input.display());
    }
    track.finish();
    Ok(track)
}

/// Write the HDR->SDR table for this recording and return its path and the measured white.
fn hdr_lut(input: &Path, info: &MediaInfo, work_dir: &Path) -> Result<(PathBuf, f64)> {
    const SAMPLES: usize = 6;
    let mut frames = Vec::new();
    for i in 0..SAMPLES {
        let t = info.video_duration * (i as f64 + 0.5) / SAMPLES as f64;
        let out = Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-ss"])
            .arg(format!("{t:.2}"))
            .arg("-i")
            .arg(input)
            .args(["-map", "0:v:0", "-frames:v", "1"])
            .args(["-vf", "scale=480:-2:flags=neighbor,format=yuv420p10le"])
            .args(["-f", "rawvideo", "pipe:1"])
            .output()?;
        let luma = out.stdout.len() / 2 * 2 / 3;
        frames.push(
            out.stdout[..luma / 2 * 2]
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect(),
        );
    }
    let white = paper_white(&frames);
    let path = work_dir.join("hdr_to_sdr.cube");
    std::fs::write(&path, pq_to_sdr_cube(white))?;
    Ok((path, white))
}

/// Largest source size any target can show, so 5K captures are not piped at full size.
fn working_size(info: &MediaInfo, targets: &[Target]) -> (u32, u32) {
    let scale = targets
        .iter()
        .flat_map(|t| {
            let view = t.layout.view.w as f64;
            t.camera.shots.iter().map(move |s| view / s.1.w)
        })
        .fold(0.0, f64::max);
    let scale = if scale < 0.9 { scale } else { 1.0 };
    let even = |v: u32| (((v as f64 * scale) / 2.0).round() as u32 * 2).max(2);
    (even(info.width), even(info.height))
}

fn spawn_encoder(job: &RenderJob, target: &Target, frames: u64) -> Result<Child> {
    let l = &target.layout;
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-hide_banner", "-loglevel", "error"])
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size"])
        .arg(format!("{}x{}", l.canvas_w, l.canvas_h))
        .args(["-framerate", &job.fps.to_string()])
        .args(["-color_range", "tv", "-colorspace", "bt709"])
        .args(["-color_primaries", "bt709", "-color_trc", "bt709"])
        .args(["-thread_queue_size", "64", "-i", "pipe:0"]);
    if let Some(a) = job.audio {
        cmd.arg("-i").arg(a).args(["-map", "0:v", "-map", "1:a"]);
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]);
    }
    if let Some(ass) = &target.subtitles {
        cmd.arg("-vf")
            .arg(format!("ass='{}'", ffmpeg_escape_filter_path(ass)));
    }
    cmd.args(["-c:v", "libx264", "-preset", "medium", "-profile:v", "high"])
        .args(["-crf", &job.crf.to_string()])
        .args(["-g", &(job.fps * 2).to_string(), "-pix_fmt", "yuv420p"])
        .args(["-color_range", "tv", "-colorspace", "bt709"])
        .args(["-color_primaries", "bt709", "-color_trc", "bt709"])
        .args(["-t", &format!("{:.6}", frames as f64 / job.fps as f64)])
        .args(["-movflags", "+faststart"])
        .arg(&target.output)
        .stdin(Stdio::piped());
    cmd.spawn().context("Failed to launch ffmpeg encoder")
}

fn encode(
    job: &RenderJob,
    target: &Target,
    rx: Receiver<Arc<Frame>>,
    (w, h): (u32, u32),
    frames: u64,
) -> Result<()> {
    let mut enc = spawn_encoder(job, target, frames)?;
    let mut stdin = enc.stdin.take().context("encoder has no stdin")?;
    let mut comp = Compositor::new(target.layout.clone(), w, h);
    let (kx, ky) = (
        w as f64 / job.info.width as f64,
        h as f64 / job.info.height as f64,
    );
    let mut piped = Ok(());
    for (n, frame) in rx.iter().enumerate() {
        let mut crop = target.camera.at(n as f64 / job.fps as f64);
        crop.x *= kx;
        crop.w *= kx;
        crop.y *= ky;
        crop.h *= ky;
        piped = stdin.write_all(comp.draw(&frame.data, frame.unchanged, crop)?);
        if piped.is_err() {
            break;
        }
    }
    drop(stdin);
    let status = enc.wait()?;
    if !status.success() {
        bail!("encoding {} failed ({status})", target.output.display());
    }
    piped.context("encoder closed early")
}

pub fn render(job: &RenderJob, targets: &[Target]) -> Result<()> {
    let (w, h) = working_size(job.info, targets);
    let frames = ((job.timeline.duration() * job.fps as f64).round() as u64).max(1);

    let mut filter = format!("setpts='{}',fps={}", job.timeline.setpts_expr(), job.fps);
    if job.info.is_hdr_pq() {
        let (lut, white) = hdr_lut(job.input, job.info, job.work_dir)?;
        eprintln!("      HDR recording: mapping {white:.0}-nit white to SDR");
        filter += &format!(
            ",scale={w}:{h}:flags=lanczos:in_color_matrix=bt2020,format=gbrp10le,\
             lut3d=file='{}':interp=tetrahedral,scale=out_color_matrix=bt709:out_range=tv",
            ffmpeg_escape_filter_path(&lut)
        );
    } else {
        filter += &format!(",scale={w}:{h}:flags=lanczos:out_color_matrix=bt709:out_range=tv");
    }
    filter += ",format=yuv420p";
    let script = job.work_dir.join("decode_filter.txt");
    std::fs::write(&script, filter)?;

    let (mut decoder, mut out) = raw_video(job.input, |c| {
        c.arg("-filter_script:v").arg(&script);
        c.args(["-frames:v", &frames.to_string()]);
    })?;

    std::thread::scope(|scope| -> Result<()> {
        let mut senders = Vec::new();
        let mut workers = Vec::new();
        for t in targets {
            let (tx, rx) = sync_channel::<Arc<Frame>>(4);
            senders.push(tx);
            workers.push(scope.spawn(move || encode(job, t, rx, (w, h), frames)));
        }

        let mut last: Option<Arc<Frame>> = None;
        let mut decode_error = None;
        let mut spare = vec![0u8; yuv420_len(w, h)];
        for n in 0..frames {
            let more = match read_frame(&mut out, &mut spare) {
                Ok(m) => m,
                Err(e) => {
                    decode_error = Some(e);
                    break;
                }
            };
            let frame = match (&last, more) {
                (None, false) => {
                    decode_error = Some(anyhow!("no video frames decoded"));
                    break;
                }
                // The recording ended a little early: hold its last picture.
                (Some(l), false) => Arc::new(Frame {
                    data: l.data.clone(),
                    unchanged: true,
                }),
                (l, true) => {
                    let unchanged = l.as_ref().is_some_and(|l| l.data == spare);
                    let data = std::mem::replace(&mut spare, vec![0u8; yuv420_len(w, h)]);
                    Arc::new(Frame { data, unchanged })
                }
            };
            last = Some(frame.clone());
            if senders.iter().any(|tx| tx.send(frame.clone()).is_err()) {
                break; // an encoder died; its worker reports why
            }
            if n > 0 && n % (job.fps as u64 * 30) == 0 {
                eprintln!("      {:3}%", n * 100 / frames);
            }
        }
        drop(senders);
        drop(out);
        let _ = decoder.kill();
        let _ = decoder.wait();
        for w in workers {
            w.join().map_err(|_| anyhow!("render thread panicked"))??;
        }
        decode_error.map_or(Ok(()), Err)
    })
}
