//! Pure Rust + FFmpeg media engine (zero WebView2):
//! - Dedicated rodio audio thread for synced voice + background mixing & ducking
//! - FFmpeg RGBA frame streamer for crisp video scrubbing & live segment preview

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink, Source};

use crate::engine::{CREATE_NO_WINDOW, root};

pub const VID_W: usize = 640;
pub const VID_H: usize = 360;
const FRAME_BYTES: usize = VID_W * VID_H * 4;

fn find_media_tool(name: &str) -> PathBuf {
    let exe_name = if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() };
    let base = root();
    for cand in [
        base.join("ffmpeg").join("bin").join(&exe_name),
        base.join("ffmpeg").join(&exe_name),
    ] {
        if cand.is_file() {
            return cand;
        }
    }
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let links = PathBuf::from(&local).join("Microsoft").join("WinGet").join("Links").join(&exe_name);
            if links.is_file() {
                return links;
            }
            let pkgs = PathBuf::from(&local).join("Microsoft").join("WinGet").join("Packages");
            if let Ok(entries) = std::fs::read_dir(&pkgs) {
                for entry in entries.flatten() {
                    let dir_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if !dir_name.contains("ffmpeg") {
                        continue;
                    }
                    let direct = entry.path().join("bin").join(&exe_name);
                    if direct.is_file() {
                        return direct;
                    }
                    if let Ok(subs) = std::fs::read_dir(entry.path()) {
                        for sub in subs.flatten() {
                            let nested = sub.path().join("bin").join(&exe_name);
                            if nested.is_file() {
                                return nested;
                            }
                        }
                    }
                }
            }
        }
        for fixed in [
            PathBuf::from(r"C:\ffmpeg\bin").join(&exe_name),
            PathBuf::from(r"C:\Program Files\ffmpeg\bin").join(&exe_name),
        ] {
            if fixed.is_file() {
                return fixed;
            }
        }
    }
    PathBuf::from(exe_name)
}

pub fn find_ffmpeg() -> PathBuf {
    find_media_tool("ffmpeg")
}

pub fn find_ffprobe() -> PathBuf {
    let probe = find_media_tool("ffprobe");
    if probe.is_file() {
        return probe;
    }
    let ff = find_ffmpeg();
    if ff.is_file() {
        let sib = ff.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
        if sib.is_file() {
            return sib;
        }
    }
    PathBuf::from(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

pub fn probe_duration(path: &Path) -> f64 {
    let ffprobe = find_ffprobe();
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
    ])
    .arg(path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(out) = cmd.output() {
        if let Ok(s) = String::from_utf8(out.stdout) {
            if let Ok(v) = s.trim().parse::<f64>() {
                return v;
            }
        }
    }
    0.0
}

#[derive(Clone, Default)]
pub struct PlaybackClock {
    pub playing: bool,
    pub start_sec: f64,
    pub stop_at: f64,
    pub elapsed: f64,
    pub label: String,
    pub target: PlayTarget,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum PlayTarget {
    #[default]
    Monitor,
    Stage1,
    Stage7,
}

enum AudioCmd {
    PlayTrack {
        path: PathBuf,
        start_sec: f64,
        volume: f32,
        gen_id: u64,
    },
    PlaySegment {
        dub_audio: Option<PathBuf>,
        bg_audio: Option<PathBuf>,
        video_orig_fallback: Option<PathBuf>,
        play_from: f64,
        pre_roll: f64,
        speech_dur: f64,
        stop_after: f64,
        full_bg_vol: f32,
        ducked_bg_vol: f32,
        gen_id: u64,
    },
    Stop,
}

struct AudioThread {
    _stream: OutputStream,
    handle: OutputStreamHandle,
    voice: Option<Sink>,
    bg: Option<Sink>,
    active_gen: u64,
    cue_at: Option<(Instant, PathBuf, u64)>,
    unduck_at: Option<(Instant, f32, u64)>,
}

impl AudioThread {
    fn new(err_slot: &Arc<Mutex<Option<String>>>) -> Option<Self> {
        match OutputStream::try_default() {
            Ok((stream, handle)) => Some(Self {
                _stream: stream,
                handle,
                voice: None,
                bg: None,
                active_gen: 0,
                cue_at: None,
                unduck_at: None,
            }),
            Err(e) => {
                if let Ok(mut g) = err_slot.lock() {
                    *g = Some(format!("Audio output init failed: {e}"));
                }
                None
            }
        }
    }

    fn stop_all(&mut self) {
        if let Some(s) = self.voice.take() {
            s.stop();
        }
        if let Some(s) = self.bg.take() {
            s.stop();
        }
        self.cue_at = None;
        self.unduck_at = None;
    }

    fn tick(&mut self, err_slot: &Arc<Mutex<Option<String>>>) {
        let now = Instant::now();
        if let Some((when, path, gid)) = self.cue_at.clone() {
            if gid == self.active_gen && now >= when {
                self.cue_at = None;
                if let Some(bg) = &self.bg {
                    // Duck background cleanly when dubbed speech begins
                    if let Some((_, duck_vol, _)) = self.unduck_at {
                        bg.set_volume(duck_vol);
                    }
                }
                if let Some(sink) = open_file_or_ffmpeg_sink(&self.handle, &path, 0.0, None, 1.0, Some(err_slot)) {
                    self.voice = Some(sink);
                }
            }
        }
        if let Some((when, full_vol, gid)) = self.unduck_at {
            if gid == self.active_gen && self.cue_at.is_none() && now >= when {
                if let Some(bg) = &self.bg {
                    bg.set_volume(full_vol);
                }
                self.unduck_at = None;
            }
        }
    }
}

pub struct MediaEngine {
    audio_tx: Sender<AudioCmd>,
    play_gen: Arc<AtomicU64>,
    pub frame: Arc<Mutex<Option<egui::ColorImage>>>,
    pub clock: Arc<Mutex<PlaybackClock>>,
    vid_child: Arc<Mutex<Option<Child>>>,
    stop_flag: Arc<AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
}

impl MediaEngine {
    pub fn take_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|mut g| g.take())
    }

    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel::<AudioCmd>();
        let last_error = Arc::new(Mutex::new(None));
        let err_clone = last_error.clone();
        std::thread::spawn(move || {
            let mut at = AudioThread::new(&err_clone);
            loop {
                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(cmd) => {
                        if at.is_none() && !matches!(cmd, AudioCmd::Stop) {
                            at = AudioThread::new(&err_clone);
                        }
                        let Some(a) = at.as_mut() else { continue };
                        match cmd {
                            AudioCmd::Stop => {
                                a.active_gen = a.active_gen.wrapping_add(1);
                                a.stop_all();
                            }
                            AudioCmd::PlayTrack { path, start_sec, volume, gen_id } => {
                                a.stop_all();
                                a.active_gen = gen_id;
                                if let Some(sink) = open_file_or_ffmpeg_sink(&a.handle, &path, start_sec, None, volume, Some(&err_clone)) {
                                    a.voice = Some(sink);
                                }
                            }
                            AudioCmd::PlaySegment {
                                dub_audio,
                                bg_audio,
                                video_orig_fallback,
                                play_from,
                                pre_roll,
                                speech_dur,
                                stop_after,
                                full_bg_vol,
                                ducked_bg_vol,
                                gen_id,
                            } => {
                                a.stop_all();
                                a.active_gen = gen_id;
                                if let Some(dub_path) = dub_audio {
                                    if let Some(bg_path) = bg_audio {
                                        let initial_vol = if pre_roll > 0.05 { full_bg_vol } else { ducked_bg_vol };
                                        if let Some(bg_sink) = open_file_or_ffmpeg_sink(
                                            &a.handle,
                                            &bg_path,
                                            play_from,
                                            Some(stop_after),
                                            initial_vol,
                                            Some(&err_clone),
                                        ) {
                                            a.bg = Some(bg_sink);
                                        }
                                    }
                                    if pre_roll <= 0.05 {
                                        if let Some(sink) = open_file_or_ffmpeg_sink(&a.handle, &dub_path, 0.0, None, 1.0, Some(&err_clone)) {
                                            a.voice = Some(sink);
                                        }
                                        a.unduck_at = Some((
                                            Instant::now() + Duration::from_secs_f64(speech_dur.max(0.2)),
                                            full_bg_vol,
                                            gen_id,
                                        ));
                                    } else {
                                        a.unduck_at = Some((
                                            Instant::now() + Duration::from_secs_f64(pre_roll + speech_dur.max(0.2)),
                                            ducked_bg_vol, // temporarily carries duck_vol until cue triggers
                                            gen_id,
                                        ));
                                        a.cue_at = Some((
                                            Instant::now() + Duration::from_secs_f64(pre_roll),
                                            dub_path,
                                            gen_id,
                                        ));
                                    }
                                } else if let Some(vid_path) = video_orig_fallback {
                                    if let Some(sink) = open_file_or_ffmpeg_sink(
                                        &a.handle,
                                        &vid_path,
                                        play_from,
                                        Some(stop_after),
                                        1.0,
                                        Some(&err_clone),
                                    ) {
                                        a.voice = Some(sink);
                                    }
                                }
                            }
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(a) = at.as_mut() {
                            a.tick(&err_clone);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });

        Self {
            audio_tx: tx,
            play_gen: Arc::new(AtomicU64::new(0)),
            frame: Arc::new(Mutex::new(None)),
            clock: Arc::new(Mutex::new(PlaybackClock::default())),
            vid_child: Arc::new(Mutex::new(None)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            last_error,
        }
    }

    pub fn stop(&self) {
        self.play_gen.fetch_add(1, Ordering::SeqCst);
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = self.audio_tx.send(AudioCmd::Stop);
        if let Ok(mut g) = self.vid_child.lock() {
            if let Some(mut c) = g.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        if let Ok(mut ck) = self.clock.lock() {
            ck.playing = false;
        }
    }

    pub fn seek_frame(&self, video_path: PathBuf, sec: f64, target: PlayTarget, ctx: egui::Context) {
        let gid = self.play_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = self.audio_tx.send(AudioCmd::Stop);
        if let Ok(mut g) = self.vid_child.lock() {
            if let Some(mut c) = g.take() {
                let _ = c.kill();
            }
        }
        if let Ok(mut ck) = self.clock.lock() {
            ck.playing = false;
            ck.start_sec = sec;
            ck.elapsed = 0.0;
            ck.target = target;
        }
        let play_gen = self.play_gen.clone();
        let frame_arc = self.frame.clone();
        std::thread::spawn(move || {
            if !video_path.is_file() {
                return;
            }
            let ff = find_ffmpeg();
            let vf = format!(
                "scale={VID_W}:{VID_H}:force_original_aspect_ratio=decrease,pad={VID_W}:{VID_H}:(ow-iw)/2:(oh-ih)/2:black"
            );
            let mut cmd = Command::new(ff);
            cmd.args(["-hide_banner", "-loglevel", "error", "-ss", &format!("{sec:.3}"), "-i"])
                .arg(&video_path)
                .args(["-frames:v", "1", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let Ok(out) = cmd.output() else { return };
            if play_gen.load(Ordering::SeqCst) != gid || out.stdout.len() < FRAME_BYTES {
                return;
            }
            let img = egui::ColorImage::from_rgba_unmultiplied([VID_W, VID_H], &out.stdout[..FRAME_BYTES]);
            if let Ok(mut f) = frame_arc.lock() {
                *f = Some(img);
            }
            ctx.request_repaint();
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn play_video_with_audio(
        &self,
        video_path: Option<PathBuf>,
        dub_audio: Option<PathBuf>,
        bg_audio: Option<PathBuf>,
        play_from: f64,
        pre_roll: f64,
        speech_dur: f64,
        duration: Option<f64>,
        bg_gain: f32,
        duck_db: f32,
        label: String,
        target: PlayTarget,
        ctx: egui::Context,
    ) {
        self.stop();
        let gid = self.play_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop_flag.store(false, Ordering::SeqCst);

        let full_bg_vol = bg_gain.clamp(0.0, 1.0);
        let ducked_bg_vol = (bg_gain * 10.0_f32.powf(duck_db / 20.0)).clamp(0.0, 1.0);
        let dur_val = duration.unwrap_or(0.0);

        if let Ok(mut ck) = self.clock.lock() {
            ck.playing = true;
            ck.start_sec = play_from;
            ck.stop_at = if dur_val > 0.0 { play_from + dur_val } else { f64::INFINITY };
            ck.elapsed = 0.0;
            ck.label = label;
            ck.target = target;
        }

        if dub_audio.is_some() || bg_audio.is_some() || video_path.is_some() {
            // If `dub_audio` is None and `bg_audio` is None -> fallback to video's own track
            let (eff_dub, eff_bg, eff_vid) = if dub_audio.is_some() {
                (dub_audio, bg_audio, None)
            } else if bg_audio.is_some() {
                // Stage 1 track (Vocals or Background) played directly from `play_from`
                let track = bg_audio.clone().unwrap();
                let _ = self.audio_tx.send(AudioCmd::PlayTrack {
                    path: track,
                    start_sec: play_from,
                    volume: 1.0,
                    gen_id: gid,
                });
                (None, None, None)
            } else {
                (None, None, video_path.clone())
            };
            if eff_dub.is_some() || eff_vid.is_some() {
                let _ = self.audio_tx.send(AudioCmd::PlaySegment {
                    dub_audio: eff_dub,
                    bg_audio: eff_bg,
                    video_orig_fallback: eff_vid,
                    play_from,
                    pre_roll,
                    speech_dur,
                    stop_after: dur_val.max(0.25),
                    full_bg_vol,
                    ducked_bg_vol,
                    gen_id: gid,
                });
            }
        }

        let Some(vpath) = video_path.filter(|p| p.is_file()) else {
            return;
        };

        let play_gen = self.play_gen.clone();
        let stop_flag = self.stop_flag.clone();
        let frame_arc = self.frame.clone();
        let clock_arc = self.clock.clone();
        let vid_child_arc = self.vid_child.clone();
        let audio_tx = self.audio_tx.clone();

        std::thread::spawn(move || {
            let ff = find_ffmpeg();
            let fps = 24.0_f64;
            let vf = format!(
                "scale={VID_W}:{VID_H}:force_original_aspect_ratio=decrease,pad={VID_W}:{VID_H}:(ow-iw)/2:(oh-ih)/2:black,fps=24"
            );
            let mut cmd = Command::new(ff);
            cmd.args(["-hide_banner", "-loglevel", "error", "-ss", &format!("{play_from:.3}")]);
            if let Some(d) = duration {
                cmd.args(["-t", &format!("{d:.3}")]);
            }
            cmd.args(["-i"])
                .arg(&vpath)
                .args(["-an", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let Ok(mut child) = cmd.spawn() else {
                let _ = audio_tx.send(AudioCmd::Stop);
                if let Ok(mut ck) = clock_arc.lock() {
                    ck.playing = false;
                }
                ctx.request_repaint();
                return;
            };
            let Some(mut stdout) = child.stdout.take() else {
                let _ = audio_tx.send(AudioCmd::Stop);
                if let Ok(mut ck) = clock_arc.lock() {
                    ck.playing = false;
                }
                ctx.request_repaint();
                return;
            };
            if let Ok(mut vc) = vid_child_arc.lock() {
                *vc = Some(child);
            }

            let started = Instant::now();
            let mut buf = vec![0u8; FRAME_BYTES];
            let mut idx = 0u64;
            while !stop_flag.load(Ordering::SeqCst) && play_gen.load(Ordering::SeqCst) == gid {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let target_t = Duration::from_secs_f64(idx as f64 / fps);
                let now_t = started.elapsed();
                if target_t > now_t {
                    std::thread::sleep(target_t - now_t);
                }
                if stop_flag.load(Ordering::SeqCst) || play_gen.load(Ordering::SeqCst) != gid {
                    break;
                }
                let img = egui::ColorImage::from_rgba_unmultiplied([VID_W, VID_H], &buf);
                if let Ok(mut f) = frame_arc.lock() {
                    *f = Some(img);
                }
                if let Ok(mut ck) = clock_arc.lock() {
                    ck.elapsed = started.elapsed().as_secs_f64();
                }
                ctx.request_repaint();
                idx += 1;
            }
            if play_gen.load(Ordering::SeqCst) == gid {
                let _ = audio_tx.send(AudioCmd::Stop);
                if let Ok(mut ck) = clock_arc.lock() {
                    ck.playing = false;
                }
                ctx.request_repaint();
            }
            if let Ok(mut vc) = vid_child_arc.lock() {
                if let Some(mut c) = vc.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        });
    }

    pub fn play_audio_only(
        &self,
        path: PathBuf,
        start_sec: f64,
        total_dur: Option<f64>,
        label: String,
        target: PlayTarget,
        ctx: egui::Context,
    ) {
        self.stop();
        let gid = self.play_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop_flag.store(false, Ordering::SeqCst);
        let end_sec = total_dur.unwrap_or(f64::INFINITY);
        if let Ok(mut ck) = self.clock.lock() {
            ck.playing = true;
            ck.start_sec = start_sec;
            ck.stop_at = end_sec;
            ck.elapsed = 0.0;
            ck.label = label;
            ck.target = target;
        }
        let _ = self.audio_tx.send(AudioCmd::PlayTrack { path, start_sec, volume: 1.0, gen_id: gid });

        let play_gen = self.play_gen.clone();
        let stop_flag = self.stop_flag.clone();
        let clock_arc = self.clock.clone();
        let audio_tx = self.audio_tx.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            while !stop_flag.load(Ordering::SeqCst) && play_gen.load(Ordering::SeqCst) == gid {
                std::thread::sleep(Duration::from_millis(50));
                if stop_flag.load(Ordering::SeqCst) || play_gen.load(Ordering::SeqCst) != gid {
                    break;
                }
                let el = started.elapsed().as_secs_f64();
                if start_sec + el >= end_sec {
                    let _ = audio_tx.send(AudioCmd::Stop);
                    if let Ok(mut ck) = clock_arc.lock() {
                        ck.elapsed = (end_sec - start_sec).max(0.0);
                        ck.playing = false;
                    }
                    ctx.request_repaint();
                    break;
                }
                if let Ok(mut ck) = clock_arc.lock() {
                    ck.elapsed = el;
                }
                ctx.request_repaint();
            }
        });
    }
}

/// Streaming real-time `i16` stereo 44.1 kHz PCM source backed by an FFmpeg child stdout pipe.
/// Starts playing immediately in milliseconds regardless of movie duration and kills FFmpeg on Drop.
struct FfmpegPcmSource {
    child: Child,
    stdout: BufReader<ChildStdout>,
    buf: Vec<i16>,
    pos: usize,
    bytes_buf: [u8; 4096],
    rem_byte: Option<u8>,
}

impl FfmpegPcmSource {
    fn spawn(path: &Path, start_sec: f64, duration: Option<f64>) -> Result<Self, String> {
        let ff = find_ffmpeg();
        let mut cmd = Command::new(&ff);
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        if start_sec > 0.01 {
            cmd.args(["-ss", &format!("{start_sec:.3}")]);
        }
        if let Some(d) = duration {
            cmd.args(["-t", &format!("{d:.3}")]);
        }
        cmd.args(["-i"])
            .arg(path)
            .args(["-vn", "-ac", "2", "-ar", "44100", "-f", "s16le", "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("ffmpeg spawn ({}): {e}", ff.display()))?;
        let stdout = child.stdout.take().ok_or_else(|| "ffmpeg stdout unavailable".to_owned())?;
        Ok(Self {
            child,
            stdout: BufReader::new(stdout),
            buf: Vec::with_capacity(2048),
            pos: 0,
            bytes_buf: [0u8; 4096],
            rem_byte: None,
        })
    }
}

impl Iterator for FfmpegPcmSource {
    type Item = i16;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos < self.buf.len() {
            let s = self.buf[self.pos];
            self.pos += 1;
            return Some(s);
        }
        loop {
            let n = self.stdout.read(&mut self.bytes_buf).ok()?;
            if n == 0 {
                return None;
            }
            self.buf.clear();
            self.pos = 0;
            let mut idx = 0usize;
            if let Some(prev) = self.rem_byte.take() {
                self.buf.push(i16::from_le_bytes([prev, self.bytes_buf[0]]));
                idx = 1;
            }
            while idx + 1 < n {
                self.buf.push(i16::from_le_bytes([self.bytes_buf[idx], self.bytes_buf[idx + 1]]));
                idx += 2;
            }
            if idx < n {
                self.rem_byte = Some(self.bytes_buf[idx]);
            }
            if !self.buf.is_empty() {
                let s = self.buf[0];
                self.pos = 1;
                return Some(s);
            }
        }
    }
}

impl Source for FfmpegPcmSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        2
    }

    fn sample_rate(&self) -> u32 {
        44100
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

impl Drop for FfmpegPcmSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn open_file_or_ffmpeg_sink(
    handle: &OutputStreamHandle,
    path: &Path,
    start_sec: f64,
    duration: Option<f64>,
    volume: f32,
    err_slot: Option<&Arc<Mutex<Option<String>>>>,
) -> Option<Sink> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let is_plain_audio = matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg");
    let small_file = std::fs::metadata(path).map(|m| m.len() <= 8_000_000).unwrap_or(false);

    if is_plain_audio && small_file && duration.is_none() && start_sec <= 0.01 {
        if let Ok(file) = File::open(path) {
            if let Ok(dec) = Decoder::new(BufReader::new(file)) {
                if let Ok(sink) = Sink::try_new(handle) {
                    sink.set_volume(volume);
                    sink.append(dec);
                    return Some(sink);
                }
            }
        }
    }

    // Stream raw s16le PCM directly from FFmpeg (zero full-file buffering, works for 90+ min movies & seeks)
    match FfmpegPcmSource::spawn(path, start_sec, duration) {
        Ok(src) => match Sink::try_new(handle) {
            Ok(sink) => {
                sink.set_volume(volume);
                sink.append(src);
                Some(sink)
            }
            Err(e) => {
                if let Some(es) = err_slot {
                    if let Ok(mut g) = es.lock() {
                        *g = Some(format!("Audio sink failed: {e}"));
                    }
                }
                None
            }
        },
        Err(e) => {
            if let Some(es) = err_slot {
                if let Ok(mut g) = es.lock() {
                    *g = Some(e);
                }
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_ffmpeg_resolves_real_binary() {
        let ff = find_ffmpeg();
        assert!(ff.is_file(), "expected ffmpeg executable on disk, got {}", ff.display());
        let fp = find_ffprobe();
        assert!(fp.is_file(), "expected ffprobe executable on disk, got {}", fp.display());

        let sample = root().join("dub_output").join("fit_demo").join("fitdemo.mkv");
        if sample.is_file() {
            assert!(probe_duration(&sample) > 1.0, "expected positive duration for fitdemo.mkv");
        }
    }

    #[test]
    fn streaming_pcm_source_decodes_real_audio() {
        let sample = root().join("dub_output").join("fit_demo").join("fitdemo.mkv");
        let target = if sample.is_file() {
            sample
        } else {
            // Generate a tiny temp WAV via ffmpeg if fitdemo.mkv is absent
            let tmp = std::env::temp_dir().join("audio8_pcm_test.wav");
            let status = Command::new(find_ffmpeg())
                .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", "-ar", "44100", "-ac", "2"])
                .arg(&tmp)
                .status()
                .expect("ffmpeg sine test wav");
            assert!(status.success());
            tmp
        };
        let mut src = FfmpegPcmSource::spawn(&target, 0.2, Some(0.5)).expect("spawn FfmpegPcmSource");
        let samples: Vec<i16> = (&mut src).take(4096).collect();
        assert_eq!(samples.len(), 4096, "expected 4096 streamed s16le samples");
        assert!(samples.iter().any(|&s| s != 0), "expected non-silent decoded PCM samples");
    }
}
