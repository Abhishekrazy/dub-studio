//! Python engine sidecar launcher and JSON-line event bridge.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Places worth looking at, most specific first.
fn candidates() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("AUDIO8_ROOT") {
        if !v.is_empty() {
            out.push(PathBuf::from(v));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(d) = dir.clone() {
                out.push(d.clone());
                dir = d.parent().map(|p| p.to_path_buf());
            }
        }
    }
    #[cfg(windows)]
    out.push(PathBuf::from(r"J:\Audio8-TTS"));
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        out.push(PathBuf::from(home).join("Audio8-TTS"));
    }
    out
}

/// The data root: the folder holding `.venv`, `hf-cache`, `ffmpeg` and the
/// project/output folders. The engine code itself lives under `engine/`.
pub fn root() -> PathBuf {
    let dirs = candidates();
    for c in &dirs {
        if c.join(".venv").is_dir() || c.join("engine.py").is_file() {
            return c.clone();
        }
    }
    // a fresh checkout may have no venv yet: accept the folder holding the engine
    for c in &dirs {
        if c.join("engine").join("engine.py").is_file() {
            return c.clone();
        }
    }
    if cfg!(windows) {
        PathBuf::from(r"J:\Audio8-TTS")
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }
}

/// Where the Python engine lives.
///
/// `AUDIO8_ENGINE` wins if set. Otherwise try, for every candidate root:
/// `engine/engine.py` (repo / install layout), `rust-app/engine/engine.py`
/// (a checkout sitting inside the data root) and `engine.py` (flat install),
/// then one level of subdirectories, so a clone named anything works.
pub fn engine_script() -> PathBuf {
    if let Ok(v) = std::env::var("AUDIO8_ENGINE") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let dirs = candidates();
    for c in &dirs {
        for rel in ["engine/engine.py", "rust-app/engine/engine.py", "engine.py"] {
            let p = c.join(rel);
            if p.is_file() {
                return p;
            }
        }
    }
    for c in &dirs {
        if let Ok(entries) = std::fs::read_dir(c) {
            let mut subdirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            subdirs.sort();
            for sub in subdirs {
                let p = sub.join("engine").join("engine.py");
                if p.is_file() {
                    return p;
                }
            }
        }
    }
    root().join("engine").join("engine.py")
}

pub fn python(base: &Path) -> (PathBuf, Option<PathBuf>) {
    let venv = base.join(".venv");
    let py_root = base.join("python");
    if let Ok(entries) = std::fs::read_dir(&py_root) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        dirs.sort();
        for dir in dirs {
            let exe = if cfg!(windows) { dir.join("python.exe") } else { dir.join("python3") };
            if exe.exists() {
                let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
                return (resolved, Some(venv));
            }
        }
    }

    let cfg = venv.join("pyvenv.cfg");
    if let Ok(text) = std::fs::read_to_string(&cfg) {
        for line in text.lines() {
            if let Some(rest) = line.trim().strip_prefix("home") {
                if let Some(val) = rest.trim_start().strip_prefix('=') {
                    let home = PathBuf::from(val.trim());
                    let real_py = if cfg!(windows) { home.join("python.exe") } else { home.join("python3") };
                    if real_py.exists() {
                        let resolved = std::fs::canonicalize(&real_py).unwrap_or(real_py);
                        return (resolved, Some(venv));
                    }
                }
            }
        }
    }

    for p in [
        venv.join("Scripts").join("python.exe"),
        venv.join("bin").join("python3"),
        venv.join("bin").join("python"),
    ] {
        if p.exists() {
            return (p, None);
        }
    }
    (PathBuf::from(if cfg!(windows) { "python" } else { "python3" }), None)
}

pub fn python_cmd(base: &Path, job: &Path) -> Command {
    let (exe, venv) = python(base);
    let mut cmd = Command::new(exe);
    cmd.arg(engine_script())
        .arg("--job")
        .arg(job)
        .current_dir(base)
        .env("HF_HOME", base.join("hf-cache"))
        .env("HF_HUB_CACHE", base.join("hf-cache").join("hub"))
        .env("AUDIO8_ROOT", base)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    if let Some(v) = venv {
        cmd.env("VIRTUAL_ENV", &v);
        let site = if cfg!(windows) {
            v.join("Lib").join("site-packages")
        } else {
            v.join("lib").join("python3.12").join("site-packages")
        };
        if site.is_dir() {
            cmd.env("PYTHONPATH", site);
        }
        let scripts = if cfg!(windows) { v.join("Scripts") } else { v.join("bin") };
        if let Ok(cur_path) = std::env::var("PATH") {
            let sep = if cfg!(windows) { ";" } else { ":" };
            cmd.env("PATH", format!("{}{sep}{cur_path}", scripts.display()));
        }
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

#[derive(Debug, Clone)]
pub enum EngineMsg {
    Event(Value),
    Log(String),
    Exit,
}

#[derive(Default, Clone)]
pub struct EngineHandle {
    child: Arc<Mutex<Option<Child>>>,
    stats: Arc<Mutex<Option<Child>>>,
}

impl EngineHandle {
    pub fn start(&self, spec: Value, tx: Sender<EngineMsg>, ctx: egui::Context) -> Result<(), String> {
        self.cancel();
        let base = root();
        let job = base.join("job.json");
        std::fs::write(&job, serde_json::to_vec_pretty(&spec).map_err(|e| e.to_string())?)
            .map_err(|e| format!("cannot write job.json: {e}"))?;

        let mut cmd = python_cmd(&base, &job);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| format!("cannot start engine: {e}"))?;
        let stdout = child.stdout.take().ok_or("engine has no stdout")?;
        let stderr = child.stderr.take();

        if let Some(err) = stderr {
            let tx2 = tx.clone();
            let ctx2 = ctx.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(err).lines().flatten() {
                    let _ = tx2.send(EngineMsg::Log(line));
                    ctx2.request_repaint();
                }
            });
        }

        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().flatten() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(v) => {
                        let _ = tx.send(EngineMsg::Event(v));
                    }
                    Err(_) => {
                        let _ = tx.send(EngineMsg::Log(trimmed.to_owned()));
                    }
                }
                ctx.request_repaint();
            }
            let _ = tx.send(EngineMsg::Exit);
            ctx.request_repaint();
        });

        if let Ok(mut g) = self.child.lock() {
            *g = Some(child);
        }
        Ok(())
    }

    pub fn cancel(&self) {
        if let Ok(mut g) = self.child.lock() {
            if let Some(mut c) = g.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }

    pub fn start_stats(&self, interval: f64, tx: Sender<EngineMsg>, ctx: egui::Context) {
        if let Ok(g) = self.stats.lock() {
            if g.is_some() {
                return;
            }
        }
        let base = root();
        let job = base.join("stats.json");
        let spec = serde_json::json!({ "op": "stats_loop", "interval": interval });
        if std::fs::write(&job, serde_json::to_vec(&spec).unwrap_or_default()).is_err() {
            return;
        }
        let mut cmd = python_cmd(&base, &job);
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());
        let Ok(mut child) = cmd.spawn() else {
            return;
        };
        let Some(stdout) = child.stdout.take() else {
            return;
        };
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().flatten() {
                if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                    let _ = tx.send(EngineMsg::Event(v));
                    ctx.request_repaint();
                }
            }
        });
        if let Ok(mut g) = self.stats.lock() {
            *g = Some(child);
        }
    }

    pub fn shutdown(&self) {
        self.cancel();
        if let Ok(mut g) = self.stats.lock() {
            if let Some(mut c) = g.take() {
                let _ = c.kill();
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SegmentLine {
    pub id: Value,
    #[serde(default)]
    pub time: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub speaker: String,
    #[serde(default)]
    pub src: String,
    #[serde(default)]
    pub hindi: String,
    #[serde(default)]
    pub english: String,
    #[serde(default)]
    pub src_audio: String,
    #[serde(default)]
    pub dub_audio: String,
    #[serde(default)]
    pub gen_dur: f64,
    #[serde(default = "default_one")]
    pub speed: f64,
    #[serde(default)]
    pub reviewed: bool,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub voice_sim: f64,
    #[serde(default)]
    pub pitch_shift: f64,
    #[serde(default)]
    pub style_prompt: String,
    #[serde(default)]
    pub listener_gender: String,
}

fn default_one() -> f64 {
    1.0
}

impl SegmentLine {
    pub fn id_str(&self) -> String {
        match &self.id {
            Value::Number(n) => n.to_string(),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DeletedLine {
    pub id: Value,
    #[serde(default)]
    pub time: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub speaker: String,
    #[serde(default)]
    pub src: String,
    #[serde(default)]
    pub hindi: String,
    #[serde(default)]
    pub english: String,
}

impl DeletedLine {
    pub fn id_str(&self) -> String {
        match &self.id {
            Value::Number(n) => n.to_string(),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SpeakerInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub gender: String,
    #[serde(default)]
    pub voice_profile: String,
    #[serde(default)]
    pub reference: String,
    #[serde(default)]
    pub segments: usize,
    /// JPEG of the speaker's face, found by the face pass or captured by hand.
    #[serde(default)]
    pub avatar: String,
    /// Face group id (e.g. "G2") the avatar came from, if any.
    #[serde(default)]
    pub avatar_group: String,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct VoiceProfile {
    pub name: String,
    #[serde(default)]
    pub gender: String,
    pub file: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ProjectEntry {
    pub id: String,
    #[serde(default)]
    pub lines: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelEntry {
    #[serde(alias = "label")]
    pub name: String,
    #[serde(default)]
    pub size_gb: f64,
    #[serde(default)]
    pub present: bool,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryKind {
    Missing,
    Short,
    Overrun,
    Ok,
}

pub struct DeliveryInfo {
    pub kind: DeliveryKind,
    pub label: String,
    pub slot: f64,
    pub dub: f64,
    pub suggest_speed: f64,
}

pub fn delivery_info(seg: &SegmentLine) -> DeliveryInfo {
    let slot = (seg.end - seg.start).max(0.05);
    let dub = seg.gen_dur;
    let suggest = if dub > 0.1 && slot > 0.2 {
        (dub / slot).clamp(0.65, 1.5)
    } else {
        seg.speed.max(0.55)
    };
    if seg.dub_audio.is_empty() || dub <= 0.01 {
        return DeliveryInfo {
            kind: DeliveryKind::Missing,
            label: "Not dubbed".to_owned(),
            slot,
            dub: 0.0,
            suggest_speed: suggest,
        };
    }
    let gap = slot - dub;
    let ratio = dub / slot;
    if gap > 0.30 && ratio < 0.80 {
        DeliveryInfo {
            kind: DeliveryKind::Short,
            label: format!("Ends {:.2}s early (lip gap)", gap),
            slot,
            dub,
            suggest_speed: suggest,
        }
    } else if ratio > 1.12 || gap < -0.25 {
        DeliveryInfo {
            kind: DeliveryKind::Overrun,
            label: format!("Overruns +{:.2}s ({:.2}x)", -gap, ratio),
            slot,
            dub,
            suggest_speed: suggest,
        }
    } else {
        DeliveryInfo {
            kind: DeliveryKind::Ok,
            label: format!("Good fit ({:.2}x)", ratio),
            slot,
            dub,
            suggest_speed: suggest,
        }
    }
}

pub fn speaker_label(code: &str, info_map: &BTreeMap<String, SpeakerInfo>) -> String {
    let info = info_map.get(code);
    let base = match info {
        Some(i) if !i.name.trim().is_empty() => format!("{} ({})", i.name.trim(), code),
        _ => if code.is_empty() { "S1".to_owned() } else { code.to_owned() },
    };
    match info {
        Some(i) if !i.gender.is_empty() && i.gender != "unknown" => format!("{base} · {}", i.gender),
        _ => base,
    }
}

pub fn compute_done_stages(
    stages_done: &HashSet<String>,
    lines: &[SegmentLine],
) -> [bool; 7] {
    [
        stages_done.contains("probe") && stages_done.contains("separate"),
        stages_done.contains("extract"),
        stages_done.contains("diarize") && stages_done.contains("refs"),
        stages_done.contains("translate"),
        lines.iter().any(|l| !l.dub_audio.is_empty()),
        !lines.is_empty() && lines.iter().all(|l| l.reviewed),
        stages_done.contains("mux"),
    ]
}
