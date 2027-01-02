//! Complete 7-stage Dub Studio native egui interface.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};

use egui::text::{CCursor, CCursorRange};
use egui::{
    Align, Color32, CornerRadius, Id, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke,
    TextEdit, TextureHandle, Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::{
    DeletedLine, DeliveryKind, EngineHandle, EngineMsg, ModelEntry, ProjectEntry, SegmentLine,
    SpeakerInfo, VoiceProfile, compute_done_stages, delivery_info, engine_script, root,
    speaker_label,
};
use crate::media::{MediaEngine, PlayTarget, VID_H, VID_W, probe_duration};
use crate::theme::{ThemeChoice, Tokens, apply_theme, bold_font, set_native_titlebar_dark, setup_fonts};
use crate::translit::{convert_word_at_cursor, latin_word_at_cursor, to_devanagari_text, to_devanagari_word};

#[derive(Clone, Copy, PartialEq, Eq)]
enum MonMode {
    Dub,
    Orig,
    FinalMix,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FilterMode {
    All,
    Short,
    Overrun,
    Ok,
    Unreviewed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage1Track {
    Orig,
    Vocals,
    Bg,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct UiPrefs {
    theme: ThemeChoice,
    last_project: String,
    step: usize,
    language: String,
    hindi_style: String,
    voice_engine: String,
    quillpad: bool,
    s1_with_video: bool,
    preview_bg: bool,
    preview_ctx: bool,
    s2_asr_model: String,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::Dark,
            last_project: String::new(),
            step: 1,
            language: "auto".to_owned(),
            hindi_style: "everyday".to_owned(),
            // VoxCPM2 is the default voice engine when its isolated env is installed;
            // otherwise keep XTTS-v2 so the app never points at a missing engine.
            voice_engine: if root().join(".venv-voxcpm").is_dir()
                && root().join("voxcpm-cache").join("hub").join("models--openbmb--VoxCPM2").is_dir()
            {
                "voxcpm".to_owned()
            } else {
                "xtts".to_owned()
            },
            quillpad: true,
            s1_with_video: true,
            preview_bg: true,
            preview_ctx: false,
            s2_asr_model: "openai/whisper-large-v3".to_owned(),
        }
    }
}

fn prefs_path() -> PathBuf {
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("Dub Studio").join("prefs.json");
        }
    }
    root().join(".dub_ui_prefs.json")
}

fn load_prefs() -> UiPrefs {
    let p = prefs_path();
    std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub struct DubStudioApp {
    engine: EngineHandle,
    media: MediaEngine,
    tx: Sender<EngineMsg>,
    rx: Receiver<EngineMsg>,

    theme: ThemeChoice,
    preferred_project: String,
    quillpad: bool,
    quillpad_skip: Option<String>,
    qp_active_id: Option<Id>,
    qp_preview_word: Option<String>,

    // Workbench state
    projects: Vec<ProjectEntry>,
    project: String,
    step: usize,
    lines: Vec<SegmentLine>,
    deleted_lines: Vec<DeletedLine>,
    show_deleted: bool,
    speakers: Vec<String>,
    speakers_info: BTreeMap<String, SpeakerInfo>,
    voices: Vec<VoiceProfile>,
    stages_done: HashSet<String>,

    // Config & media paths
    language: String,
    hindi_style: String,
    voice_engine: String,
    bg_gain: f64,
    duck_db: f64,
    video: String,
    dub_video: String,
    source_audio: String,
    vocals_audio: String,
    bg_audio: String,
    dub_mix: String,

    // Selection & UI inputs
    selected_id: Option<String>,
    selected_speaker: String,
    spk_search: String,
    spk_merge_into: String,
    grp_merge_from: String,
    grp_merge_into: String,
    spk_filter_lines: bool,
    s3_tab: u8,
    merge_search: String,
    spk_merge_armed: bool,
    show_add_spk: bool,
    new_spk_name: String,
    new_spk_gen: String,
    new_spk_vp: String,
    s2_asr_model: String,
    s2_new_s: f64,
    s2_new_e: f64,
    s2_new_t: String,
    filter: FilterMode,

    // Inspector editable buffers
    insp_start: f64,
    insp_end: f64,
    insp_speed: f64,
    insp_speaker: String,
    insp_src: String,
    insp_roman: String,
    insp_hi: String,

    // Monitor & Stage 1 track preview
    mon_mode: MonMode,
    preview_bg: bool,
    preview_ctx: bool,
    s1_track: Stage1Track,
    s1_with_video: bool,
    s1_seek: f64,
    s1_dur: f64,

    // Modals & telemetry
    show_batch: bool,
    show_auto_dub: bool,
    auto_retranslate: bool,
    show_settings: bool,
    show_logs: bool,
    batch_path: String,
    batch_list: Vec<(String, String)>,
    batch_logs: Vec<String>,
    batch_stage: String,
    batch_pct: f32,
    batch_running: bool,
    models: Vec<ModelEntry>,
    logs: Vec<String>,
    last_error: String,
    last_error_warning: bool,
    error_copied: bool,
    busy: bool,
    active_stage: Option<String>,
    stage_activity: Vec<String>,
    pill_text: String,
    prog_pct: f32,
    stats_cpu: f64,
    stats_ram_gb: f64,
    stats_gpu: String,
    saved_flash: Option<(String, std::time::Instant)>,

    // Textures
    video_tex: Option<TextureHandle>,
    blur_tex: Option<TextureHandle>,
    blur_slot: std::sync::Arc<std::sync::Mutex<Option<egui::ColorImage>>>,
    blur_requested_at: Option<std::time::Instant>,
    blur_modal_open: bool,
    pending_reload: bool,
    confirm_delete_project: bool,
}

impl DubStudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        setup_fonts(&cc.egui_ctx);
        let prefs = load_prefs();
        let theme = prefs.theme;
        apply_theme(&cc.egui_ctx, theme);
        set_native_titlebar_dark(theme.is_dark());

        let (tx, rx) = mpsc::channel();
        let engine = EngineHandle::default();
        let media = MediaEngine::new();

        let base = root();
        let mut logs = Vec::new();
        if !engine_script().is_file() {
            logs.push(format!("Engine not found in {}. Set AUDIO8_ROOT.", base.display()));
        } else {
            engine.start_stats(2.0, tx.clone(), cc.egui_ctx.clone());
            let _ = engine.start(json!({ "op": "episodes" }), tx.clone(), cc.egui_ctx.clone());
        }

        Self {
            engine,
            media,
            tx,
            rx,
            theme,
            preferred_project: prefs.last_project,
            quillpad: prefs.quillpad,
            quillpad_skip: None,
            qp_active_id: None,
            qp_preview_word: None,
            projects: Vec::new(),
            project: String::new(),
            step: prefs.step.clamp(1, 7),
            lines: Vec::new(),
            deleted_lines: Vec::new(),
            show_deleted: false,
            speakers: Vec::new(),
            speakers_info: BTreeMap::new(),
            voices: Vec::new(),
            stages_done: HashSet::new(),
            language: prefs.language,
            hindi_style: prefs.hindi_style,
            voice_engine: prefs.voice_engine,
            bg_gain: 1.0,
            duck_db: 0.0,
            video: String::new(),
            dub_video: String::new(),
            source_audio: String::new(),
            vocals_audio: String::new(),
            bg_audio: String::new(),
            dub_mix: String::new(),
            selected_id: None,
            selected_speaker: String::new(),
            spk_search: String::new(),
            spk_merge_into: String::new(),
            grp_merge_from: String::new(),
            grp_merge_into: String::new(),
            spk_filter_lines: false,
            s3_tab: 0,
            merge_search: String::new(),
            spk_merge_armed: false,
            show_add_spk: false,
            new_spk_name: String::new(),
            new_spk_gen: "unknown".to_owned(),
            new_spk_vp: String::new(),
            s2_asr_model: prefs.s2_asr_model,
            s2_new_s: 0.0,
            s2_new_e: 3.0,
            s2_new_t: String::new(),
            filter: FilterMode::All,
            insp_start: 0.0,
            insp_end: 0.0,
            insp_speed: 1.0,
            insp_speaker: "S1".to_owned(),
            insp_src: String::new(),
            insp_roman: String::new(),
            insp_hi: String::new(),
            mon_mode: MonMode::Dub,
            preview_bg: prefs.preview_bg,
            preview_ctx: prefs.preview_ctx,
            s1_track: Stage1Track::Vocals,
            s1_with_video: prefs.s1_with_video,
            s1_seek: 0.0,
            s1_dur: 0.0,
            show_batch: false,
            show_auto_dub: false,
            auto_retranslate: false,
            show_settings: false,
            show_logs: false,
            batch_path: String::new(),
            batch_list: Vec::new(),
            batch_logs: Vec::new(),
            batch_stage: "Idle".to_owned(),
            batch_pct: 0.0,
            batch_running: false,
            models: Vec::new(),
            logs,
            last_error: String::new(),
            last_error_warning: false,
            error_copied: false,
            busy: false,
            active_stage: None,
            stage_activity: Vec::new(),
            pill_text: "Idle".to_owned(),
            prog_pct: 0.0,
            stats_cpu: 0.0,
            stats_ram_gb: 0.0,
            stats_gpu: String::new(),
            saved_flash: None,
            video_tex: None,
            blur_tex: None,
            blur_slot: std::sync::Arc::new(std::sync::Mutex::new(None)),
            blur_requested_at: None,
            blur_modal_open: false,
            pending_reload: false,
            confirm_delete_project: false,
        }
    }

    fn save_prefs(&self) {
        let p = prefs_path();
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let prefs = UiPrefs {
            theme: self.theme,
            last_project: if !self.project.is_empty() { self.project.clone() } else { self.preferred_project.clone() },
            step: self.step,
            language: self.language.clone(),
            hindi_style: self.hindi_style.clone(),
            voice_engine: self.voice_engine.clone(),
            quillpad: self.quillpad,
            s1_with_video: self.s1_with_video,
            preview_bg: self.preview_bg,
            preview_ctx: self.preview_ctx,
            s2_asr_model: self.s2_asr_model.clone(),
        };
        if let Ok(data) = serde_json::to_vec_pretty(&prefs) {
            let _ = std::fs::write(p, data);
        }
    }

    fn run_op(&mut self, spec: Value, ctx: &egui::Context) {
        // A new operation replaces any previous banner; new errors/warnings repopulate it.
        self.last_error.clear();
        self.last_error_warning = false;
        self.error_copied = false;
        if let Err(e) = self.engine.start(spec, self.tx.clone(), ctx.clone()) {
            self.busy = false;
            self.pill_text = "Error".to_owned();
            self.last_error = format!("Engine start error: {e}");
            self.last_error_warning = false;
            self.logs.push(format!("Engine start error: {e}"));
        }
    }

    fn start_auto_dub(&mut self, ctx: &egui::Context, review_first: bool) {
        if self.project.is_empty() {
            self.pill_text = "Open a project first".to_owned();
            return;
        }
        self.busy = true;
        self.prog_pct = 0.0;
        self.active_stage = Some("auto_dub".to_owned());
        self.stage_activity.clear();
        self.stage_activity.push(if review_first {
            "Auto-Dub: preparing translations for review...".to_owned()
        } else {
            "Auto-Dub starting...".to_owned()
        });
        self.pill_text = if review_first { "Preparing translations..." } else { "Auto-Dub running..." }.to_owned();
        self.run_op(
            json!({
                "op": "auto_dub",
                "project": self.project.clone(),
                "retranslate_all": self.auto_retranslate,
                "stop_before_render": review_first
            }),
            ctx,
        );
    }

    fn record_progress(&mut self, msg: &str, pct: Option<f64>) {
        if let Some(p) = pct {
            self.prog_pct = (p as f32).clamp(0.0, 100.0);
        }
        let clean = msg.trim();
        if clean.is_empty() {
            return;
        }
        // Replace trailing ticking step (same prefix before digit) so stage card stays crisp.
        let head = clean.split(|c: char| c.is_ascii_digit()).next().unwrap_or(clean).trim();
        if !head.is_empty() {
            if let Some(last) = self.stage_activity.last_mut() {
                let last_head = last.split(|c: char| c.is_ascii_digit()).next().unwrap_or(last).trim();
                if last_head == head {
                    *last = clean.to_owned();
                    return;
                }
            }
        }
        if self.stage_activity.last().map(|s| s.as_str()) != Some(clean) {
            self.stage_activity.push(clean.to_owned());
            if self.stage_activity.len() > 5 {
                self.stage_activity.remove(0);
            }
        }
    }

    fn apply_segment_patch(seg: &mut SegmentLine, p: &Value) {
        if let Some(s) = p.get("start").and_then(|x| x.as_f64()) { seg.start = s; }
        if let Some(e) = p.get("end").and_then(|x| x.as_f64()) { seg.end = e; }
        if let Some(sp) = p.get("speaker").and_then(|x| x.as_str()) { seg.speaker = sp.to_owned(); }
        if let Some(sr) = p.get("src").or_else(|| p.get("src_text")).and_then(|x| x.as_str()) { seg.src = sr.to_owned(); }
        if let Some(en) = p.get("english").or_else(|| p.get("en_text")).and_then(|x| x.as_str()) { seg.english = en.to_owned(); }
        if let Some(hi) = p.get("hindi").or_else(|| p.get("hi_text")).and_then(|x| x.as_str()) { seg.hindi = hi.to_owned(); }
        if let Some(da) = p.get("dub_audio").and_then(|x| x.as_str()) { seg.dub_audio = da.to_owned(); }
        if let Some(gd) = p.get("gen_dur").and_then(|x| x.as_f64()) { seg.gen_dur = gd; }
        if let Some(spd) = p.get("speed").and_then(|x| x.as_f64()) { seg.speed = spd; }
        if let Some(st) = p.get("status").and_then(|x| x.as_str()) { seg.status = st.to_owned(); }
    }

    fn run_stage(&mut self, stage: &str, extra: Value, ctx: &egui::Context) {
        if self.project.is_empty() {
            self.pill_text = "Open a project first".to_owned();
            return;
        }
        self.busy = true;
        self.pending_reload = true;
        self.prog_pct = 0.0;
        self.active_stage = Some(stage.to_owned());
        self.stage_activity.clear();
        self.stage_activity.push(format!("Starting {stage}..."));
        self.pill_text = format!("Running {stage}...");
        let mut obj = serde_json::Map::new();
        obj.insert("op".into(), json!("stage"));
        obj.insert("project".into(), json!(self.project));
        obj.insert("stage".into(), json!(stage));
        if let Value::Object(m) = extra {
            for (k, v) in m {
                obj.insert(k, v);
            }
        }
        self.run_op(Value::Object(obj), ctx);
    }

    fn load_project(&mut self, pid: &str, ctx: &egui::Context) {
        if pid.is_empty() {
            return;
        }
        if pid != self.project {
            self.selected_id = None;
            self.show_deleted = false;
            self.media.stop();
        }
        self.project = pid.to_owned();
        self.preferred_project = pid.to_owned();
        self.save_prefs();
        self.pill_text = "Loading project...".to_owned();
        self.run_op(json!({ "op": "script", "project": pid }), ctx);
    }

    fn select_segment(&mut self, id: &str, seek_video: bool, ctx: &egui::Context) {
        self.selected_id = Some(id.to_owned());
        if let Some(seg) = self.lines.iter().find(|l| l.id_str() == id).cloned() {
            self.insp_start = seg.start;
            self.insp_end = seg.end;
            self.insp_speed = if seg.speed > 0.01 { seg.speed } else { 1.0 };
            self.insp_speaker = if seg.speaker.is_empty() { "S1".to_owned() } else { seg.speaker.clone() };
            self.insp_src = seg.src;
            self.insp_hi = seg.hindi;
            self.insp_roman.clear();
            if seek_video {
                let vid = self.active_monitor_video();
                if let Some(vpath) = vid {
                    self.media.seek_frame(vpath, seg.start, PlayTarget::Monitor, ctx.clone());
                }
            }
        }
    }

    fn active_monitor_video(&self) -> Option<PathBuf> {
        let s = match self.mon_mode {
            MonMode::FinalMix if !self.dub_video.is_empty() => &self.dub_video,
            _ if !self.video.is_empty() => &self.video,
            _ if !self.dub_video.is_empty() => &self.dub_video,
            _ => return None,
        };
        Some(PathBuf::from(s))
    }

    fn preview_segment(&mut self, id: &str, mode_override: Option<MonMode>, ctx: &egui::Context) {
        self.select_segment(id, false, ctx);
        let Some(seg) = self.lines.iter().find(|l| l.id_str() == id).cloned() else {
            return;
        };
        let requested = mode_override.unwrap_or(self.mon_mode);
        let use_dub = requested == MonMode::Dub && !seg.dub_audio.is_empty();
        let vid_path = match requested {
            MonMode::FinalMix if !self.dub_video.is_empty() => Some(PathBuf::from(&self.dub_video)),
            _ if !self.video.is_empty() => Some(PathBuf::from(&self.video)),
            _ if !self.dub_video.is_empty() => Some(PathBuf::from(&self.dub_video)),
            _ => None,
        };

        let start = seg.start.max(0.0);
        let end = seg.end.max(start + 0.3);
        let dub_dur = if use_dub { seg.gen_dur } else { 0.0 };
        let pre_roll = if use_dub && self.preview_ctx { start.min(1.2) } else { 0.0 };
        let post_roll = if use_dub && self.preview_ctx { 0.8 } else { 0.12 };
        let play_from = (start - pre_roll).max(0.0);
        let stop_at = end.max(start + dub_dur) + post_roll;
        let total_dur = (stop_at - play_from).max(0.4);

        let dub_path = if use_dub { Some(PathBuf::from(&seg.dub_audio)) } else { None };
        let bg_path = if use_dub && self.preview_bg && !self.bg_audio.is_empty() {
            Some(PathBuf::from(&self.bg_audio))
        } else {
            None
        };

        self.media.play_video_with_audio(
            vid_path,
            dub_path,
            bg_path,
            play_from,
            pre_roll,
            if dub_dur > 0.05 { dub_dur } else { end - start },
            Some(total_dur),
            self.bg_gain as f32,
            self.duck_db as f32,
            format!("#{}", seg.id_str()),
            PlayTarget::Monitor,
            ctx.clone(),
        );
    }

    fn poll_engine(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                EngineMsg::Log(line) => {
                    self.logs.push(line);
                    if self.logs.len() > 600 {
                        self.logs.drain(0..200);
                    }
                }
                EngineMsg::Exit => {
                    self.busy = false;
                    if self.pending_reload && !self.project.is_empty() {
                        self.pending_reload = false;
                        self.run_op(json!({ "op": "script", "project": self.project }), ctx);
                    }
                }
                EngineMsg::Event(v) => self.handle_event(v, ctx),
            }
        }
        if let Some(err) = self.media.take_error() {
            self.logs.push(format!("AUDIO: {err}"));
        }
        // Refresh uploaded video frame texture if the streaming thread produced a new one
        if let Ok(mut f) = self.media.frame.lock() {
            if let Some(img) = f.take() {
                match &mut self.video_tex {
                    Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                    None => {
                        self.video_tex = Some(ctx.load_texture("vid_preview", img, egui::TextureOptions::LINEAR));
                    }
                }
            }
        }
        if let Ok(ck) = self.media.clock.lock() {
            if ck.playing {
                if ck.target == PlayTarget::Stage1 && self.s1_dur > 0.0 {
                    self.s1_seek = (ck.start_sec + ck.elapsed).clamp(0.0, self.s1_dur);
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(33));
            }
        }
    }

    fn handle_event(&mut self, v: Value, ctx: &egui::Context) {
        let typ = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match typ {
            "stats" => {
                self.stats_cpu = v.get("cpu").and_then(|x| x.as_f64()).unwrap_or(0.0);
                self.stats_ram_gb = v
                    .get("ram_used")
                    .or_else(|| v.get("ram_gb"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0);
                let vram_u = v
                    .get("vram_used")
                    .or_else(|| v.get("vram_used_gb"))
                    .and_then(|x| x.as_f64());
                let vram_t = v
                    .get("vram_total")
                    .or_else(|| v.get("vram_total_gb"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0);
                let gpu_pct = v.get("gpu").and_then(|x| x.as_f64());
                self.stats_gpu = match (gpu_pct, vram_u) {
                    (Some(g), Some(u)) if vram_t > 0.0 => format!("· GPU {g:.0}% · VRAM {u:.1}/{vram_t:.1}G"),
                    (None, Some(u)) if vram_t > 0.0 => format!("· VRAM {u:.1}/{vram_t:.1}G"),
                    (Some(g), _) => format!("· GPU {g:.0}%"),
                    _ => String::new(),
                };
            }
            "progress" | "stage" | "line" => {
                let pct = v.get("pct").and_then(|x| x.as_f64()).or_else(|| {
                    let i = v.get("i").and_then(|x| x.as_f64())?;
                    let n = v.get("n").and_then(|x| x.as_f64())?;
                    if n > 0.0 { Some((i / n * 100.0).clamp(0.0, 100.0)) } else { None }
                });
                if let Some(p) = pct {
                    self.prog_pct = p as f32;
                    if self.batch_running {
                        self.batch_pct = p as f32;
                    }
                }
                if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                    if self.batch_running {
                        self.batch_stage = msg.to_owned();
                        self.batch_logs.push(msg.to_owned());
                        if self.batch_logs.len() > 600 {
                            self.batch_logs.remove(0);
                        }
                    }
                    self.record_progress(msg, pct);
                    if let Some(p) = pct {
                        self.pill_text = format!("{msg} ({p:.0}%)");
                    } else {
                        self.pill_text = msg.to_owned();
                    }
                }
                if let Some(sa) = v.get("source_audio").and_then(|x| x.as_str()) {
                    if !sa.is_empty() { self.source_audio = sa.to_owned(); }
                }
            }
            "segments-reset" => {
                self.lines = v
                    .get("lines")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.selected_id = self.lines.first().map(|l| l.id_str());
                if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                    self.record_progress(msg, None);
                    self.pill_text = msg.to_owned();
                }
            }
            "segment-added" => {
                if let Some(seg_v) = v.get("segment") {
                    if let Ok(seg) = serde_json::from_value::<SegmentLine>(seg_v.clone()) {
                        let lid = seg.id_str();
                        if let Some(existing) = self.lines.iter_mut().find(|l| l.id_str() == lid) {
                            *existing = seg;
                        } else {
                            self.lines.push(seg);
                        }
                        if self.selected_id.is_none() {
                            self.selected_id = Some(lid);
                        }
                    }
                }
            }
            "segment-patch" => {
                let pct = v.get("i").and_then(|i| v.get("n").map(|n| (i.as_f64(), n.as_f64()))).and_then(|(i, n)| {
                    let (i, n) = (i?, n?);
                    if n > 0.0 { Some((i / n * 100.0).clamp(0.0, 100.0)) } else { None }
                });
                if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                    self.record_progress(msg, pct);
                    self.pill_text = if let Some(p) = pct { format!("{msg} ({p:.0}%)") } else { msg.to_owned() };
                }
                if let Some(arr) = v.get("lines").and_then(|x| x.as_array()) {
                    for p in arr {
                        let pid = p.get("id").and_then(|x| x.as_str()).map(str::to_owned)
                            .or_else(|| p.get("id").and_then(|x| x.as_i64()).map(|n| n.to_string()))
                            .unwrap_or_default();
                        if let Some(seg) = self.lines.iter_mut().find(|l| l.id_str() == pid) {
                            Self::apply_segment_patch(seg, p);
                        }
                        if self.selected_id.as_deref() == Some(pid.as_str()) {
                            self.select_segment(&pid, false, ctx);
                        }
                    }
                }
            }
            "speaker-added" => {
                let pct = v.get("i").and_then(|i| v.get("n").map(|n| (i.as_f64(), n.as_f64()))).and_then(|(i, n)| {
                    let (i, n) = (i?, n?);
                    if n > 0.0 { Some((i / n * 100.0).clamp(0.0, 100.0)) } else { None }
                });
                if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                    self.record_progress(msg, pct);
                    self.pill_text = msg.to_owned();
                }
                if let Some(code) = v.get("code").and_then(|x| x.as_str()) {
                    if !self.speakers.iter().any(|s| s == code) {
                        self.speakers.push(code.to_owned());
                    }
                    if let Some(info_v) = v.get("info") {
                        if let Ok(info) = serde_json::from_value::<SpeakerInfo>(info_v.clone()) {
                            self.speakers_info.insert(code.to_owned(), info);
                        }
                    }
                    if self.selected_speaker.is_empty() {
                        self.selected_speaker = code.to_owned();
                    }
                }
            }
            "files-updated" => {
                let pct = v.get("i").and_then(|i| v.get("n").map(|n| (i.as_f64(), n.as_f64()))).and_then(|(i, n)| {
                    let (i, n) = (i?, n?);
                    if n > 0.0 { Some((i / n * 100.0).clamp(0.0, 100.0)) } else { None }
                });
                if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                    self.record_progress(msg, pct);
                    self.pill_text = msg.to_owned();
                }
                for (k, slot) in [
                    ("source_audio", &mut self.source_audio),
                    ("vocals_audio", &mut self.vocals_audio),
                    ("bg_audio", &mut self.bg_audio),
                    ("dub_mix", &mut self.dub_mix),
                    ("dub_video", &mut self.dub_video),
                ] {
                    if let Some(s) = v.get(k).and_then(|x| x.as_str()) {
                        if !s.is_empty() { *slot = s.to_owned(); }
                    }
                }
            }
            "episodes" => {
                if let Some(arr) = v
                    .get("items")
                    .or_else(|| v.get("projects"))
                    .and_then(|p| serde_json::from_value::<Vec<ProjectEntry>>(p.clone()).ok())
                {
                    self.projects = arr;
                    if self.project.is_empty() && !self.projects.is_empty() {
                        let pick = self
                            .projects
                            .iter()
                            .find(|p| p.id == self.preferred_project)
                            .unwrap_or(&self.projects[0])
                            .id
                            .clone();
                        self.load_project(&pick, ctx);
                    }
                }
            }
            "project-created" => {
                if let Some(p) = v.get("project").and_then(|x| x.as_str()) {
                    let pid = p.to_owned();
                    self.run_op(json!({ "op": "episodes" }), ctx);
                    self.load_project(&pid, ctx);
                }
            }
            "avatar" => {
                if let (Some(spk), Some(av)) = (
                    v.get("speaker").and_then(|x| x.as_str()),
                    v.get("avatar").and_then(|x| x.as_str()),
                ) {
                    let info = self.speakers_info.entry(spk.to_owned()).or_default();
                    info.avatar = av.to_owned();
                    info.avatar_group = v
                        .get("group")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_owned();
                }
            }
            "avatars" => {
                if let Some(items) = v.get("items").and_then(|x| x.as_array()) {
                    for it in items {
                        if let (Some(spk), Some(av)) = (
                            it.get("speaker").and_then(|x| x.as_str()),
                            it.get("avatar").and_then(|x| x.as_str()),
                        ) {
                            let info = self.speakers_info.entry(spk.to_owned()).or_default();
                            info.avatar = av.to_owned();
                            info.avatar_group = it
                                .get("group")
                                .or_else(|| it.get("cluster"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("")
                                .to_owned();
                        }
                    }
                }
            }
            "groups-merged" => {
                if !self.project.is_empty() {
                    self.run_op(
                        json!({ "op": "script", "project": self.project.clone() }),
                        ctx,
                    );
                }
            }
            "speakers-merged" => {
                // Live update: reload speakers_info + lines from the saved project so
                // merged ids disappear immediately without reopening the project.
                self.spk_merge_armed = false;
                self.spk_merge_into.clear();
                if let Some(dst) = v.get("into").and_then(|x| x.as_str()) {
                    if !dst.is_empty() {
                        self.selected_speaker = dst.to_owned();
                    }
                }
                if !self.project.is_empty() {
                    self.run_op(
                        json!({ "op": "script", "project": self.project.clone() }),
                        ctx,
                    );
                }
            }
            "auto-review" => {
                // Auto-Dub stopped after translation/prepare: take the user to Stage 4.
                self.step = 4;
                self.save_prefs();
                self.active_stage = None;
                self.busy = false;
                self.pill_text = "Review translations, then Auto-Dub again".to_owned();
                self.record_progress("Translations ready — edit lines, then Auto-Dub to voice them", None);
            }
            "auto-done" => {
                // Reload the finished project so lines show voice-match / pitch / style QA.
                if !self.project.is_empty() {
                    self.run_op(
                        json!({ "op": "script", "project": self.project.clone() }),
                        ctx,
                    );
                }
            }
            "project-deleted" => {
                let p = v.get("project").and_then(|x| x.as_str()).unwrap_or("");
                if self.project == p {
                    self.project.clear();
                    self.lines.clear();
                    self.deleted_lines.clear();
                    self.media.stop();
                }
                self.run_op(json!({ "op": "episodes" }), ctx);
            }
            "script" => {
                if let Some(p) = v.get("project").and_then(|x| x.as_str()) {
                    self.project = p.to_owned();
                }
                self.lines = v
                    .get("lines")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.deleted_lines = v
                    .get("deleted_lines")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.speakers = v
                    .get("speakers")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.speakers_info = v
                    .get("speakers_info")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.voices = v
                    .get("voices")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
                self.stages_done = v
                    .get("stages_done")
                    .and_then(|x| serde_json::from_value::<Vec<String>>(x.clone()).ok())
                    .unwrap_or_default()
                    .into_iter()
                    .collect();
                self.language = v.get("language").and_then(|x| x.as_str()).unwrap_or("auto").to_owned();
                if let Some(s) = v.get("settings") {
                    if let Some(st) = s.get("hindi_style").and_then(|x| x.as_str()) {
                        self.hindi_style = st.to_owned();
                    }
                    if let Some(en) = s.get("voice_engine").and_then(|x| x.as_str()) {
                        self.voice_engine = en.to_owned();
                    }
                    self.bg_gain = s.get("bg_gain").and_then(|x| x.as_f64()).unwrap_or(1.0);
                    self.duck_db = s.get("duck_db").and_then(|x| x.as_f64()).unwrap_or(0.0);
                }
                self.video = v.get("video").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.dub_video = v.get("dub_video").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.source_audio = v.get("source_audio").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.vocals_audio = v.get("vocals_audio").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.bg_audio = v.get("bg_audio").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.dub_mix = v.get("dub_mix").and_then(|x| x.as_str()).unwrap_or("").to_owned();
                self.s1_dur = v.get("duration").and_then(|x| x.as_f64()).unwrap_or_else(|| {
                    if !self.video.is_empty() { probe_duration(&PathBuf::from(&self.video)) } else { 0.0 }
                });
                self.busy = false;
                self.pill_text = format!("{} lines", self.lines.len());
                if let Some(sel) = self.selected_id.clone() {
                    self.select_segment(&sel, false, ctx);
                } else if let Some(first) = self.lines.first().map(|l| l.id_str()) {
                    self.select_segment(&first, true, ctx);
                } else if !self.video.is_empty() {
                    self.media.seek_frame(PathBuf::from(&self.video), 0.0, PlayTarget::Stage1, ctx.clone());
                }
            }
            "voices" => {
                self.voices = v
                    .get("voices")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
            }
            "line-audio" => {
                let lid = v.get("line_id").and_then(|x| x.as_str()).map(str::to_owned)
                    .or_else(|| v.get("line_id").and_then(|x| x.as_i64()).map(|n| n.to_string()))
                    .unwrap_or_default();
                if let Some(seg) = self.lines.iter_mut().find(|l| l.id_str() == lid) {
                    if let Some(a) = v.get("audio").and_then(|x| x.as_str()) {
                        seg.dub_audio = a.to_owned();
                    }
                    if let Some(gd) = v.get("gen_dur").and_then(|x| x.as_f64()) {
                        seg.gen_dur = gd;
                    }
                    if let Some(sp) = v.get("speed").and_then(|x| x.as_f64()) {
                        seg.speed = sp;
                    }
                    if let Some(ps) = v.get("pitch_shift").and_then(|x| x.as_f64()) {
                        seg.pitch_shift = ps;
                    }
                    if let Some(st) = v.get("style_prompt").and_then(|x| x.as_str()) {
                        seg.style_prompt = st.to_owned();
                    }
                    if let Some(vs) = v.get("voice_sim").and_then(|x| x.as_f64()) {
                        seg.voice_sim = vs;
                    }
                    seg.status = "ok".to_owned();
                }
                if self.active_stage.is_some() {
                    let pct = v.get("i").and_then(|i| v.get("n").map(|n| (i.as_f64(), n.as_f64()))).and_then(|(i, n)| {
                        let (i, n) = (i?, n?);
                        if n > 0.0 { Some((i / n * 100.0).clamp(0.0, 100.0)) } else { None }
                    });
                    if let Some(msg) = v.get("msg").and_then(|x| x.as_str()) {
                        self.record_progress(msg, pct);
                        self.pill_text = if let Some(p) = pct { format!("{msg} ({p:.0}%)") } else { msg.to_owned() };
                    }
                } else {
                    if self.selected_id.as_deref() == Some(lid.as_str()) {
                        self.preview_segment(&lid, Some(MonMode::Dub), ctx);
                    }
                    self.busy = false;
                    self.pill_text = format!("Dubbed #{lid}");
                }
            }
            "segment-updated" => {
                let lid = v.get("line_id").and_then(|x| x.as_str()).map(str::to_owned)
                    .or_else(|| v.get("line_id").and_then(|x| x.as_i64()).map(|n| n.to_string()))
                    .unwrap_or_default();
                if let (Some(seg), Some(upd)) = (self.lines.iter_mut().find(|l| l.id_str() == lid), v.get("segment")) {
                    if let Some(s) = upd.get("start").and_then(|x| x.as_f64()) { seg.start = s; }
                    if let Some(e) = upd.get("end").and_then(|x| x.as_f64()) { seg.end = e; }
                    if let Some(sp) = upd.get("speaker").and_then(|x| x.as_str()) { seg.speaker = sp.to_owned(); }
                    if let Some(sr) = upd.get("src_text").and_then(|x| x.as_str()) { seg.src = sr.to_owned(); }
                    if let Some(en) = upd.get("en_text").and_then(|x| x.as_str()) { seg.english = en.to_owned(); }
                    if let Some(hi) = upd.get("hi_text").and_then(|x| x.as_str()) { seg.hindi = hi.to_owned(); }
                    if let Some(rv) = upd.get("reviewed").and_then(|x| x.as_bool()) { seg.reviewed = rv; }
                    if let Some(st) = upd.get("status").and_then(|x| x.as_str()) { seg.status = st.to_owned(); }
                    if let Some(lg) = upd.get("listener_gender").and_then(|x| x.as_str()) { seg.listener_gender = lg.to_owned(); }
                }
                if self.selected_id.as_deref() == Some(lid.as_str()) {
                    self.select_segment(&lid, false, ctx);
                }
                self.pill_text = format!("Saved #{lid}");
            }
            "stage-done" | "queue-done" | "done" => {
                self.busy = false;
                self.active_stage = None;
                self.prog_pct = 100.0;
                if let Some(msg) = v.get("msg").or_else(|| v.get("output")).and_then(|x| x.as_str()) {
                    if !msg.is_empty() {
                        self.pill_text = msg.to_owned();
                        self.record_progress(&format!("Completed: {msg}"), Some(100.0));
                    }
                    if self.batch_running {
                        self.batch_running = false;
                        self.batch_pct = 100.0;
                        self.batch_stage = if msg.is_empty() { "Done".to_owned() } else { format!("Done: {msg}") };
                        self.batch_logs.push(self.batch_stage.clone());
                    }
                } else if self.batch_running {
                    self.batch_running = false;
                    self.batch_pct = 100.0;
                    self.batch_stage = "Done".to_owned();
                    self.batch_logs.push("Done".to_owned());
                } else {
                    self.record_progress("Task completed", Some(100.0));
                }
                if self.pending_reload && !self.project.is_empty() {
                    self.pending_reload = false;
                    self.run_op(json!({ "op": "script", "project": self.project }), ctx);
                }
            }
            "segment-created" | "segment-extracted" => {
                if let Some(lid) = v.get("line_id").and_then(|x| x.as_str()) {
                    self.selected_id = Some(lid.to_owned());
                }
                self.busy = false;
                if !self.project.is_empty() {
                    self.pending_reload = false;
                    self.run_op(json!({ "op": "script", "project": self.project }), ctx);
                }
            }
            "models" => {
                self.models = v
                    .get("models")
                    .and_then(|x| serde_json::from_value(x.clone()).ok())
                    .unwrap_or_default();
            }
            "files" | "scan" => {
                if let Some(arr) = v.get("files").and_then(|x| x.as_array()) {
                    self.batch_list = arr
                        .iter()
                        .filter_map(|e| {
                            let path = e.get("path")?.as_str()?;
                            let name = std::path::Path::new(path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(path)
                                .to_owned();
                            let sz = e.get("size_gb").and_then(|s| s.as_f64()).map(|g| format!("{g:.2} GB")).unwrap_or_default();
                            Some((name, sz))
                        })
                        .collect();
                } else if let Some(arr) = v.get("episodes").and_then(|x| x.as_array()) {
                    self.batch_list = arr
                        .iter()
                        .filter_map(|e| {
                            let name = e.get("name")?.as_str()?.to_owned();
                            let st = e.get("status").and_then(|s| s.as_str()).unwrap_or("").to_owned();
                            Some((name, st))
                        })
                        .collect();
                }
                self.batch_stage = format!("{} episode(s) found", self.batch_list.len());
            }
            "meta-saved" => {
                self.busy = false;
                self.pill_text = "Settings saved".to_owned();
            }
            "error" => {
                self.busy = false;
                self.active_stage = None;
                let msg = v.get("msg").and_then(|x| x.as_str()).unwrap_or("error").to_owned();
                self.pill_text = "Error".to_owned();
                self.record_progress(&format!("Error: {msg}"), None);
                self.last_error = msg.clone();
                self.last_error_warning = false;
                self.error_copied = false;
                self.logs.push(format!("ERROR: {msg}"));
                if self.batch_running {
                    self.batch_running = false;
                    self.batch_stage = "Error".to_owned();
                    self.batch_logs.push(format!("ERROR: {msg}"));
                }
            }
            "warning" => {
                // Non-fatal engine warning (e.g. Hy-MT3 fallback to NLLB): keep job running,
                // but show the full message in the dismissible banner with a Copy button.
                let msg = v.get("msg").and_then(|x| x.as_str()).unwrap_or("warning").to_owned();
                self.last_error = msg.clone();
                self.last_error_warning = true;
                self.error_copied = false;
                self.pill_text = "Warning — see banner".to_owned();
                self.logs.push(format!("WARNING: {msg}"));
                let first = msg.lines().next().unwrap_or("Warning").chars().take(140).collect::<String>();
                self.record_progress(&format!("Warning: {first}"), None);
            }
            _ => {}
        }
    }

    fn hindi_textedit(&mut self, ui: &mut Ui, id: Id, text: &mut String, rows: usize, width: f32, hint: &str) {
        let out = TextEdit::multiline(text)
            .id(id)
            .desired_rows(rows)
            .desired_width(width)
            .hint_text(hint)
            .show(ui);

        let cur_idx: usize = out
            .cursor_range
            .as_ref()
            .map(|r| r.primary.index.into())
            .unwrap_or_else(|| text.chars().count());

        if self.quillpad && out.response.changed() {
            if let Some(new_idx) = convert_word_at_cursor(text, cur_idx, self.quillpad_skip.as_deref()) {
                self.quillpad_skip = None;
                let mut state = out.state;
                state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(new_idx))));
                state.store(ui.ctx(), id);
            }
        }

        if self.quillpad && out.response.has_focus() {
            if let Some((start_b, end_b, word)) = latin_word_at_cursor(text, cur_idx) {
                if self.quillpad_skip.as_deref() != Some(word.as_str()) {
                    self.quillpad_skip = None;
                    self.qp_active_id = Some(id);
                    self.qp_preview_word = Some(word.clone());
                    let preview = to_devanagari_word(&word);
                    let t = Tokens::of(self.theme);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("अ {word} → {preview}")).small().strong().color(t.ink));
                        if ui.small_button("Apply").clicked() {
                            text.replace_range(start_b..end_b, &(preview.clone() + " "));
                        }
                        if ui.small_button("Keep EN").clicked() {
                            self.quillpad_skip = Some(word);
                        }
                    });
                }
            }
        }
    }
}

/// Render a ComboBox locked to an exact width with ellipsis truncation and full-value hover tooltip
/// so long project, speaker, or file names never expand the toolbar or grid columns.
fn bounded_combo<R>(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    width: f32,
    selected_text: &str,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let w = width.max(60.0);
    let h = ui.spacing().interact_size.y;
    let popup_max_w = w.max(300.0).min(380.0);
    let ir = ui
        .allocate_ui_with_layout(Vec2::new(w, h), Layout::left_to_right(Align::Center), |ui| {
            ui.set_max_width(w);
            ui.set_max_height(h);
            egui::ComboBox::from_id_salt(id_salt)
                .width(w)
                .truncate()
                .selected_text(selected_text)
                .show_ui(ui, |ui| {
                    ui.set_max_width(popup_max_w);
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    add_contents(ui)
                })
        })
        .inner;
    if !selected_text.is_empty() {
        ir.response.clone().on_hover_text(selected_text);
    }
    ir
}

fn bold_text(label: &str, size: f32) -> RichText {
    RichText::new(label).font(bold_font(size))
}

/// Detect row selection clicks without registering a post-child `Sense::click()` over inner buttons.
fn row_background_clicked(ui: &Ui, row_rect: Rect, child_acted: bool) -> bool {
    if child_acted || egui::Popup::is_any_open(ui.ctx()) {
        return false;
    }
    ui.input(|i| {
        i.pointer.primary_clicked()
            && i.pointer
                .interact_pos()
                .is_some_and(|p| row_rect.contains(p) && ui.clip_rect().contains(p))
    })
}

fn th_label(ui: &mut Ui, w: f32, t: &Tokens, label: &str) {
    ui.add_sized([w, 18.0], egui::Label::new(bold_text(label, 11.0).color(t.muted)));
}

fn field_label(ui: &mut Ui, t: &Tokens, label: &str) {
    ui.label(bold_text(label, 10.5).color(t.faint));
}

/// First-available candidate face per speaker, used when a speaker has no avatar yet.
fn load_candidate_faces(project: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if project.is_empty() {
        return out;
    }
    let path = root()
        .join("dub_output")
        .join(project)
        .join("avatars")
        .join("candidates.json");
    let Ok(txt) = std::fs::read_to_string(path) else {
        return out;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return out;
    };
    if let Some(obj) = v.as_object() {
        for (spk, arr) in obj {
            if let Some(list) = arr.as_array() {
                if let Some(av) = list.iter().find_map(|o| {
                    o.get("avatar")
                        .and_then(|a| a.as_str())
                        .filter(|s| std::path::Path::new(s).is_file())
                }) {
                    out.insert(spk.clone(), av.to_owned());
                }
            }
        }
    }
    out
}

fn speaker_avatar_path(
    info_map: &BTreeMap<String, SpeakerInfo>,
    candidate_faces: &BTreeMap<String, String>,
    code: &str,
) -> String {
    if let Some(info) = info_map.get(code) {
        if !info.avatar.is_empty() && std::path::Path::new(&info.avatar).is_file() {
            return info.avatar.clone();
        }
    }
    candidate_faces.get(code).cloned().unwrap_or_default()
}

/// Square speaker portrait, or a monochrome code placeholder when no face exists.
fn speaker_face_image(ui: &mut Ui, path: &str, code: &str, size: f32, t: &Tokens) -> egui::Response {
    let px = size.max(16.0);
    if !path.is_empty() && std::path::Path::new(path).is_file() {
        return ui.add(
            egui::Image::new(format!("file:///{}", path.replace('\\', "/")))
                .fit_to_exact_size(Vec2::splat(px))
                .sense(Sense::hover()),
        );
    }
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(px), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, t.chip);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0, t.line), egui::StrokeKind::Inside);
    let fsize = if code.len() >= 3 { px * 0.27 } else { px * 0.34 }.clamp(7.0, 20.0);
    p.text(rect.center(), egui::Align2::CENTER_CENTER, code, bold_font(fsize), t.muted);
    resp
}

fn paint_brand_mark(ui: &mut Ui, t: &Tokens) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, t.invert_bg);
    // Vector headphones matching the sharp Craft Launcher brand mark (old_index.html)
    let c = rect.center();
    let s = Stroke::new(1.75, t.invert_fg);
    let r = 6.2_f32;
    let cy = c.y - 0.5;
    let steps = 14usize;
    let mut arc_pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let ang = std::f32::consts::PI + (i as f32 / steps as f32) * std::f32::consts::PI;
        arc_pts.push(Pos2::new(c.x + r * ang.cos(), cy + r * ang.sin() + 1.0));
    }
    p.line_segment([Pos2::new(c.x - r, cy + 1.0), Pos2::new(c.x - r, cy + 2.2)], s);
    p.line_segment([Pos2::new(c.x + r, cy + 1.0), Pos2::new(c.x + r, cy + 2.2)], s);
    for w in arc_pts.windows(2) {
        p.line_segment([w[0], w[1]], s);
    }
    p.rect_stroke(
        Rect::from_min_max(Pos2::new(c.x - 8.2, cy + 0.5), Pos2::new(c.x - 4.4, cy + 6.2)),
        CornerRadius::same(1),
        s,
        egui::StrokeKind::Inside,
    );
    p.rect_stroke(
        Rect::from_min_max(Pos2::new(c.x + 4.4, cy + 0.5), Pos2::new(c.x + 8.2, cy + 6.2)),
        CornerRadius::same(1),
        s,
        egui::StrokeKind::Inside,
    );
}

fn draw_trash_vector(p: &egui::Painter, c: Pos2, fg: Color32) {
    let s = Stroke::new(1.4, fg);
    p.line_segment([Pos2::new(c.x - 5.2, c.y - 3.6), Pos2::new(c.x + 5.2, c.y - 3.6)], s);
    p.line_segment([Pos2::new(c.x - 2.0, c.y - 5.6), Pos2::new(c.x + 2.0, c.y - 5.6)], s);
    p.rect_stroke(
        Rect::from_min_max(Pos2::new(c.x - 4.0, c.y - 3.2), Pos2::new(c.x + 4.0, c.y + 5.2)),
        CornerRadius::ZERO,
        s,
        egui::StrokeKind::Inside,
    );
    p.line_segment([Pos2::new(c.x - 1.4, c.y - 1.2), Pos2::new(c.x - 1.4, c.y + 3.4)], s);
    p.line_segment([Pos2::new(c.x + 1.4, c.y - 1.2), Pos2::new(c.x + 1.4, c.y + 3.4)], s);
}

const BTN_PAD_X: f32 = 14.0;
const BTN_PAD_Y: f32 = 8.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BtnIcon {
    Play,
    Pause,
    Stop,
    Trash,
}

fn draw_btn_icon(p: &egui::Painter, center: Pos2, icon: BtnIcon, fg: Color32) {
    match icon {
        BtnIcon::Play => {
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(center.x - 3.2, center.y - 4.5),
                    Pos2::new(center.x + 4.5, center.y),
                    Pos2::new(center.x - 3.2, center.y + 4.5),
                ],
                fg,
                Stroke::NONE,
            ));
        }
        BtnIcon::Pause => {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(center.x - 3.8, center.y - 4.5), Pos2::new(center.x - 1.2, center.y + 4.5)),
                CornerRadius::ZERO,
                fg,
            );
            p.rect_filled(
                Rect::from_min_max(Pos2::new(center.x + 1.2, center.y - 4.5), Pos2::new(center.x + 3.8, center.y + 4.5)),
                CornerRadius::ZERO,
                fg,
            );
        }
        BtnIcon::Stop => {
            p.rect_filled(Rect::from_center_size(center, Vec2::splat(7.5)), CornerRadius::ZERO, fg);
        }
        BtnIcon::Trash => {
            draw_trash_vector(p, center, fg);
        }
    }
}

fn paint_seek_bar(ui: &mut Ui, t: &Tokens, value: &mut f64, max_val: f64, width: f32) -> bool {
    let w = width.max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 24.0), Sense::click_and_drag());
    let mut changed = false;
    let max_d = max_val.max(0.01);
    if (resp.dragged() || resp.clicked()) && rect.width() > 4.0 {
        if let Some(pos) = resp.interact_pointer_pos() {
            let frac = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 1.0) as f64;
            *value = frac * max_d;
            changed = true;
        }
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let track_h = 6.0;
        let track_rect = Rect::from_min_size(Pos2::new(rect.min.x, rect.center().y - track_h * 0.5), Vec2::new(rect.width(), track_h));
        let rail_bg = if t.dark { Color32::from_rgb(0x28, 0x28, 0x28) } else { Color32::from_rgb(0xd4, 0xd4, 0xcf) };
        p.rect(track_rect, CornerRadius::ZERO, rail_bg, Stroke::new(1.0, t.btn_border), egui::StrokeKind::Inside);
        let frac = (*value / max_d).clamp(0.0, 1.0) as f32;
        let fill_w = frac * track_rect.width();
        if fill_w > 0.5 {
            p.rect_filled(Rect::from_min_size(track_rect.min, Vec2::new(fill_w, track_h)), CornerRadius::ZERO, t.invert_bg);
        }
        let kx = (rect.min.x + fill_w).clamp(rect.min.x + 5.0, rect.max.x - 5.0);
        let knob_rect = Rect::from_center_size(Pos2::new(kx, rect.center().y), Vec2::new(10.0, 18.0));
        p.rect(knob_rect, CornerRadius::ZERO, t.sunken, Stroke::new(1.5, t.invert_bg), egui::StrokeKind::Inside);
    }
    changed
}

fn icon_btn_impl(
    ui: &mut Ui,
    t: &Tokens,
    icon: BtnIcon,
    primary: bool,
    danger: bool,
    fixed_w: Option<f32>,
    label: &str,
) -> egui::Response {
    let font = bold_font(12.5);
    let gal = ui.painter().layout_no_wrap(label.to_owned(), font.clone(), t.ink);
    let h = (gal.size().y + BTN_PAD_Y * 2.0).max(32.0);
    let icon_w = 10.0;
    let gap = if label.is_empty() { 0.0 } else { 6.0 };
    let content_w = icon_w + gap + gal.size().x;
    let w = fixed_w.unwrap_or_else(|| (BTN_PAD_X + content_w + BTN_PAD_X).max(h));
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered() && ui.is_enabled();
        let (fill, border, fg) = if danger {
            if hovered {
                (t.danger, t.danger, Color32::WHITE)
            } else {
                (Color32::TRANSPARENT, t.danger_border, t.danger)
            }
        } else if primary {
            (t.invert_bg, t.invert_bg, t.invert_fg)
        } else if hovered {
            (
                if t.dark { Color32::from_rgb(0x1b, 0x1b, 0x1b) } else { Color32::from_rgb(0xe8, 0xe8, 0xe4) },
                t.line_strong,
                t.ink,
            )
        } else {
            (t.panel, t.btn_border, t.ink)
        };
        let fg = if ui.is_enabled() { fg } else { t.faint };
        ui.painter().rect(rect, CornerRadius::ZERO, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
        let draw_w = content_w.min((rect.width() - 8.0).max(10.0));
        let start_x = rect.center().x - draw_w * 0.5;
        let icon_center = Pos2::new(start_x + icon_w * 0.5, rect.center().y);
        draw_btn_icon(ui.painter(), icon_center, icon, fg);
        if !label.is_empty() {
            let text_gal = ui.painter().layout_no_wrap(label.to_owned(), font, fg);
            let tx = start_x + icon_w + gap;
            let ty = rect.center().y - text_gal.size().y * 0.5;
            ui.painter().with_clip_rect(rect.shrink(3.0)).galley(Pos2::new(tx, ty), text_gal, fg);
        }
    }
    resp
}

fn icon_btn(ui: &mut Ui, t: &Tokens, icon: BtnIcon, primary: bool, label: &str) -> egui::Response {
    icon_btn_impl(ui, t, icon, primary, false, None, label)
}

fn icon_btn_sized(ui: &mut Ui, t: &Tokens, w: f32, icon: BtnIcon, primary: bool, label: &str) -> egui::Response {
    icon_btn_impl(ui, t, icon, primary, false, Some(w), label)
}

fn paint_trash_btn(ui: &mut Ui, t: &Tokens, tip: &str) -> egui::Response {
    icon_btn_impl(ui, t, BtnIcon::Trash, false, true, Some(32.0), "").on_hover_text(tip)
}

fn danger_text_btn(ui: &mut Ui, t: &Tokens, label: &str) -> egui::Response {
    icon_btn_impl(ui, t, BtnIcon::Trash, false, true, None, label)
}

fn menubar_btn(ui: &mut Ui, t: &Tokens, active: bool, label: &str) -> egui::Response {
    let fill = if active { t.chip } else { Color32::TRANSPARENT };
    let border = if active { t.line } else { Color32::TRANSPARENT };
    let col = if active { t.ink } else { t.muted };
    ui.scope(|ui| {
        ui.spacing_mut().button_padding = egui::vec2(8.0, 6.0);
        let btn = egui::Button::new(bold_text(label, 12.5).color(col))
            .fill(fill)
            .stroke(Stroke::new(1.0, border));
        ui.add(btn)
    })
    .inner
}

/// Paint a strict 16:9 video player box centered inside `avail_w` and bounded by `max_h`.
fn paint_video_player_box(
    ui: &mut Ui,
    tex: Option<&TextureHandle>,
    avail_w: f32,
    max_h: f32,
    empty_msg: &str,
) {
    let aspect = VID_W as f32 / VID_H as f32;
    let mut vid_w = avail_w.max(160.0);
    let mut vid_h = vid_w / aspect;
    if vid_h > max_h {
        vid_h = max_h.max(90.0);
        vid_w = vid_h * aspect;
    }
    let pad_left = ((avail_w - vid_w) * 0.5).max(0.0);
    ui.horizontal(|ui| {
        if pad_left > 0.5 {
            ui.add_space(pad_left);
        }
        let (rect, _) = ui.allocate_exact_size(Vec2::new(vid_w, vid_h), Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::ZERO, Color32::BLACK);
        if let Some(t_handle) = tex {
            ui.painter().image(
                t_handle.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else if !empty_msg.is_empty() {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                empty_msg,
                egui::FontId::proportional(12.0),
                Color32::from_gray(160),
            );
        }
    });
}

fn paint_mini_prog(ui: &mut Ui, t: &Tokens, pct: f32) {
    let pct_str = format!("{:.0}%", pct.clamp(0.0, 100.0));
    let gal = ui.painter().layout_no_wrap(pct_str, bold_font(11.0), t.ink);
    let w = 54.0 + 6.0 + gal.size().x;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 22.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let bar_rect = Rect::from_min_size(Pos2::new(rect.min.x, rect.center().y - 3.0), Vec2::new(54.0, 6.0));
    ui.painter().rect_filled(bar_rect, CornerRadius::ZERO, if t.dark { Color32::from_gray(34) } else { Color32::from_rgb(220, 220, 214) });
    let fill_w = (pct.clamp(0.0, 100.0) / 100.0) * 54.0;
    if fill_w > 0.5 {
        ui.painter().rect_filled(Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, 6.0)), CornerRadius::ZERO, t.invert_bg);
    }
    ui.painter().galley(
        Pos2::new(bar_rect.max.x + 6.0, rect.center().y - gal.size().y * 0.5),
        gal,
        t.ink,
    );
}

fn paint_engine_status(ui: &mut Ui, t: &Tokens, busy: bool, ready: bool) {
    let txt = if busy { "working..." } else if ready { "engine ready" } else { "starting..." };
    let gal = ui.painter().layout_no_wrap(txt.to_owned(), egui::FontId::proportional(11.5), t.muted);
    let w = 8.0 + 6.0 + gal.size().x;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 22.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let dot_rect = Rect::from_min_size(Pos2::new(rect.min.x, rect.center().y - 4.0), Vec2::splat(8.0));
    ui.painter().rect_filled(dot_rect, CornerRadius::ZERO, if ready { t.invert_bg } else { t.faint });
    ui.painter().galley(
        Pos2::new(dot_rect.max.x + 6.0, rect.center().y - gal.size().y * 0.5),
        gal,
        t.muted,
    );
}

fn primary_btn(ui: &mut Ui, t: &Tokens, label: &str) -> egui::Response {
    let btn = egui::Button::new(bold_text(label, 12.5).color(t.invert_fg))
        .fill(t.invert_bg)
        .stroke(Stroke::new(1.0, t.invert_bg));
    ui.add(btn)
}

fn toggle_btn(ui: &mut Ui, t: &Tokens, active: bool, label: &str) -> egui::Response {
    if active {
        primary_btn(ui, t, label)
    } else {
        ui.button(bold_text(label, 12.5).color(t.muted))
    }
}

/// Render a full-width bordered monospace console box (`<pre class="out">` parity).
fn render_console_box(
    ui: &mut Ui,
    t: &Tokens,
    id_salt: &str,
    width: f32,
    height: f32,
    empty_msg: &str,
    text: &str,
) {
    let console_bg = if t.dark { Color32::from_gray(12) } else { t.sunken };
    egui::Frame::NONE
        .fill(console_bg)
        .stroke(Stroke::new(1.0, t.line))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let inner_w = (width - 24.0).max(260.0);
            ui.set_width(inner_w);
            egui::ScrollArea::vertical()
                .id_salt(id_salt)
                .min_scrolled_height(height)
                .max_height(height)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if text.is_empty() {
                        ui.label(
                            RichText::new(empty_msg)
                                .font(egui::FontId::monospace(12.0))
                                .color(t.muted),
                        );
                    } else {
                        let mut ro = text;
                        ui.add(
                            TextEdit::multiline(&mut ro)
                                .frame(egui::Frame::NONE)
                                .desired_width((inner_w - 14.0).max(200.0))
                                .font(egui::TextStyle::Monospace),
                        );
                    }
                });
        });
}

/// Downsample and multi-pass blur a captured viewport image to emulate CSS `backdrop-filter: blur(8px)`.
fn make_blurred_backdrop_image(src: &egui::ColorImage) -> egui::ColorImage {
    let [sw, sh] = src.size;
    let step = 6usize;
    let w = (sw / step).max(16);
    let h = (sh / step).max(16);
    let mut cur = vec![[0u32; 3]; w * h];
    let mut counts = vec![0u32; w * h];
    for y in 0..sh {
        let dy = (y * h / sh).min(h - 1);
        let row_off = y * sw;
        let dst_off = dy * w;
        for x in 0..sw {
            let dx = (x * w / sw).min(w - 1);
            let px = src.pixels[row_off + x];
            let di = dst_off + dx;
            cur[di][0] += px.r() as u32;
            cur[di][1] += px.g() as u32;
            cur[di][2] += px.b() as u32;
            counts[di] += 1;
        }
    }
    for i in 0..cur.len() {
        let c = counts[i].max(1);
        cur[i][0] /= c;
        cur[i][1] /= c;
        cur[i][2] /= c;
    }

    let mut tmp = vec![[0u32; 3]; w * h];
    let radius = 2isize;
    for _pass in 0..3 {
        // Horizontal box pass
        for y in 0..h {
            let off = y * w;
            for x in 0..w {
                let mut acc = [0u32; 3];
                let mut n = 0u32;
                for kx in -radius..=radius {
                    let sx = (x as isize + kx).clamp(0, w as isize - 1) as usize;
                    let p = cur[off + sx];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    n += 1;
                }
                tmp[off + x] = [acc[0] / n, acc[1] / n, acc[2] / n];
            }
        }
        // Vertical box pass
        for y in 0..h {
            let off = y * w;
            for x in 0..w {
                let mut acc = [0u32; 3];
                let mut n = 0u32;
                for ky in -radius..=radius {
                    let sy = (y as isize + ky).clamp(0, h as isize - 1) as usize;
                    let p = tmp[sy * w + x];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    n += 1;
                }
                cur[off + x] = [acc[0] / n, acc[1] / n, acc[2] / n];
            }
        }
    }

    let pixels = cur
        .into_iter()
        .map(|rgb| Color32::from_rgb(rgb[0] as u8, rgb[1] as u8, rgb[2] as u8))
        .collect();
    egui::ColorImage {
        size: [w, h],
        source_size: Vec2::new(w as f32, h as f32),
        pixels,
    }
}

impl eframe::App for DubStudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_engine(&ctx);

        // Consume any completed modal-blur screenshot captured from the previous clean frame.
        if let Ok(mut g) = self.blur_slot.lock() {
            if let Some(blurred) = g.take() {
                match &mut self.blur_tex {
                    Some(tex) => tex.set(blurred, egui::TextureOptions::LINEAR),
                    None => {
                        self.blur_tex = Some(ctx.load_texture("modal_blur", blurred, egui::TextureOptions::LINEAR));
                    }
                }
                self.blur_requested_at = None;
            }
        }

        let any_modal = self.show_batch || self.show_settings || self.show_logs;
        let mut defer_modals = false;
        if any_modal {
            if !self.blur_modal_open {
                self.blur_modal_open = true;
                self.blur_tex = None;
                self.blur_requested_at = Some(std::time::Instant::now());
                let slot = self.blur_slot.clone();
                let ctx_cb = ctx.clone();
                ctx.request_screenshot(move |img| {
                    let blurred = make_blurred_backdrop_image(&img);
                    if let Ok(mut g) = slot.lock() {
                        *g = Some(blurred);
                    }
                    ctx_cb.request_repaint();
                });
                ctx.request_repaint();
                defer_modals = true;
            } else if let Some(req_at) = self.blur_requested_at {
                if self.blur_tex.is_none() && req_at.elapsed().as_millis() < 90 {
                    ctx.request_repaint();
                    defer_modals = true;
                }
            }
        } else {
            self.blur_modal_open = false;
            self.blur_requested_at = None;
            self.blur_tex = None;
        }

        let t = Tokens::of(self.theme);

        // ============================================================ TOP MENU BAR (48px exact parity, zero overlap)
        egui::Panel::top("menubar")
            .frame(egui::Frame::NONE.fill(t.panel).inner_margin(Margin::symmetric(10, 8)).stroke(Stroke::new(1.0, t.line)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    paint_brand_mark(ui, &t);
                    ui.label(bold_text("Dub Studio", 14.0));
                    ui.separator();

                    // Project selector
                    let cur_label = self.projects.iter()
                        .find(|p| p.id == self.project)
                        .map(|p| format!("{} ({} lines)", p.id, p.lines))
                        .unwrap_or_else(|| "— Select project —".to_owned());
                    let mut pick_proj: Option<String> = None;
                    bounded_combo(ui, "wb_proj_combo", 160.0, &cur_label, |ui| {
                        for p in &self.projects {
                            let lbl = format!("{} ({} lines)", p.id, p.lines);
                            if ui.selectable_label(p.id == self.project, &lbl).on_hover_text(&lbl).clicked() {
                                pick_proj = Some(p.id.clone());
                            }
                        }
                    });
                    if let Some(p) = pick_proj {
                        self.load_project(&p, &ctx);
                    }

                    if ui.button(bold_text("Load", 12.5)).clicked() && !self.project.is_empty() {
                        let p = self.project.clone();
                        self.load_project(&p, &ctx);
                    }

                    if primary_btn(ui, &t, "+ Open Video").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Video", &["mkv", "mp4", "mov", "avi", "webm"])
                            .pick_file()
                        {
                            self.busy = true;
                            self.pill_text = "Opening video...".to_owned();
                            self.run_op(
                                json!({
                                    "op": "new_project",
                                    "video": path.display().to_string(),
                                    "studio": true,
                                    "source_lang": self.language,
                                    "hindi_style": self.hindi_style,
                                    "voice_engine": self.voice_engine,
                                }),
                                &ctx,
                            );
                        }
                    }

                    if !self.project.is_empty() {
                        if !self.confirm_delete_project {
                            if danger_text_btn(ui, &t, "Delete").on_hover_text("Delete selected project").clicked() {
                                self.confirm_delete_project = true;
                            }
                        } else {
                            if primary_btn(ui, &t, "Confirm?").clicked() {
                                let p = self.project.clone();
                                self.confirm_delete_project = false;
                                self.run_op(json!({ "op": "delete_project", "project": p }), &ctx);
                            }
                            if ui.button("Cancel").clicked() {
                                self.confirm_delete_project = false;
                            }
                        }
                    }

                    ui.separator();
                    if menubar_btn(ui, &t, self.show_batch, "Batch").clicked() {
                        self.show_batch = !self.show_batch;
                    }
                    if !self.project.is_empty()
                        && ui
                            .button(bold_text("Auto-Dub", 12.5))
                            .on_hover_text("One-click smart dub: reuse existing work, fill missing stages, match pitch/emotion and verify the voice")
                            .clicked()
                    {
                        self.show_auto_dub = true;
                    }
                    if menubar_btn(ui, &t, self.show_settings, "Settings").clicked() {
                        self.show_settings = !self.show_settings;
                        if self.show_settings {
                            self.run_op(json!({ "op": "models" }), &ctx);
                        }
                    }
                    if menubar_btn(ui, &t, self.show_logs, "Logs").clicked() {
                        self.show_logs = !self.show_logs;
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let next_theme = if self.theme.is_dark() { "Light" } else { "Dark" };
                        if ui.button(bold_text(next_theme, 12.5)).clicked() {
                            self.theme = if self.theme.is_dark() { ThemeChoice::Light } else { ThemeChoice::Dark };
                            apply_theme(&ctx, self.theme);
                            set_native_titlebar_dark(self.theme.is_dark());
                            self.save_prefs();
                        }
                        if self.busy && ui.button("Stop").on_hover_text("Cancel active job").clicked() {
                            self.engine.cancel();
                            self.busy = false;
                            self.pill_text = "Cancelled".to_owned();
                        }

                        // Engine status indicator (exact measured paint, never stretches!)
                        let eng_ready = self.stats_ram_gb > 0.0 || !self.projects.is_empty();
                        paint_engine_status(ui, &t, self.busy, eng_ready);

                        // Framed hardware telemetry chip via LayoutJob (muted keys + bold values, shrink-wraps tightly)
                        let mut stats_job = egui::text::LayoutJob::default();
                        let muted_fmt = egui::TextFormat { font_id: egui::FontId::proportional(11.0), color: t.muted, ..Default::default() };
                        let bold_fmt = egui::TextFormat { font_id: bold_font(11.0), color: t.ink, ..Default::default() };
                        stats_job.append("CPU ", 0.0, muted_fmt.clone());
                        stats_job.append(&format!("{:.0}%", self.stats_cpu), 0.0, bold_fmt.clone());
                        if !self.stats_gpu.is_empty() {
                            stats_job.append(&format!("  {}", self.stats_gpu.trim_start_matches(['·', ' '])), 0.0, muted_fmt.clone());
                        }
                        stats_job.append("  RAM ", 0.0, muted_fmt);
                        stats_job.append(&format!("{:.1}G", self.stats_ram_gb), 0.0, bold_fmt);
                        egui::Frame::NONE
                            .fill(t.chip)
                            .stroke(Stroke::new(1.0, t.line))
                            .inner_margin(Margin::symmetric(9, 4))
                            .show(ui, |ui| {
                                ui.label(stats_job);
                            });

                        // Status pill + slim 54x6 progress bar
                        egui::Frame::NONE
                            .fill(if self.busy { t.invert_bg } else { t.chip })
                            .stroke(Stroke::new(1.0, if self.busy { t.invert_bg } else { t.line }))
                            .inner_margin(Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.label(RichText::new(&self.pill_text).small().color(if self.busy { t.invert_fg } else { t.ink }));
                            });
                        paint_mini_prog(ui, &t, self.prog_pct);
                    });
                });
            });

        // ============================================================ FULL-BLEED 7-EQUAL-COLUMN STEPPER
        let done_flags = compute_done_stages(&self.stages_done, &self.lines);
        let steps = [
            (1usize, "Audio & Separate"),
            (2, "Transcribe & Segments"),
            (3, "Speakers & Voices"),
            (4, "Translate → Hindi"),
            (5, "Clone & Dub"),
            (6, "Delivery & Lip-Sync"),
            (7, "Combine & Export"),
        ];
        egui::Panel::top("stepper")
            .frame(egui::Frame::NONE.fill(t.chip).inner_margin(Margin::ZERO).stroke(Stroke::new(1.0, t.line)))
            .show(ui, |ui| {
                let total_w = ui.available_width();
                let cell_w = (total_w / 7.0).max(80.0);
                let cell_h = 34.0;
                let (full_rect, _) = ui.allocate_exact_size(Vec2::new(total_w, cell_h), Sense::hover());
                for (i, (idx, title)) in steps.into_iter().enumerate() {
                    let active = self.step == idx;
                    let done = done_flags[idx - 1];
                    let x0 = full_rect.min.x + (i as f32) * cell_w;
                    let x1 = if i == 6 { full_rect.max.x } else { x0 + cell_w };
                    let rect = Rect::from_min_max(Pos2::new(x0, full_rect.min.y), Pos2::new(x1, full_rect.max.y));
                    let resp = ui.interact(rect, ui.scope_id().with(("wstep", idx)), Sense::click());
                    let bg = if active {
                        t.step_active_bg
                    } else if resp.hovered() {
                        t.panel
                    } else {
                        t.chip
                    };
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::ZERO, bg);
                    if i < 6 {
                        p.line_segment([Pos2::new(x1, rect.min.y), Pos2::new(x1, rect.max.y)], Stroke::new(1.0, t.line));
                    }
                    if active {
                        p.line_segment(
                            [Pos2::new(rect.min.x, rect.max.y - 1.0), Pos2::new(rect.max.x, rect.max.y - 1.0)],
                            Stroke::new(2.0, t.invert_bg),
                        );
                    }
                    // 20x20 square number badge
                    let badge_rect = Rect::from_min_size(Pos2::new(rect.min.x + 10.0, rect.center().y - 10.0), Vec2::splat(20.0));
                    let (b_bg, b_fg) = if active {
                        (t.invert_bg, t.invert_fg)
                    } else if done {
                        (Color32::from_gray(if t.dark { 74 } else { 68 }), Color32::WHITE)
                    } else {
                        (Color32::from_gray(if t.dark { 31 } else { 216 }), t.muted)
                    };
                    p.rect_filled(badge_rect, CornerRadius::ZERO, b_bg);
                    p.text(
                        badge_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        idx.to_string(),
                        bold_font(11.0),
                        b_fg,
                    );
                    // Title clipped safely inside cell
                    let text_col = if active { t.ink } else { t.muted };
                    let text_clip = Rect::from_min_max(
                        Pos2::new(badge_rect.max.x + 7.0, rect.min.y),
                        Pos2::new((rect.max.x - 6.0).max(badge_rect.max.x + 10.0), rect.max.y),
                    );
                    let gal = p.layout_no_wrap(title.to_owned(), bold_font(12.0), text_col);
                    p.with_clip_rect(text_clip).galley(
                        Pos2::new(text_clip.min.x, rect.center().y - gal.size().y * 0.5),
                        gal,
                        text_col,
                    );
                    if resp.clicked() {
                        if self.step == 1 && idx != 1 {
                            self.media.stop();
                        }
                        self.step = idx;
                        self.save_prefs();
                    }
                }
            });

        // ============================================================ ALERT BANNER (full error + copy)
        if !self.last_error.is_empty() {
            let alert_text = self.last_error.clone();
            let is_warning = self.last_error_warning;
            let copied = self.error_copied;
            let mut do_copy = false;
            let mut dismiss = false;
            egui::Panel::top("ui_alert_banner")
                .frame(egui::Frame::NONE.fill(t.panel).inner_margin(Margin::symmetric(14, 8)).stroke(Stroke::new(1.0, t.danger_border)))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(bold_text(if is_warning { "WARNING" } else { "ERROR" }, 11.0).color(t.danger));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button(if copied { "Copied ✓" } else { "Copy error" }).clicked() {
                                do_copy = true;
                            }
                            if ui.button("Dismiss").clicked() {
                                dismiss = true;
                            }
                        });
                    });
                    egui::Frame::NONE.fill(t.chip).inner_margin(Margin::symmetric(8, 6)).show(ui, |ui| {
                        ui.set_width((ui.available_width() - 2.0).max(200.0));
                        egui::ScrollArea::vertical()
                            .id_salt("ui_alert_scroll")
                            .max_height(88.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.add(egui::Label::new(RichText::new(&alert_text).small().monospace().color(t.ink)).wrap());
                            });
                    });
                });
            if do_copy {
                ctx.copy_text(alert_text);
                self.error_copied = true;
            }
            if dismiss {
                self.last_error.clear();
                self.last_error_warning = false;
                self.error_copied = false;
            }
        }

        // ============================================================ RIGHT DOCK: MONITOR + INSPECTOR
        egui::Panel::right("wb_dock")
            .resizable(true)
            .default_size(430.0)
            .size_range(340.0..=720.0)
            .frame(egui::Frame::NONE.fill(t.panel).inner_margin(Margin::ZERO).stroke(Stroke::new(1.0, t.line)))
            .show(ui, |ui| {
                self.render_right_dock(ui, &t, &ctx);
            });

        // ============================================================ LEFT MAIN WORKBENCH PANE
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(t.panel).inner_margin(Margin::symmetric(16, 14)))
            .show(ui, |ui| {
                if self.project.is_empty() {
                    self.render_welcome(ui, &t);
                } else {
                    match self.step {
                        1 => self.render_stage_1(ui, &t, &ctx),
                        2 => self.render_stage_2(ui, &t, &ctx),
                        3 => self.render_stage_3(ui, &t, &ctx),
                        4 => self.render_stage_4(ui, &t, &ctx),
                        5 => self.render_stage_5(ui, &t, &ctx),
                        6 => self.render_stage_6(ui, &t, &ctx),
                        _ => self.render_stage_7(ui, &t, &ctx),
                    }
                }
            });

        // ============================================================ POPUP WINDOWS
        if !defer_modals {
            self.render_modals(&ctx, &t);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_prefs();
        self.media.stop();
        self.engine.shutdown();
    }
}

impl DubStudioApp {
    fn render_welcome(&self, ui: &mut Ui, t: &Tokens) {
        ui.heading("Welcome to Dub Studio (Pure Rust Native)");
        ui.add_space(4.0);
        ui.label(RichText::new("Click + Open Video above to open an English, Japanese, or Chinese video, or select an existing project.").color(t.muted));
        ui.add_space(10.0);
        for (idx, (title, desc)) in [
            ("1. Separate", "Split audio from video, isolate vocals & keep clean background music/SFX."),
            ("2. Transcribe & Segment", "AI transcription + manual add/split/timestamp editing + restore deleted rows."),
            ("3. Speakers & Voices", "Tag speakers, set gender, clone original voice or reuse saved voices."),
            ("4. Translate → Hindi", "Inline Quillpad Hinglish→Hindi typing + live lip-timing wording."),
            ("5. Clone & Dub", "Voice-clone each segment on demand or queue, previewing with background mix."),
            ("6. Speed & Lip-Sync QA", "Detect short gaps or overruns, stretch or re-dub, check video lip-sync."),
            ("7. Combine & Export", "Merge dubbed lines + background bed and mux final video."),
        ].into_iter().enumerate() {
            let active_card = self.step == idx + 1;
            egui::Frame::NONE
                .fill(if active_card { t.panel } else { t.chip })
                .stroke(Stroke::new(1.0, if active_card { t.line_strong } else { t.line }))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.strong(title);
                    ui.label(RichText::new(desc).small().color(t.muted));
                });
            ui.add_space(4.0);
        }
    }

    fn render_right_dock(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        let sel_seg = self.selected_id.as_ref().and_then(|id| self.lines.iter().find(|l| &l.id_str() == id)).cloned();

        // Top section: Lip-Sync Monitor
        egui::Frame::NONE.inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(78.0);
                    ui.label(bold_text("Lip-Sync\nMonitor", 13.0));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                    if toggle_btn(ui, t, self.mon_mode == MonMode::Dub, "Dub Over Video").clicked() {
                        self.mon_mode = MonMode::Dub;
                    }
                    if toggle_btn(ui, t, self.mon_mode == MonMode::Orig, "Original").clicked() {
                        self.mon_mode = MonMode::Orig;
                    }
                    if toggle_btn(ui, t, self.mon_mode == MonMode::FinalMix, "Final Mix").clicked() {
                        self.mon_mode = MonMode::FinalMix;
                    }
                    if toggle_btn(ui, t, self.preview_bg, "♪ +BG").on_hover_text("Mix separated background music/SFX under dubbed preview").clicked() {
                        self.preview_bg = !self.preview_bg;
                    }
                    if toggle_btn(ui, t, self.preview_ctx, "↔ ±1s").on_hover_text("Pre-roll 1.2s before and 0.8s after segment").clicked() {
                        self.preview_ctx = !self.preview_ctx;
                    }
                });
            });
            ui.add_space(6.0);

            // Strict 16:9 video canvas
            let avail_w = ui.available_width().max(260.0);
            let mon_msg = if self.video.is_empty() {
                "No video loaded"
            } else {
                "Select a segment to load frame"
            };
            paint_video_player_box(ui, self.video_tex.as_ref(), avail_w, 220.0, mon_msg);

            // Segment info + visual Slot vs Dub length meter
            if let Some(seg) = &sel_seg {
                ui.add_space(4.0);
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(1.0, t.line))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(bold_text(&format!("#{} [{}] {}", seg.id_str(), speaker_label(&seg.speaker, &self.speakers_info), seg.time), 11.5));
                        ui.label(RichText::new(format!("Orig: {}", if seg.src.is_empty() { "—" } else { &seg.src })).small().color(t.muted));
                        ui.label(RichText::new(format!("Hindi: {}", if seg.hindi.is_empty() { "—" } else { &seg.hindi })).small());

                        let d = delivery_info(seg);
                        let scale = d.slot.max(d.dub).max(0.1) as f32;
                        let (mrect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 10.0), Sense::hover());
                        ui.painter().rect(mrect, CornerRadius::ZERO, t.sunken, Stroke::new(1.0, t.line), egui::StrokeKind::Inside);
                        let slot_w = ((d.slot as f32 / scale).clamp(0.0, 1.0)) * mrect.width();
                        ui.painter().rect_filled(
                            Rect::from_min_size(mrect.min, Vec2::new(slot_w, mrect.height())),
                            CornerRadius::ZERO,
                            t.line,
                        );
                        if d.dub > 0.0 {
                            let dub_w = ((d.dub as f32 / scale).clamp(0.0, 1.0)) * mrect.width();
                            let col = if d.kind == DeliveryKind::Overrun { t.danger } else { t.ink };
                            ui.painter().rect_filled(
                                Rect::from_min_size(Pos2::new(mrect.min.x, mrect.min.y + 2.0), Vec2::new(dub_w, mrect.height() - 4.0)),
                                CornerRadius::ZERO,
                                col,
                            );
                        }
                        if let Ok(ck) = self.media.clock.lock() {
                            if ck.playing && ck.target == PlayTarget::Monitor {
                                let pre = if self.preview_ctx && self.mon_mode == MonMode::Dub && !seg.dub_audio.is_empty() {
                                    seg.start.min(1.2)
                                } else {
                                    0.0
                                };
                                let rel = (ck.elapsed - pre).max(0.0) as f32;
                                let cx = mrect.min.x + ((rel / scale).clamp(0.0, 1.0)) * mrect.width();
                                ui.painter().line_segment([Pos2::new(cx, mrect.min.y), Pos2::new(cx, mrect.max.y)], Stroke::new(2.0, t.invert_bg));
                            }
                        }
                        ui.label(RichText::new(format!("Pos {:.2}s–{:.2}s (Slot {:.2}s) · {}", seg.start, seg.end, d.slot, d.label)).small().color(t.muted));
                    });
            } else {
                ui.add_space(4.0);
                egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(8, 5)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Select any segment to preview picture & lip-sync.").small().color(t.muted));
                });
            }

            ui.add_space(6.0);
            let mon_playing = self.media.clock.lock().map(|c| c.playing && c.target == PlayTarget::Monitor).unwrap_or(false);
            let sid = self.selected_id.clone();
            let cols = if mon_playing { 4.0 } else { 3.0 };
            let btn_w = ((avail_w - (cols - 1.0) * 8.0) / cols).max(64.0);
            ui.horizontal(|ui| {
                if icon_btn_sized(ui, t, btn_w, BtnIcon::Play, true, "Preview").clicked() {
                    if let Some(id) = sid.as_deref() {
                        self.preview_segment(id, None, ctx);
                    }
                }
                if icon_btn_sized(ui, t, btn_w, BtnIcon::Play, false, "Orig").clicked() {
                    if let Some(id) = sid.as_deref() {
                        self.preview_segment(id, Some(MonMode::Orig), ctx);
                    }
                }
                if icon_btn_sized(ui, t, btn_w, BtnIcon::Play, false, "Dub").clicked() {
                    if let Some(id) = sid.as_deref() {
                        self.preview_segment(id, Some(MonMode::Dub), ctx);
                    }
                }
                if mon_playing && icon_btn_sized(ui, t, btn_w, BtnIcon::Stop, false, "Stop").clicked() {
                    self.media.stop();
                }
            });
        });

        // Full-width horizontal divider seam between Monitor and Inspector
        let (sep_rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
        ui.painter().rect_filled(sep_rect, CornerRadius::ZERO, t.line);

        // Bottom section: Segment Inspector (1-to-1 full-width 4-column grid + 4-button bar)
        egui::ScrollArea::vertical()
            .id_salt("insp_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Frame::NONE.inner_margin(Margin::symmetric(12, 10)).show(ui, |ui| {
                    let iw = ui.available_width();
                    ui.set_width(iw);
                    ui.horizontal(|ui| {
                        let title = self.selected_id.as_ref().map(|i| format!("Segment #{i}")).unwrap_or_else(|| "Segment Inspector".to_owned());
                        ui.label(bold_text(&title, 13.0));
                        if let Some(seg) = &sel_seg {
                            let d = delivery_info(seg);
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(7, 2)).show(ui, |ui| {
                                    ui.label(RichText::new(if d.dub > 0.0 { format!("{:.2}s / {:.2}s · {}", d.dub, d.slot, d.label) } else { format!("Slot {:.2}s", d.slot) }).small().color(t.muted));
                                });
                            });
                        }
                    });
                    if sel_seg.is_none() {
                        ui.add_space(4.0);
                        ui.label(RichText::new("Click any line in the stage table to edit timestamps, translation, speed, or re-dub.").small().color(t.muted));
                        return;
                    }
                    ui.add_space(6.0);
                    let col_w = ((iw - 24.0) / 4.0).max(58.0);
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            field_label(ui, t, "START (S)");
                            ui.add_sized([col_w, 30.0], egui::DragValue::new(&mut self.insp_start).speed(0.05).fixed_decimals(2));
                        });
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            field_label(ui, t, "END (S)");
                            ui.add_sized([col_w, 30.0], egui::DragValue::new(&mut self.insp_end).speed(0.05).fixed_decimals(2));
                        });
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            field_label(ui, t, "SPEAKER");
                            let all_spks = self.all_speaker_codes();
                            let spk_lbl = speaker_label(&self.insp_speaker, &self.speakers_info);
                            bounded_combo(ui, "insp_spk_combo", col_w, &spk_lbl, |ui| {
                                for sp in &all_spks {
                                    ui.selectable_value(&mut self.insp_speaker, sp.clone(), speaker_label(sp, &self.speakers_info));
                                }
                            });
                        });
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            field_label(ui, t, "SPEED (X)");
                            ui.add_sized([col_w, 30.0], egui::DragValue::new(&mut self.insp_speed).range(0.55..=1.75).speed(0.05).fixed_decimals(2));
                        });
                    });

                    ui.add_space(6.0);
                    field_label(ui, t, "ORIGINAL DIALOGUE");
                    ui.add(TextEdit::multiline(&mut self.insp_src).desired_rows(2).desired_width(iw));

                    ui.add_space(5.0);
                    field_label(ui, t, "HINGLISH → HINDI (LIVE)");
                    if ui.add(TextEdit::singleline(&mut self.insp_roman).desired_width(iw).hint_text("kya tum theek ho → क्या तुम ठीक हो")).changed() {
                        self.insp_hi = to_devanagari_text(&self.insp_roman);
                    }

                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        field_label(ui, t, "HINDI TRANSLATION (TYPE ENGLISH + SPACE)");
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let lbl = if self.quillpad { "अ Quillpad: ON" } else { "अ Quillpad: OFF" };
                            if toggle_btn(ui, t, self.quillpad, lbl).clicked() {
                                self.quillpad = !self.quillpad;
                            }
                        });
                    });
                    let mut hi_buf = std::mem::take(&mut self.insp_hi);
                    let hi_id = ui.make_persistent_id("insp_hi_ta");
                    self.hindi_textedit(ui, hi_id, &mut hi_buf, 2, iw, "Type Hinglish e.g. kya haal hai + Space → क्या हाल है");
                    self.insp_hi = hi_buf;

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.add_sized([col_w, 32.0], egui::Button::new(bold_text("Save", 12.5).color(t.invert_fg)).fill(t.invert_bg).stroke(Stroke::new(1.0, t.invert_bg))).clicked() {
                            self.save_inspector(None, ctx);
                        }
                        if ui.add_sized([col_w, 32.0], egui::Button::new(bold_text("Stretch Audio", 12.5))).clicked() {
                            if let Some(lid) = self.save_inspector(None, ctx) {
                                self.pill_text = format!("Stretching #{lid}...");
                                self.run_op(json!({ "op": "stretch_segment", "project": self.project, "line_id": lid, "factor": self.insp_speed }), ctx);
                            }
                        }
                        if ui.add_sized([col_w, 32.0], egui::Button::new(bold_text("Re-dub Now", 12.5))).clicked() {
                            if let Some(lid) = self.save_inspector(None, ctx) {
                                self.pill_text = format!("Re-dubbing #{lid}...");
                                self.run_op(json!({ "op": "line_audio", "project": self.project, "line_id": lid, "hindi": self.insp_hi, "speed": self.insp_speed }), ctx);
                            }
                        }
                        if ui.add_sized([col_w, 32.0], egui::Button::new(bold_text("+ Queue", 12.5))).clicked() {
                            self.save_inspector(Some("queued"), ctx);
                        }
                    });
                });
            });
    }

    fn save_inspector(&mut self, status_override: Option<&str>, ctx: &egui::Context) -> Option<String> {
        let id = self.selected_id.clone()?;
        let mut st_val = String::new();
        if let Some(seg) = self.lines.iter_mut().find(|l| l.id_str() == id) {
            seg.start = self.insp_start;
            seg.end = self.insp_end;
            seg.speed = self.insp_speed;
            seg.speaker = self.insp_speaker.clone();
            seg.src = self.insp_src.clone();
            seg.hindi = self.insp_hi.clone();
            if let Some(st) = status_override {
                seg.status = st.to_owned();
            }
            st_val = seg.status.clone();
        }
        self.run_op(
            json!({
                "op": "update_segment",
                "project": self.project,
                "line_id": id,
                "start": self.insp_start,
                "end": self.insp_end,
                "speaker": self.insp_speaker,
                "src_text": self.insp_src,
                "hi_text": self.insp_hi,
                "status": st_val,
            }),
            ctx,
        );
        Some(id)
    }

    fn all_speaker_codes(&self) -> Vec<String> {
        let mut set: Vec<String> = Vec::new();
        for s in &self.speakers {
            if !set.contains(s) { set.push(s.clone()); }
        }
        for l in &self.lines {
            if !l.speaker.is_empty() && !set.contains(&l.speaker) {
                set.push(l.speaker.clone());
            }
        }
        if set.is_empty() { set.push("S1".to_owned()); }
        set
    }

    fn stage1_track_path(&self, trk: Stage1Track) -> Option<PathBuf> {
        let p = match trk {
            Stage1Track::Orig => {
                if !self.source_audio.is_empty() {
                    &self.source_audio
                } else {
                    &self.video
                }
            }
            Stage1Track::Vocals => &self.vocals_audio,
            Stage1Track::Bg => &self.bg_audio,
        };
        if p.is_empty() { None } else { Some(PathBuf::from(p)) }
    }

    fn start_stage1_play(&mut self, trk: Stage1Track, ctx: &egui::Context) {
        self.s1_track = trk;
        if self.s1_seek >= (self.s1_dur - 0.1).max(0.1) && self.s1_dur > 0.2 {
            self.s1_seek = 0.0;
        }
        let dur_opt = if self.s1_dur > 0.0 { Some((self.s1_dur - self.s1_seek).max(0.25)) } else { None };
        let label = match trk {
            Stage1Track::Orig => "Original Audio",
            Stage1Track::Vocals => "Separated Vocals",
            Stage1Track::Bg => "Background Only",
        }
        .to_owned();

        if self.s1_with_video && !self.video.is_empty() {
            let track_path = match trk {
                Stage1Track::Vocals if !self.vocals_audio.is_empty() => Some(PathBuf::from(&self.vocals_audio)),
                Stage1Track::Bg if !self.bg_audio.is_empty() => Some(PathBuf::from(&self.bg_audio)),
                Stage1Track::Orig if !self.source_audio.is_empty() => Some(PathBuf::from(&self.source_audio)),
                _ => None,
            };
            self.media.play_video_with_audio(
                Some(PathBuf::from(&self.video)),
                None,
                track_path,
                self.s1_seek,
                0.0,
                0.0,
                dur_opt,
                1.0,
                0.0,
                label,
                PlayTarget::Stage1,
                ctx.clone(),
            );
        } else if let Some(tp) = self.stage1_track_path(trk) {
            let end_opt = if self.s1_dur > 0.0 { Some(self.s1_dur) } else { None };
            self.media.play_audio_only(tp, self.s1_seek, end_opt, label, PlayTarget::Stage1, ctx.clone());
        }
    }

    fn stop_stage1_play(&mut self) {
        if let Ok(ck) = self.media.clock.lock() {
            if ck.playing && ck.target == PlayTarget::Stage1 {
                let max_d = if self.s1_dur > 0.0 { self.s1_dur } else { f64::INFINITY };
                self.s1_seek = (ck.start_sec + ck.elapsed).clamp(0.0, max_d);
            }
        }
        self.media.stop();
    }

    fn render_stage_progress_banner(&mut self, ui: &mut Ui, t: &Tokens) {
        if !self.busy && self.stage_activity.is_empty() {
            return;
        }
        let avail_w = ui.available_width();
        let inner_w = (avail_w - 24.0).max(260.0);
        let pct = self.prog_pct.clamp(0.0, 100.0);
        let mut clear_banner = false;
        egui::Frame::NONE
            .fill(t.chip)
            .stroke(Stroke::new(1.0, if self.busy { t.line_strong } else { t.line }))
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                ui.horizontal(|ui| {
                    ui.set_width(inner_w);
                    let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().rect_filled(dot_r, CornerRadius::ZERO, if self.busy { t.invert_bg } else { t.good });
                    ui.label(bold_text(&self.pill_text, 12.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !self.busy && ui.add_sized([22.0, 20.0], egui::Button::new(bold_text("✕", 11.0))).clicked() {
                            clear_banner = true;
                        }
                        ui.label(bold_text(&format!("{pct:.0}%"), 12.0).color(t.muted));
                    });
                });
                ui.add_space(5.0);
                let (bar_r, _) = ui.allocate_exact_size(Vec2::new(inner_w, 6.0), Sense::hover());
                ui.painter().rect_filled(bar_r, CornerRadius::ZERO, if t.dark { Color32::from_gray(32) } else { t.line });
                let fill_w = (pct / 100.0) * bar_r.width();
                if fill_w > 0.5 {
                    ui.painter().rect_filled(Rect::from_min_size(bar_r.min, Vec2::new(fill_w, 6.0)), CornerRadius::ZERO, t.invert_bg);
                }
                if !self.stage_activity.is_empty() {
                    ui.add_space(5.0);
                    let last_idx = self.stage_activity.len() - 1;
                    for (idx, step_line) in self.stage_activity.iter().enumerate() {
                        let is_curr = self.busy && idx == last_idx;
                        let prefix = if is_curr { "→" } else { "✓" };
                        let col = if is_curr { t.ink } else { t.muted };
                        ui.add_sized(
                            [inner_w, 16.0],
                            egui::Label::new(
                                RichText::new(format!("{prefix} {step_line}"))
                                    .font(egui::FontId::monospace(11.5))
                                    .color(col),
                            )
                            .truncate(),
                        );
                    }
                }
            });
        if clear_banner {
            self.stage_activity.clear();
        }
        ui.add_space(6.0);
    }

    // ===================================================================== STAGE 1
    fn render_stage_1(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        let is_s1_playing = self
            .media
            .clock
            .lock()
            .map(|ck| ck.playing && ck.target == PlayTarget::Stage1)
            .unwrap_or(false);

        ui.horizontal(|ui| {
            ui.heading("Stage 1 — Input Video & Audio Separation");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if primary_btn(ui, t, "2. Separate Vocals & Background").clicked() {
                    self.run_stage("separate", json!({}), ctx);
                }
                if ui.button("1. Extract Audio from Video").clicked() {
                    self.run_stage("probe", json!({}), ctx);
                }
            });
        });
        ui.label(RichText::new("Separates video audio into Vocals Only (clean transcription & cloning) and Background Only (music + SFX kept intact).").small().color(t.muted));
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);

        let stage_avail_h = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt(("stage_scroll", &self.project, 1usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let outer_w = (ui.available_width() - 18.0).max(460.0);
                let card_inner_w = (outer_w - 28.0).max(420.0);
                // Unified Video + Audio Player (controls & syncs all Stage 1 tracks together)
                if !self.video.is_empty() || !self.source_audio.is_empty() {
                    egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
                        ui.set_width(card_inner_w);
                        let track_tabs = [
                            (Stage1Track::Orig, "Original Audio", true),
                            (Stage1Track::Vocals, "Separated Vocals", !self.vocals_audio.is_empty()),
                            (Stage1Track::Bg, "Background Only", !self.bg_audio.is_empty()),
                        ];
                        let mut next_track: Option<Stage1Track> = None;
                        let mut toggle_video = false;
                        let vid_lbl = if self.s1_with_video { "Video: ON" } else { "Video: OFF" };
                        let render_tracks = |ui: &mut Ui, next_track: &mut Option<Stage1Track>| {
                            for (trk, lbl, enabled) in track_tabs {
                                ui.add_enabled_ui(enabled, |ui| {
                                    if toggle_btn(ui, t, self.s1_track == trk, lbl).clicked() {
                                        *next_track = Some(trk);
                                    }
                                });
                            }
                        };
                        let render_vid_btn = |ui: &mut Ui, toggle_video: &mut bool| {
                            ui.add_enabled_ui(!self.video.is_empty(), |ui| {
                                if toggle_btn(ui, t, self.s1_with_video, vid_lbl)
                                    .on_hover_text("Link video picture with active audio track")
                                    .clicked()
                                {
                                    *toggle_video = true;
                                }
                            });
                        };
                        if card_inner_w >= 500.0 {
                            ui.horizontal(|ui| {
                                ui.set_width(card_inner_w);
                                render_tracks(ui, &mut next_track);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    render_vid_btn(ui, &mut toggle_video);
                                });
                            });
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                render_tracks(ui, &mut next_track);
                                render_vid_btn(ui, &mut toggle_video);
                            });
                        }
                        if let Some(trk) = next_track {
                            self.s1_track = trk;
                            if is_s1_playing {
                                self.start_stage1_play(trk, ctx);
                            }
                        }
                        if toggle_video {
                            self.s1_with_video = !self.s1_with_video;
                            if is_s1_playing {
                                self.start_stage1_play(self.s1_track, ctx);
                            }
                        }
                        if self.s1_with_video && !self.video.is_empty() {
                            ui.add_space(6.0);
                            let max_h = (stage_avail_h * 0.68).clamp(320.0, 620.0);
                            paint_video_player_box(ui, self.video_tex.as_ref(), card_inner_w, max_h, "");
                        }
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            let track_ready = self.stage1_track_path(self.s1_track).is_some() || !self.video.is_empty();
                            if is_s1_playing {
                                if icon_btn(ui, t, BtnIcon::Pause, true, "Pause").clicked() {
                                    self.stop_stage1_play();
                                }
                            } else {
                                ui.add_enabled_ui(track_ready, |ui| {
                                    if icon_btn(ui, t, BtnIcon::Play, true, "Play").clicked() {
                                        self.start_stage1_play(self.s1_track, ctx);
                                    }
                                });
                            }
                            if icon_btn(ui, t, BtnIcon::Stop, false, "Stop").clicked() {
                                self.media.stop();
                                self.s1_seek = 0.0;
                                if !self.video.is_empty() {
                                    self.media.seek_frame(PathBuf::from(&self.video), 0.0, PlayTarget::Stage1, ctx.clone());
                                }
                            }
                            let max_d = self.s1_dur.max(1.0);
                            let mut seek_val = self.s1_seek.clamp(0.0, max_d);
                            let cur_s = self.s1_seek.max(0.0);
                            let tot_s = self.s1_dur.max(0.0);
                            let time_lbl = format!(
                                "{}:{:02} / {}:{:02}",
                                (cur_s as u64) / 60,
                                (cur_s as u64) % 60,
                                (tot_s as u64) / 60,
                                (tot_s as u64) % 60,
                            );
                            let seek_w = (ui.available_width() - 80.0).max(120.0);
                            if paint_seek_bar(ui, t, &mut seek_val, max_d, seek_w) {
                                self.s1_seek = seek_val;
                                if is_s1_playing {
                                    self.start_stage1_play(self.s1_track, ctx);
                                } else if !self.video.is_empty() {
                                    self.media.seek_frame(PathBuf::from(&self.video), self.s1_seek, PlayTarget::Stage1, ctx.clone());
                                }
                            }
                            ui.label(RichText::new(time_lbl).small().color(t.muted));
                        });
                    });
                    ui.add_space(10.0);
                }

                let tracks = [
                    ("Original Audio", self.source_audio.clone(), Stage1Track::Orig, "Not extracted yet — click \"1. Extract Audio from Video\"."),
                    ("Separated Vocals (AI)", self.vocals_audio.clone(), Stage1Track::Vocals, "Not separated yet — click \"2. Separate Vocals & Background\"."),
                    ("Background Only (No Vocals)", self.bg_audio.clone(), Stage1Track::Bg, "Not separated yet."),
                ];
                let mut s1_card_act: Option<Option<Stage1Track>> = None;
                for (title, path, trk, empty_msg) in tracks {
                    let is_active = self.s1_track == trk;
                    let track_playing = is_s1_playing && is_active;
                    egui::Frame::NONE
                        .fill(t.chip)
                        .stroke(Stroke::new(1.0, if is_active { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.set_width(card_inner_w);
                            ui.horizontal(|ui| {
                                ui.set_width(card_inner_w);
                                ui.label(bold_text(title, 13.0));
                                if is_active {
                                    ui.add_space(6.0);
                                    ui.label(RichText::new(if track_playing { "Playing" } else { "Active Track" }).small().color(t.muted));
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if !path.is_empty() {
                                        if track_playing {
                                            if icon_btn(ui, t, BtnIcon::Stop, true, "Stop").clicked() {
                                                s1_card_act = Some(None);
                                            }
                                        } else if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                            s1_card_act = Some(Some(trk));
                                        }
                                    }
                                });
                            });
                            ui.add_space(4.0);
                            let display_txt = if path.is_empty() { empty_msg } else { path.as_str() };
                            ui.add_sized([card_inner_w, 18.0], egui::Label::new(RichText::new(display_txt).small().color(t.muted)).truncate());
                        });
                    ui.add_space(10.0);
                }
                if let Some(act) = s1_card_act {
                    match act {
                        None => self.stop_stage1_play(),
                        Some(trk) => self.start_stage1_play(trk, ctx),
                    }
                }
            });
    }

    // ===================================================================== STAGE 2
    fn render_stage_2(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.heading(format!("Stage 2 — Transcribe & Manual Segmentation ({} lines)", self.lines.len()));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if primary_btn(ui, t, "Transcribe All Audio").clicked() {
                    let m = self.s2_asr_model.clone();
                    let l = self.language.clone();
                    self.run_stage("extract", json!({ "asr_model": m, "source_lang": l }), ctx);
                }
                let asr_lbl = match self.s2_asr_model.as_str() {
                    "openai/whisper-medium" => "Whisper medium",
                    "openai/whisper-small" => "Whisper small",
                    _ => "Whisper large-v3",
                };
                bounded_combo(ui, "s2_asr_combo", 165.0, asr_lbl, |ui| {
                    ui.selectable_value(&mut self.s2_asr_model, "openai/whisper-large-v3".to_owned(), "Whisper large-v3");
                    ui.selectable_value(&mut self.s2_asr_model, "openai/whisper-medium".to_owned(), "Whisper medium");
                    ui.selectable_value(&mut self.s2_asr_model, "openai/whisper-small".to_owned(), "Whisper small");
                });
                if !self.deleted_lines.is_empty() {
                    let lbl = format!("Deleted ({})", self.deleted_lines.len());
                    if toggle_btn(ui, t, self.show_deleted, &lbl).clicked() {
                        self.show_deleted = !self.show_deleted;
                    }
                    if let Some(last) = self.deleted_lines.first().cloned() {
                        if ui.button(format!("↩ Undo #{}", last.id_str())).clicked() {
                            self.run_op(json!({ "op": "restore_segment", "project": self.project, "line_id": last.id_str() }), ctx);
                        }
                    }
                }
            });
        });
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);

        // Deleted rows drawer
        if self.show_deleted && !self.deleted_lines.is_empty() {
            ui.add_space(4.0);
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::same(8)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.strong(format!("Deleted Rows ({})", self.deleted_lines.len()));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary_btn(ui, t, "↩ Restore All").clicked() {
                            self.run_op(json!({ "op": "restore_segment", "project": self.project, "line_id": "all" }), ctx);
                        }
                    });
                });
                egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                    let items = self.deleted_lines.clone();
                    for d in items {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("#{} ({})", d.id_str(), d.time)).strong().small());
                            let preview = if !d.src.is_empty() { &d.src } else if !d.hindi.is_empty() { &d.hindi } else { "(empty)" };
                            ui.label(RichText::new(preview).small().color(t.muted));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("↩ Restore").clicked() {
                                    self.run_op(json!({ "op": "restore_segment", "project": self.project, "line_id": d.id_str() }), ctx);
                                }
                            });
                        });
                    }
                });
            });
        }

        ui.add_space(8.0);
        egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
            let cw = ui.available_width();
            ui.set_width(cw);
            ui.label(bold_text("+ Add Manual Segment (for dialogue missed by AI)", 12.5));
            ui.add_space(6.0);
            let txt_w = (cw - 300.0).max(160.0);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(72.0);
                    field_label(ui, t, "START (S)");
                    ui.add_sized([72.0, 26.0], egui::DragValue::new(&mut self.s2_new_s).speed(0.05).fixed_decimals(2));
                });
                ui.vertical(|ui| {
                    ui.set_width(72.0);
                    field_label(ui, t, "END (S)");
                    ui.add_sized([72.0, 26.0], egui::DragValue::new(&mut self.s2_new_e).speed(0.05).fixed_decimals(2));
                });
                ui.vertical(|ui| {
                    ui.set_width(txt_w);
                    field_label(ui, t, "ORIGINAL TEXT (OPTIONAL)");
                    ui.add_sized([txt_w, 26.0], TextEdit::singleline(&mut self.s2_new_t).hint_text("Leave blank to transcribe slice"));
                });
                ui.with_layout(Layout::right_to_left(Align::BOTTOM), |ui| {
                    if primary_btn(ui, t, "+ Add & Extract").clicked() {
                        let txt = self.s2_new_t.trim().is_owned_nonempty();
                        self.pending_reload = true;
                        self.pill_text = "Adding segment...".to_owned();
                        self.run_op(
                            json!({
                                "op": "extract_segment",
                                "project": self.project,
                                "start": self.s2_new_s,
                                "end": self.s2_new_e,
                                "separate": true,
                                "transcribe": !txt,
                            }),
                            ctx,
                        );
                    }
                });
            });
        });

        ui.add_space(10.0);
        let mut actions: Vec<(usize, Value)> = Vec::new();
        let mut del_id: Option<String> = None;
        let mut click_id: Option<String> = None;
        let mut play_id: Option<String> = None;

        let outer_w = ui.available_width();
        let total_w = (outer_w - 18.0).max(520.0);
        let text_w = (total_w - 406.0).max(200.0);

        // Sticky Header pinned above table scroll
        egui::Frame::NONE
            .fill(t.chip)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width((outer_w - 20.0).max(520.0));
                ui.horizontal(|ui| {
                    th_label(ui, 40.0, t, "#");
                    th_label(ui, 72.0, t, "START");
                    th_label(ui, 72.0, t, "END");
                    th_label(ui, text_w, t, "ORIGINAL DIALOGUE");
                    th_label(ui, 188.0, t, "ACTIONS");
                });
            });

        egui::ScrollArea::vertical()
            .id_salt(("stage_scroll", &self.project, 2usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (idx, line) in self.lines.iter_mut().enumerate() {
                    let lid = line.id_str();
                    let is_sel = self.selected_id.as_deref() == Some(lid.as_str());
                    let bg = if is_sel { t.chip } else { t.panel };
                    let mut child_acted = false;
                    let resp = egui::Frame::NONE
                        .fill(bg)
                        .stroke(Stroke::new(1.0, if is_sel { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(10, 10))
                        .show(ui, |ui| {
                            ui.set_width(total_w);
                            ui.horizontal_top(|ui| {
                                ui.add_sized([40.0, 30.0], egui::Label::new(bold_text(&format!("#{lid}"), 12.5)));
                                if ui.add_sized([72.0, 30.0], egui::DragValue::new(&mut line.start).speed(0.05).fixed_decimals(2)).hovered() {
                                    child_acted = true;
                                }
                                if ui.add_sized([72.0, 30.0], egui::DragValue::new(&mut line.end).speed(0.05).fixed_decimals(2)).hovered() {
                                    child_acted = true;
                                }
                                let src_id = ui.make_persistent_id(("s2_src", idx, &lid));
                                if ui.add(TextEdit::multiline(&mut line.src).id(src_id).desired_rows(2).desired_width(text_w)).hovered() {
                                    child_acted = true;
                                }
                                ui.vertical(|ui| {
                                    ui.set_min_width(188.0);
                                    ui.horizontal(|ui| {
                                        if ui.button("Save").clicked() {
                                            child_acted = true;
                                            actions.push((0, json!({
                                                "op": "update_segment", "project": self.project, "line_id": lid,
                                                "start": line.start, "end": line.end, "src_text": line.src,
                                            })));
                                        }
                                        if ui.button("Split").clicked() {
                                            child_acted = true;
                                            actions.push((0, json!({ "op": "split_segment", "project": self.project, "line_id": lid })));
                                        }
                                        if ui.button("ASR").clicked() {
                                            child_acted = true;
                                            actions.push((0, json!({ "op": "extract_segment", "project": self.project, "line_id": lid, "separate": true, "transcribe": true })));
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                            child_acted = true;
                                            play_id = Some(lid.clone());
                                        }
                                        if paint_trash_btn(ui, t, "Delete row (can be restored)").clicked() {
                                            child_acted = true;
                                            del_id = Some(lid.clone());
                                        }
                                    });
                                });
                            });
                        })
                        .response;
                    if row_background_clicked(ui, resp.rect, child_acted) {
                        click_id = Some(lid);
                    }
                    ui.add_space(1.0);
                }
            });

        if let Some(id) = del_id {
            if let Some(pos) = self.lines.iter().position(|l| l.id_str() == id) {
                let rem = self.lines.remove(pos);
                self.deleted_lines.insert(
                    0,
                    DeletedLine {
                        id: rem.id,
                        time: rem.time,
                        start: rem.start,
                        end: rem.end,
                        speaker: rem.speaker,
                        src: rem.src,
                        hindi: rem.hindi,
                        english: rem.english,
                    },
                );
                if self.selected_id.as_deref() == Some(id.as_str()) {
                    self.selected_id = self.lines.first().map(|l| l.id_str());
                }
            }
            self.pill_text = format!("Deleted #{id}");
            self.run_op(json!({ "op": "delete_segment", "project": self.project, "line_id": id }), ctx);
        } else if let Some(id) = play_id {
            self.preview_segment(&id, Some(MonMode::Orig), ctx);
        } else if let Some(id) = click_id {
            self.select_segment(&id, true, ctx);
        }
        for (_, spec) in actions {
            self.run_op(spec, ctx);
        }
    }

    // ===================================================================== STAGE 3
    fn render_stage_3(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        // ONE page scroll for the whole stage (header, tabs, roster/editor/lines).
        egui::ScrollArea::vertical()
            .id_salt(("stage3_page_scroll", &self.project))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                self.render_stage_3_inner(ui, t, ctx);
                ui.add_space(24.0);
            });
    }

    fn render_stage_3_inner(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        let spk_keys = self.all_speaker_codes();
        let candidate_faces = load_candidate_faces(&self.project);
        ui.horizontal_wrapped(|ui| {
            // the selected speaker's face, when the face pass (or the editor) gave us one
            let avatar = speaker_avatar_path(&self.speakers_info, &candidate_faces, &self.selected_speaker);
            if !avatar.is_empty() {
                speaker_face_image(ui, &avatar, &self.selected_speaker, 38.0, t);
            }
            ui.heading(format!("Stage 3 — Speakers, Gender & Voice Cast ({} speakers)", spk_keys.len()));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if primary_btn(ui, t, "2. Build Voice References").clicked() {
                    self.run_stage("refs", json!({}), ctx);
                }
                if ui.button("1. Detect Speakers").clicked() {
                    self.run_stage("diarize", json!({}), ctx);
                }
                if !self.project.is_empty() && ui.button("3. Find Faces").clicked() {
                    self.run_op(json!({ "op": "faces", "project": self.project.clone() }), ctx);
                }
                if !self.project.is_empty()
                    && ui.button("Refresh").on_hover_text("Reload cast, faces and lines from the project").clicked()
                {
                    self.run_op(json!({ "op": "script", "project": self.project.clone() }), ctx);
                }
            });
        });
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);

        let q = self.spk_search.trim().to_ascii_lowercase();
        let matched: Vec<String> = spk_keys
            .iter()
            .filter(|s| q.is_empty() || speaker_label(s, &self.speakers_info).to_ascii_lowercase().contains(&q))
            .cloned()
            .collect();
        let active_list = if matched.is_empty() { &spk_keys } else { &matched };
        if self.selected_speaker.is_empty() || !spk_keys.contains(&self.selected_speaker) {
            if let Some(first) = active_list.first() {
                self.selected_speaker = first.clone();
            }
        } else if !q.is_empty() && !matched.contains(&self.selected_speaker) {
            if let Some(first) = matched.first() {
                self.selected_speaker = first.clone();
            }
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.add(TextEdit::singleline(&mut self.spk_search).desired_width(155.0).hint_text("Search speaker..."));
            let cur_spk_lbl = speaker_label(&self.selected_speaker, &self.speakers_info);
            bounded_combo(ui, "s3_spk_pick", 240.0, &cur_spk_lbl, |ui| {
                for s in active_list {
                    let cnt = self.speakers_info.get(s).map(|i| i.segments).unwrap_or(0);
                    ui.selectable_value(&mut self.selected_speaker, s.clone(), format!("{} ({cnt} lines)", speaker_label(s, &self.speakers_info)));
                }
            });
            ui.checkbox(&mut self.spk_filter_lines, "Filter lines by speaker");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if toggle_btn(ui, t, self.show_add_spk, if self.show_add_spk { "Close" } else { "+ New Speaker" }).clicked() {
                    self.show_add_spk = !self.show_add_spk;
                    if self.show_add_spk {
                        self.s3_tab = 1;
                    }
                }
            });
        });

        // Stage 3 has three views: cast/lines, speaker editor & faces, merge workflow.
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if toggle_btn(ui, t, self.s3_tab == 0, "Cast & Lines").clicked() {
                self.s3_tab = 0;
            }
            if toggle_btn(ui, t, self.s3_tab == 1, "Speaker Editor & Faces").clicked() {
                self.s3_tab = 1;
            }
            if toggle_btn(ui, t, self.s3_tab == 2, "Merge Speakers").clicked() {
                self.s3_tab = 2;
            }
            let hint = match self.s3_tab {
                0 => "Roster of every speaker, then assigned speakers per line",
                1 => "Large face picker, voice source and speaker settings",
                _ => "Consolidate duplicate speaker IDs for the same character",
            };
            ui.label(RichText::new(hint).small().color(t.muted));
        });

        // Roster belongs to Cast & Lines; editor/merge tabs get the page to themselves.
        if self.s3_tab == 0 {
        // Visible cast roster: every speaker with their face. Click a face card to select/edit.
        let roster_clicked = egui::Frame::NONE
            .fill(t.panel)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                let rw = (ui.available_width() - 2.0).max(280.0);
                ui.set_width(rw);
                let mut clicked: Option<String> = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(bold_text("SPEAKERS & FACES", 12.5).color(t.ink));
                    let sub = if q.is_empty() {
                        format!("{} cast member(s) · click a face card to select", spk_keys.len())
                    } else {
                        format!("{} of {} shown · click a face card to select", active_list.len(), spk_keys.len())
                    };
                    ui.label(RichText::new(sub).small().color(t.muted));
                });
                ui.add_space(4.0);
                if active_list.is_empty() {
                    ui.label(RichText::new("No speakers yet — run 1. Detect Speakers, then 3. Find Faces.").small().color(t.muted));
                }
                // Explicit rows: every cast member must be visible, not clipped off-screen.
                let per_row = (((rw - 4.0 + 8.0) / (156.0 + 8.0)).floor() as usize).max(1);
                for chunk in active_list.chunks(per_row) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        for s in chunk {
                            let info = self.speakers_info.get(s);
                            let sel = *s == self.selected_speaker;
                            let face = speaker_avatar_path(&self.speakers_info, &candidate_faces, s);
                            let cnt = self.lines.iter().filter(|l| l.speaker == *s).count();
                            let cnt = if cnt > 0 { cnt } else { info.map(|i| i.segments).unwrap_or(0) };
                            let base = match info {
                                Some(i) if !i.name.trim().is_empty() => format!("{} · {}", i.name.trim(), s),
                                _ => s.clone(),
                            };
                            let gender = info.map(|i| i.gender.as_str()).unwrap_or("");
                            let meta = if gender.is_empty() || gender == "unknown" {
                                format!("{cnt} lines")
                            } else {
                                format!("{cnt} lines · {gender}")
                            };
                            let card = egui::Frame::NONE
                                .fill(if sel { t.chip } else { t.panel })
                                .stroke(Stroke::new(if sel { 2.0 } else { 1.0 }, if sel { t.line_strong } else { t.line }))
                                .inner_margin(Margin::symmetric(7, 6))
                                .show(ui, |ui| {
                                    ui.set_min_width(142.0);
                                    ui.set_max_width(142.0);
                                    ui.horizontal(|ui| {
                                        speaker_face_image(ui, &face, s, 40.0, t);
                                        ui.vertical(|ui| {
                                            ui.add(egui::Label::new(bold_text(&base, 12.0).color(t.ink)).truncate());
                                            ui.label(RichText::new(&meta).small().color(t.muted));
                                        });
                                    });
                                });
                            let resp = ui
                                .interact(card.response.rect, ui.scope_id().with(("s3_roster_card", s)), Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            if resp.clicked() {
                                clicked = Some(s.clone());
                            }
                        }
                    });
                    ui.add_space(6.0);
                }
                clicked
            })
            .inner;
        if let Some(s) = roster_clicked {
            // Selecting a card for viewing/editing must not silently retarget a merge.
            self.selected_speaker = s;
        }
        } // s3_tab == 0 (Cast & Lines)

        if self.s3_tab == 2 {
            self.render_merge_speakers_tab(ui, t, ctx, &spk_keys, &candidate_faces);
            return;
        }

        let k = self.selected_speaker.clone();

        // Everything below through the editor is the dedicated Speaker Editor tab.
        if self.s3_tab == 1 {
        // Large selected-speaker face + face actions.
        if !self.selected_speaker.is_empty() && !self.project.is_empty() {
            let spk = self.selected_speaker.clone();
            let spk_avatar = speaker_avatar_path(&self.speakers_info, &candidate_faces, &spk);
            let spk_lines = self.lines.iter().filter(|l| l.speaker == spk).count();
            egui::Frame::NONE
                .fill(t.panel)
                .stroke(Stroke::new(1.0, t.line))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 2.0).max(280.0));
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            field_label(ui, t, "SELECTED SPEAKER FACE");
                            speaker_face_image(ui, &spk_avatar, &spk, 132.0, t);
                            ui.label(RichText::new(format!("{spk} · {spk_lines} lines")).small().color(t.muted));
                        });
                        ui.add_space(10.0);
                        ui.vertical(|ui| {
                            ui.label(bold_text("FACE ACTIONS", 12.0).color(t.ink));
                            ui.label(RichText::new("Use a clean, front-facing frame. Pick a larger candidate or any face group below.").small().color(t.muted));
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Capture at preview").clicked() {
                                    let tsec = if self.insp_start > 0.0 { self.insp_start } else { 0.0 };
                                    self.run_op(
                                        json!({ "op": "capture_face", "project": self.project.clone(),
                                                "speaker": spk.clone(), "time": tsec }),
                                        ctx,
                                    );
                                }
                                if ui.button("Face from file...").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("Image", &["jpg", "jpeg", "png", "webp"])
                                        .pick_file()
                                    {
                                        self.run_op(
                                            json!({ "op": "set_avatar", "project": self.project.clone(),
                                                    "speaker": spk.clone(), "image": p.display().to_string() }),
                                            ctx,
                                        );
                                    }
                                }
                                if ui.button("Use saved voice's face").clicked() {
                                    let saved = self
                                        .speakers_info
                                        .get(&spk)
                                        .map(|s| s.voice_profile.clone())
                                        .unwrap_or_default();
                                    if !saved.is_empty() {
                                        let stem = std::path::Path::new(&saved)
                                            .file_stem()
                                            .map(|s| s.to_string_lossy().to_string())
                                            .unwrap_or_default();
                                        let cand = root().join("voices").join(format!("{stem}.jpg"));
                                        if cand.is_file() {
                                            self.run_op(
                                                json!({ "op": "set_avatar", "project": self.project.clone(),
                                                        "speaker": spk.clone(),
                                                        "image": cand.display().to_string() }),
                                                ctx,
                                            );
                                        }
                                    }
                                }
                                if ui
                                    .button("Merge this speaker into another…")
                                    .on_hover_text("Open the Merge Speakers workflow with this speaker as the source")
                                    .clicked()
                                {
                                    self.s3_tab = 2;
                                    self.spk_merge_into.clear();
                                    self.spk_merge_armed = false;
                                }
                            });
                        });
                    });
                });
            ui.add_space(8.0);

            // Candidate faces found in this speaker's own lines: large cards, click one to use it.
            let cand_file = root()
                .join("dub_output")
                .join(&self.project)
                .join("avatars")
                .join("candidates.json");
            let mut cands: Vec<(String, String, f64)> = Vec::new();
            if let Ok(txt) = std::fs::read_to_string(&cand_file) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if let Some(arr) = v.get(&spk).and_then(|x| x.as_array()) {
                        for o in arr {
                            let cl = o
                                .get("group")
                                .or_else(|| o.get("cluster"))
                                .and_then(|c| c.as_str())
                                .unwrap_or("")
                                .to_owned();
                            let av = o.get("avatar").and_then(|a| a.as_str()).unwrap_or("");
                            let sh = o.get("share").and_then(|s| s.as_f64()).unwrap_or(0.0);
                            if !cl.is_empty() && !av.is_empty() && std::path::Path::new(av).is_file() {
                                cands.push((cl, av.to_owned(), sh));
                            }
                        }
                    }
                }
            }
            ui.add_space(8.0);
            egui::Frame::NONE
                .fill(t.panel)
                .stroke(Stroke::new(1.0, t.line))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 2.0).max(280.0));
                    ui.horizontal_wrapped(|ui| {
                        ui.label(bold_text(&format!("PICK A FACE FOR {spk}"), 12.5).color(t.ink));
                        ui.label(RichText::new("larger previews · click a face to assign it").small().color(t.muted));
                    });
                    ui.add_space(4.0);
                    if cands.is_empty() {
                        ui.label(RichText::new("No candidate faces for this speaker yet. Run 3. Find Faces, or pick any group below.").small().color(t.muted));
                    }
                    let mut picked: Option<String> = None;
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(10.0, 10.0);
                        for (cluster, path, share) in &cands {
                            let selected = self
                                .speakers_info
                                .get(&spk)
                                .map(|i| i.avatar_group == *cluster)
                                .unwrap_or(false);
                            let tip = format!("Use face group {cluster} for {spk} — {:.0}% match", share * 100.0);
                            let img = egui::Image::new(format!("file:///{}", path.replace('\\', "/")))
                                .fit_to_exact_size(Vec2::splat(108.0))
                                .sense(Sense::click());
                            egui::Frame::NONE
                                .fill(if selected { t.chip } else { t.panel })
                                .stroke(Stroke::new(if selected { 2.0 } else { 1.0 }, if selected { t.line_strong } else { t.line }))
                                .inner_margin(Margin::symmetric(8, 7))
                                .show(ui, |ui| {
                                    ui.set_min_width(124.0);
                                    ui.set_max_width(124.0);
                                    ui.vertical(|ui| {
                                        if ui.add(img).on_hover_text(tip).clicked() {
                                            picked = Some(cluster.clone());
                                        }
                                        ui.label(bold_text(cluster, 12.0));
                                        ui.label(
                                            RichText::new(format!("{:.0}% match", share * 100.0))
                                                .small()
                                                .color(t.muted),
                                        );
                                    });
                                });
                        }
                    });
                    if let Some(cluster) = picked {
                        self.run_op(
                            json!({ "op": "pick_face", "project": self.project.clone(),
                                    "speaker": spk.clone(), "cluster": cluster }),
                            ctx,
                        );
                    }
                });
        }

        // FACE GROUPS — every face cluster in the episode, with the speaker ids
        // it showed up in. If several speakers share one group, they look like
        // the same character (a split diarization), so the editor can merge them.
        if !self.project.is_empty() {
            let groups_file = root()
                .join("dub_output")
                .join(&self.project)
                .join("avatars")
                .join("groups.json");
            if let Ok(txt) = std::fs::read_to_string(&groups_file) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    let groups = v
                        .get("groups")
                        .and_then(|g| g.as_array())
                        .cloned()
                        .unwrap_or_default();
                    if !groups.is_empty() {
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(bold_text("ALL FACE GROUPS", 12.5).color(t.ink));
                            ui.label(
                                RichText::new(format!(
                                    "{} group(s) · same face = same speaker · click a face to give it to {}",
                                    groups.len(),
                                    speaker_label(&self.selected_speaker, &self.speakers_info)
                                ))
                                .small()
                                .color(t.muted),
                            );
                        });
                        ui.add_space(4.0);
                        let mut clicked_group: Option<String> = None;
                        egui::Frame::NONE
                            .fill(t.panel)
                            .stroke(Stroke::new(1.0, t.line))
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.set_width((ui.available_width() - 2.0).max(280.0));
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(10.0, 10.0);
                                    for g in &groups {
                                        let gid = g
                                            .get("id")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("")
                                            .to_owned();
                                        let cover = g
                                            .get("cover")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("")
                                            .to_owned();
                                        if gid.is_empty()
                                            || !std::path::Path::new(&cover).is_file()
                                        {
                                            continue;
                                        }
                                        let faces = g
                                            .get("faces")
                                            .and_then(|x| x.as_u64())
                                            .unwrap_or(0);
                                        let tags = g
                                            .get("speaker_counts")
                                            .and_then(|x| x.as_object())
                                            .map(|o| {
                                                o.iter()
                                                    .map(|(k, v)| {
                                                        format!(
                                                            "{}×{}",
                                                            k,
                                                            v.as_u64().unwrap_or(0)
                                                        )
                                                    })
                                                    .collect::<Vec<_>>()
                                                    .join("  ")
                                            })
                                            .unwrap_or_default();
                                        let selected = self
                                            .speakers_info
                                            .get(&self.selected_speaker)
                                            .map(|i| i.avatar_group == gid)
                                            .unwrap_or(false);
                                        let frame = egui::Frame::NONE
                                            .fill(if selected { t.chip } else { t.panel })
                                            .stroke(Stroke::new(if selected { 2.0 } else { 1.0 }, if selected { t.line_strong } else { t.line }))
                                            .inner_margin(Margin::symmetric(8, 7))
                                            .show(ui, |ui| {
                                                ui.set_min_width(126.0);
                                                ui.set_max_width(126.0);
                                                ui.vertical(|ui| {
                                                    ui.add(
                                                        egui::Image::new(format!(
                                                            "file:///{}",
                                                            cover.replace('\\', "/")
                                                        ))
                                                        .fit_to_exact_size(Vec2::splat(104.0)),
                                                    );
                                                    ui.label(
                                                        bold_text(&format!("{gid} · {faces} faces"), 12.0),
                                                    );
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(format!("speakers: {tags}"))
                                                                .small()
                                                                .color(t.muted),
                                                        )
                                                        .wrap(),
                                                    );
                                                });
                                            });
                                        let resp = ui
                                            .interact(
                                                frame.response.rect,
                                                ui.scope_id().with(("s3_face_group_card", &gid)),
                                                Sense::click(),
                                            )
                                            .on_hover_text(format!(
                                                "Use face group {gid} for {}",
                                                speaker_label(&self.selected_speaker, &self.speakers_info)
                                            ));
                                        if resp.clicked() {
                                            clicked_group = Some(gid);
                                        }
                                    }
                                });
                            });
                        if let Some(gid) = clicked_group {
                            if !self.selected_speaker.is_empty() {
                                self.run_op(
                                    json!({ "op": "pick_face", "project": self.project.clone(),
                                            "speaker": self.selected_speaker.clone(),
                                            "cluster": gid }),
                                    ctx,
                                );
                            }
                        }
                        // Same person split into two groups? Fold one into the other.
                        let ids: Vec<String> = groups
                            .iter()
                            .filter_map(|g| g.get("id").and_then(|x| x.as_str()).map(str::to_owned))
                            .collect();
                        if ids.len() > 1 {
                            if self.grp_merge_from.is_empty() || !ids.contains(&self.grp_merge_from) {
                                self.grp_merge_from = ids[0].clone();
                            }
                            if self.grp_merge_into.is_empty()
                                || !ids.contains(&self.grp_merge_into)
                                || self.grp_merge_into == self.grp_merge_from
                            {
                                if let Some(other) = ids.iter().find(|x| **x != self.grp_merge_from) {
                                    self.grp_merge_into = other.clone();
                                }
                            }
                            let from_lbl = self.grp_merge_from.clone();
                            let into_lbl = self.grp_merge_into.clone();
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("MERGE FACE GROUPS").small().color(t.muted));
                                bounded_combo(ui, "s3_grp_from", 72.0, &from_lbl, |ui| {
                                    for id in &ids {
                                        ui.selectable_value(&mut self.grp_merge_from, id.clone(), id);
                                    }
                                });
                                ui.label(RichText::new("into").small().color(t.muted));
                                bounded_combo(ui, "s3_grp_into", 72.0, &into_lbl, |ui| {
                                    for id in &ids {
                                        if *id != self.grp_merge_from {
                                            ui.selectable_value(&mut self.grp_merge_into, id.clone(), id);
                                        }
                                    }
                                });
                                if ui
                                    .button(format!("Merge {} into {}", self.grp_merge_from, self.grp_merge_into))
                                    .clicked()
                                {
                                    self.run_op(
                                        json!({ "op": "merge_face_groups", "project": self.project.clone(),
                                                "source": self.grp_merge_from.clone(),
                                                "target": self.grp_merge_into.clone() }),
                                        ctx,
                                    );
                                }
                            });
                        }
                    }
                }
            }
        }

        if self.show_add_spk {
            ui.add_space(4.0);
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::same(8)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Name:");
                    ui.add(TextEdit::singleline(&mut self.new_spk_name).desired_width(140.0).hint_text("e.g. Teacher"));
                    ui.label("Gender:");
                    let new_gen_lbl = self.new_spk_gen.clone();
                    bounded_combo(ui, "s3_new_gen", 100.0, &new_gen_lbl, |ui| {
                        for g in ["unknown", "male", "female", "child"] {
                            ui.selectable_value(&mut self.new_spk_gen, g.to_owned(), g);
                        }
                    });
                    ui.label("Voice:");
                    let new_vp_lbl = if self.new_spk_vp.is_empty() {
                        "Clone from video ref".to_owned()
                    } else {
                        self.new_spk_vp.clone()
                    };
                    bounded_combo(ui, "s3_new_vp", 180.0, &new_vp_lbl, |ui| {
                        ui.selectable_value(&mut self.new_spk_vp, String::new(), "Clone from video ref");
                        for vp in &self.voices {
                            ui.selectable_value(&mut self.new_spk_vp, vp.file.clone(), format!("Saved: {} ({})", vp.name, vp.gender));
                        }
                    });
                    if primary_btn(ui, t, "Create Speaker").clicked() {
                        self.show_add_spk = false;
                        self.run_op(
                            json!({
                                "op": "add_speaker",
                                "project": self.project,
                                "name": self.new_spk_name.trim(),
                                "gender": self.new_spk_gen,
                                "voice_profile": self.new_spk_vp,
                                "from_segment": self.selected_id.clone().unwrap_or_default(),
                            }),
                            ctx,
                        );
                        self.new_spk_name.clear();
                    }
                });
            });
        }

        // Active speaker editor (2-row labeled layout matching Dub Studio1)
        let k = self.selected_speaker.clone();
        if !k.is_empty() {
            let info = self.speakers_info.entry(k.clone()).or_default().clone();
            let mut name_edit = info.name.clone();
            let mut gen_edit = if info.gender.is_empty() { "unknown".to_owned() } else { info.gender.clone() };
            let mut vp_edit = info.voice_profile.clone();

            ui.add_space(6.0);
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
                let sw = ui.available_width();
                ui.set_width(sw);
                let name_w = (sw * 0.28).clamp(160.0, 260.0);
                let gen_w = 115.0;
                let vp_w = (sw - name_w - gen_w - if info.reference.is_empty() { 20.0 } else { 115.0 }).max(160.0);
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(name_w);
                        field_label(ui, t, &format!("CHARACTER NAME ({k} · {} LINES)", info.segments));
                        if ui.add_sized([name_w, 26.0], TextEdit::singleline(&mut name_edit).hint_text("e.g. Hero")).changed() {
                            self.speakers_info.entry(k.clone()).or_default().name = name_edit.clone();
                        }
                    });
                    ui.vertical(|ui| {
                        ui.set_width(gen_w);
                        field_label(ui, t, "GENDER");
                        let cur_gen = gen_edit.clone();
                        bounded_combo(ui, ("s3_gen", &k), gen_w, &cur_gen, |ui| {
                            for g in ["unknown", "male", "female", "child"] {
                                if ui.selectable_value(&mut gen_edit, g.to_owned(), g).clicked() {
                                    self.speakers_info.entry(k.clone()).or_default().gender = gen_edit.clone();
                                }
                            }
                        });
                    });
                    ui.vertical(|ui| {
                        ui.set_width(vp_w);
                        field_label(ui, t, "VOICE SOURCE");
                        let cur_vp = if vp_edit.is_empty() {
                            "Clone from video reference".to_owned()
                        } else {
                            vp_edit.clone()
                        };
                        bounded_combo(ui, ("s3_vp", &k), vp_w, &cur_vp, |ui| {
                            if ui.selectable_value(&mut vp_edit, String::new(), "Clone from video reference").clicked() {
                                self.speakers_info.entry(k.clone()).or_default().voice_profile.clear();
                            }
                            for vp in &self.voices {
                                if ui.selectable_value(&mut vp_edit, vp.file.clone(), format!("Saved: {} ({})", vp.name, vp.gender)).clicked() {
                                    self.speakers_info.entry(k.clone()).or_default().voice_profile = vp.file.clone();
                                }
                            }
                        });
                    });
                    if !info.reference.is_empty() {
                        ui.with_layout(Layout::right_to_left(Align::BOTTOM), |ui| {
                            if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                let p = PathBuf::from(&info.reference);
                                let d = probe_duration(&p);
                                self.media.play_audio_only(p, 0.0, if d > 0.0 { Some(d) } else { None }, format!("{k} ref"), PlayTarget::Monitor, ctx.clone());
                            }
                        });
                    }
                });
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if primary_btn(ui, t, "Save Speaker").clicked() {
                        self.run_op(json!({ "op": "update_speaker", "project": self.project, "speaker": k, "name": name_edit, "gender": gen_edit, "voice_profile": vp_edit }), ctx);
                    }
                    if ui.button("Browse Ref").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("Audio", &["wav", "mp3", "flac", "m4a", "ogg"]).pick_file() {
                            self.run_op(json!({ "op": "update_speaker", "project": self.project, "speaker": k, "reference": p.display().to_string() }), ctx);
                        }
                    }
                    if ui.button("Use Selected Seg").clicked() {
                        if let Some(sel) = &self.selected_id {
                            self.run_op(json!({ "op": "update_speaker", "project": self.project, "speaker": k, "from_segment": sel }), ctx);
                        }
                    }
                    if !info.reference.is_empty() && ui.button("Save to Library").clicked() {
                        let vname = if name_edit.trim().is_empty() { format!("{}_{k}", self.project) } else { name_edit.trim().to_owned() };
                        self.run_op(json!({ "op": "save_voice", "source": info.reference, "name": vname, "gender": gen_edit }), ctx);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if spk_keys.len() > 1 && danger_text_btn(ui, t, &format!("Remove {k}")).clicked() {
                            self.run_op(json!({ "op": "delete_speaker", "project": self.project, "speaker": k }), ctx);
                        }
                    });
                });
            });
        }

        ui.add_space(6.0);
        return;
        } // s3_tab == 1 (Speaker Editor & Faces)

        ui.add_space(10.0);
        let mut click_id: Option<String> = None;
        let mut play_id: Option<String> = None;
        let mut change_spk: Option<(String, String)> = None;

        let outer_w = ui.available_width();
        let total_w = (outer_w - 18.0).max(460.0);
        let text_w = (total_w - 410.0).max(160.0);

        // Sticky Header pinned above table scroll
        egui::Frame::NONE
            .fill(t.chip)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width((outer_w - 20.0).max(460.0));
                ui.horizontal(|ui| {
                    th_label(ui, 42.0, t, "#");
                    th_label(ui, 80.0, t, "TIME");
                    th_label(ui, 160.0, t, "ASSIGNED SPEAKER");
                    th_label(ui, text_w, t, "LINE PREVIEW (CONFIRM SPEAKER LINE-BY-LINE)");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(bold_text("AUDIO", 11.0).color(t.muted));
                    });
                });
            });

        for line in &self.lines {
                    if self.spk_filter_lines && !k.is_empty() && line.speaker != k {
                        continue;
                    }
                    let lid = line.id_str();
                    let is_sel = self.selected_id.as_deref() == Some(lid.as_str());
                    let resp = egui::Frame::NONE
                        .fill(if is_sel { t.chip } else { t.panel })
                        .stroke(Stroke::new(1.0, if is_sel { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(10, 9))
                        .show(ui, |ui| {
                            ui.set_width(total_w);
                            ui.horizontal(|ui| {
                                ui.add_sized([42.0, 24.0], egui::Label::new(bold_text(&format!("#{lid}"), 12.5)));
                                ui.add_sized([80.0, 24.0], egui::Label::new(RichText::new(&line.time).small().color(t.muted)));
                                let mut sp_cur = line.speaker.clone();
                                let row_spk_lbl = speaker_label(&sp_cur, &self.speakers_info);
                                let row_face = speaker_avatar_path(&self.speakers_info, &candidate_faces, &sp_cur);
                                ui.horizontal(|ui| {
                                    speaker_face_image(ui, &row_face, &sp_cur, 24.0, t);
                                    bounded_combo(ui, ("s3_row_spk", &lid), 128.0, &row_spk_lbl, |ui| {
                                        for s in &spk_keys {
                                            if ui.selectable_value(&mut sp_cur, s.clone(), speaker_label(s, &self.speakers_info)).clicked() {
                                                change_spk = Some((lid.clone(), s.clone()));
                                            }
                                        }
                                    });
                                });
                                ui.add_sized([text_w, 0.0], egui::Label::new(&line.src).wrap());
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                        play_id = Some(lid.clone());
                                    }
                                });
                            });
                        })
                        .response;
                    if row_background_clicked(ui, resp.rect, play_id.as_deref() == Some(lid.as_str()) || change_spk.is_some()) {
                        click_id = Some(lid);
                    }
                    ui.add_space(1.0);
                }

        if let Some((lid, sp)) = change_spk {
            self.run_op(json!({ "op": "update_segment", "project": self.project, "line_id": lid, "speaker": sp }), ctx);
        }
        if let Some(id) = play_id {
            self.preview_segment(&id, Some(MonMode::Orig), ctx);
        } else if let Some(id) = click_id {
            self.select_segment(&id, true, ctx);
        }
    }

    /// Dedicated visual merge workflow: click a target face card, review, confirm.
    fn render_merge_speakers_tab(
        &mut self,
        ui: &mut Ui,
        t: &Tokens,
        ctx: &egui::Context,
        spk_keys: &[String],
        candidate_faces: &BTreeMap<String, String>,
    ) {
        if spk_keys.len() <= 1 {
            ui.add_space(12.0);
            ui.label(RichText::new("At least two speakers are needed to merge.").small().color(t.muted));
            return;
        }
        if self.selected_speaker.is_empty() || !spk_keys.contains(&self.selected_speaker) {
            self.selected_speaker = spk_keys[0].clone();
        }
        if self.spk_merge_into == self.selected_speaker || !spk_keys.contains(&self.spk_merge_into) {
            self.spk_merge_into.clear();
            self.spk_merge_armed = false;
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new(
                "Diarization split the same character into two IDs? Move every line from the duplicate into the speaker you KEEP. The removed ID is deleted.",
            )
            .small()
            .color(t.muted),
        );
        ui.add_space(6.0);

        // STEP 1 — source speaker (the one that gets removed).
        let src = self.selected_speaker.clone();
        let src_lines = self.lines.iter().filter(|l| l.speaker == src).count();
        let src_face = speaker_avatar_path(&self.speakers_info, candidate_faces, &src);
        let mut source_changed = false;
        egui::Frame::NONE
            .fill(t.panel)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width((ui.available_width() - 2.0).max(280.0));
                ui.horizontal_wrapped(|ui| {
                    ui.label(bold_text("1 · MERGE AWAY", 12.5).color(t.ink));
                    ui.label(RichText::new("source speaker that will be removed").small().color(t.muted));
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    speaker_face_image(ui, &src_face, &src, 72.0, t);
                    ui.add_space(8.0);
                    ui.vertical(|ui| {
                        ui.label(bold_text(&speaker_label(&src, &self.speakers_info), 13.0).color(t.ink));
                        ui.label(
                            RichText::new(format!("{src} · {src_lines} lines · this ID will be removed"))
                                .small()
                                .color(t.danger),
                        );
                        ui.add_space(4.0);
                        let cur_lbl = speaker_label(&src, &self.speakers_info);
                        bounded_combo(ui, "s3_merge_source", 320.0, &cur_lbl, |ui| {
                            for s in spk_keys {
                                if ui
                                    .selectable_value(&mut self.selected_speaker, s.clone(), speaker_label(s, &self.speakers_info))
                                    .clicked()
                                    && *s != src
                                {
                                    source_changed = true;
                                }
                            }
                        });
                    });
                });
            });
        if source_changed {
            self.spk_merge_into.clear();
            self.spk_merge_armed = false;
        }
        let src = self.selected_speaker.clone();
        let src_lines = self.lines.iter().filter(|l| l.speaker == src).count();
        let src_face = speaker_avatar_path(&self.speakers_info, candidate_faces, &src);

        // STEP 2 — target speaker, chosen by clicking a large face card.
        ui.add_space(10.0);
        let mut picked_target: Option<String> = None;
        egui::Frame::NONE
            .fill(t.panel)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                let tw = (ui.available_width() - 2.0).max(280.0);
                ui.set_width(tw);
                ui.horizontal_wrapped(|ui| {
                    ui.label(bold_text("2 · KEEP THIS SPEAKER", 12.5).color(t.ink));
                    ui.label(RichText::new("click the target face card · its name, face and voice settings stay").small().color(t.muted));
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.add(TextEdit::singleline(&mut self.merge_search).desired_width(240.0).hint_text("Search target speaker..."));
                    if !self.merge_search.is_empty() && ui.button("Clear").clicked() {
                        self.merge_search.clear();
                    }
                });
                ui.add_space(6.0);
                let mq = self.merge_search.trim().to_ascii_lowercase();
                let targets: Vec<&String> = spk_keys
                    .iter()
                    .filter(|s| **s != src && (mq.is_empty() || speaker_label(s, &self.speakers_info).to_ascii_lowercase().contains(&mq)))
                    .collect();
                if targets.is_empty() {
                    ui.label(RichText::new("No speaker matches that search.").small().color(t.muted));
                }
                let per_row = (((tw - 4.0 + 8.0) / (206.0 + 8.0)).floor() as usize).max(1);
                for chunk in targets.chunks(per_row) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        for s in chunk {
                            let info = self.speakers_info.get(*s);
                            let sel = self.spk_merge_into == **s;
                            let face = speaker_avatar_path(&self.speakers_info, candidate_faces, s);
                            let cnt = self.lines.iter().filter(|l| l.speaker == **s).count();
                            let cnt = if cnt > 0 { cnt } else { info.map(|i| i.segments).unwrap_or(0) };
                            let base = match info {
                                Some(i) if !i.name.trim().is_empty() => format!("{} · {}", i.name.trim(), s),
                                _ => s.to_string(),
                            };
                            let gender = info.map(|i| i.gender.as_str()).unwrap_or("");
                            let meta = if gender.is_empty() || gender == "unknown" {
                                format!("{cnt} lines · keep")
                            } else {
                                format!("{cnt} lines · {gender}")
                            };
                            let card = egui::Frame::NONE
                                .fill(if sel { t.chip } else { t.panel })
                                .stroke(Stroke::new(if sel { 2.0 } else { 1.0 }, if sel { t.line_strong } else { t.line }))
                                .inner_margin(Margin::symmetric(7, 6))
                                .show(ui, |ui| {
                                    ui.set_min_width(190.0);
                                    ui.set_max_width(190.0);
                                    ui.horizontal(|ui| {
                                        speaker_face_image(ui, &face, s, 48.0, t);
                                        ui.vertical(|ui| {
                                            ui.add(egui::Label::new(bold_text(&base, 12.0).color(t.ink)).truncate());
                                            ui.label(RichText::new(&meta).small().color(if sel { t.ink } else { t.muted }));
                                        });
                                    });
                                });
                            let resp = ui
                                .interact(card.response.rect, ui.scope_id().with(("s3_merge_target_card", *s)), Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            if resp.clicked() {
                                picked_target = Some((*s).clone());
                            }
                        }
                    });
                    ui.add_space(6.0);
                }
            });
        if let Some(p) = picked_target {
            if p != src && self.spk_merge_into != p {
                self.spk_merge_into = p;
                self.spk_merge_armed = false;
            }
        }

        // STEP 3 — review the pair and explicitly confirm.
        if !self.spk_merge_into.is_empty() && self.spk_merge_into != src {
            let dst = self.spk_merge_into.clone();
            if spk_keys.contains(&dst) {
                let dst_lines = self.lines.iter().filter(|l| l.speaker == dst).count();
                let dst_face = speaker_avatar_path(&self.speakers_info, candidate_faces, &dst);
                let armed = self.spk_merge_armed;
                let mut do_merge = false;
                ui.add_space(10.0);
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(if armed { 2.0 } else { 1.0 }, if armed { t.danger_border } else { t.line }))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        ui.set_width((ui.available_width() - 2.0).max(280.0));
                        ui.label(bold_text("3 · REVIEW & CONFIRM", 12.5).color(t.ink));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            speaker_face_image(ui, &src_face, &src, 64.0, t);
                            ui.vertical(|ui| {
                                ui.label(RichText::new("MERGE AWAY").small().color(t.danger));
                                ui.label(bold_text(&speaker_label(&src, &self.speakers_info), 12.5).color(t.ink));
                                ui.label(RichText::new(format!("{src} · {src_lines} lines")).small().color(t.muted));
                            });
                            ui.label(bold_text("→", 22.0).color(t.muted));
                            speaker_face_image(ui, &dst_face, &dst, 64.0, t);
                            ui.vertical(|ui| {
                                ui.label(RichText::new("KEEP").small().color(t.muted));
                                ui.label(bold_text(&speaker_label(&dst, &self.speakers_info), 12.5).color(t.ink));
                                ui.label(RichText::new(format!("{dst} · {dst_lines} lines → {}", dst_lines + src_lines)).small().color(t.muted));
                            });
                        });
                        ui.add_space(6.0);
                        if !armed {
                            ui.label(
                                RichText::new(format!(
                                    "Review: all {src_lines} line(s) move from {src} into {dst}. {src} is removed; {dst}'s name, face and voice settings stay."
                                ))
                                .small()
                                .color(t.muted),
                            );
                            ui.add_space(4.0);
                            if primary_btn(ui, t, &format!("Review merge {src} into {dst}…")).clicked() {
                                self.spk_merge_armed = true;
                            }
                        } else {
                            ui.label(
                                RichText::new(format!(
                                    "Confirm: remove {src} and move {src_lines} line(s) into {dst}. The interface updates automatically. This cannot be undone."
                                ))
                                .color(t.danger),
                            );
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui.button(bold_text(&format!("Confirm merge {src} → {dst}"), 12.5).color(t.danger)).clicked() {
                                    do_merge = true;
                                }
                                if ui.button("Cancel").clicked() {
                                    self.spk_merge_armed = false;
                                }
                            });
                        }
                    });
                if do_merge {
                    self.spk_merge_armed = false;
                    self.spk_merge_into.clear();
                    self.selected_speaker = dst.clone();
                    self.run_op(
                        json!({ "op": "merge_speakers", "project": self.project.clone(),
                                "from": src, "into": dst }),
                        ctx,
                    );
                }
            }
        } else if self.spk_merge_into.is_empty() {
            ui.add_space(8.0);
            ui.label(RichText::new("Select a target face card above to preview the merge.").small().color(t.muted));
        }
    }

    // ===================================================================== STAGE 4
    fn render_stage_4(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Stage 4 — Translate to Hindi (Quillpad & Lip-Sync Wording)");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if primary_btn(ui, t, "Translate All → Hindi").clicked() {
                    self.run_stage("translate", json!({}), ctx);
                }
                if ui.button("Re-Translate All (Gender-Aware)")
                    .on_hover_text("Overwrites existing Hindi using Hy-MT3 1.8B with speaker + listener gender context")
                    .clicked()
                {
                    self.busy = true;
                    self.prog_pct = 0.0;
                    self.active_stage = Some("retranslate".to_owned());
                    self.stage_activity.clear();
                    self.stage_activity.push("Gender-aware re-translation starting...".to_owned());
                    self.pill_text = "Gender-aware re-translation...".to_owned();
                    self.run_op(
                        json!({ "op": "retranslate", "project": self.project,
                                "hindi_style": self.hindi_style,
                                "settings": { "mt_model": "hy-mt3-1.8b", "gender_aware": true } }),
                        ctx,
                    );
                }
                if ui.button("Fill English Reference").clicked() {
                    self.busy = true;
                    self.prog_pct = 0.0;
                    self.active_stage = Some("english".to_owned());
                    self.stage_activity.clear();
                    self.stage_activity.push("Starting English translation...".to_owned());
                    self.pill_text = "Translating English...".to_owned();
                    self.run_op(json!({ "op": "english", "project": self.project }), ctx);
                }
                let qp_lbl = if self.quillpad { "अ Quillpad: ON" } else { "अ Quillpad: OFF" };
                if toggle_btn(ui, t, self.quillpad, qp_lbl).on_hover_text("Type Hinglish letters in Hindi boxes + press Space to convert to Hindi").clicked() {
                    self.quillpad = !self.quillpad;
                }
            });
        });
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);
        let mut save_spec: Option<Value> = None;
        let mut tr_id: Option<String> = None;
        let mut lg_spec: Option<Value> = None;
        let mut play_id: Option<String> = None;
        let mut click_id: Option<String> = None;

        let outer_w = ui.available_width();
        let total_w = (outer_w - 18.0).max(520.0);
        let col_id = 108.0;
        let col_orig = (total_w * 0.18).max(110.0);
        let col_en = (total_w * 0.24).max(130.0);
        let col_act = 184.0;
        let col_hi = (total_w - col_orig - col_en - col_act - col_id - 46.0).max(150.0);

        egui::Frame::NONE
            .fill(t.chip)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width((outer_w - 20.0).max(520.0));
                ui.horizontal(|ui| {
                    th_label(ui, col_id, t, "#");
                    th_label(ui, col_orig, t, "ORIGINAL");
                    th_label(ui, col_en, t, "ENGLISH (REF)");
                    th_label(ui, col_hi, t, "HINDI (SPOKEN BY CLONED VOICE)");
                    th_label(ui, col_act, t, "ACTIONS");
                });
            });

        egui::ScrollArea::vertical()
            .id_salt(("stage_scroll", &self.project, 4usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for idx in 0..self.lines.len() {
                    let lid = self.lines[idx].id_str();
                    let spk = self.lines[idx].speaker.clone();
                    let src_txt = self.lines[idx].src.clone();
                    let mut en_buf = self.lines[idx].english.clone();
                    let mut hi_buf = self.lines[idx].hindi.clone();
                    let old_lg = self.lines[idx].listener_gender.clone();
                    let mut lg_buf = old_lg.clone();
                    let mut lg_changed = false;
                    let is_sel = self.selected_id.as_deref() == Some(lid.as_str());

                    let resp = egui::Frame::NONE
                        .fill(if is_sel { t.chip } else { t.panel })
                        .stroke(Stroke::new(1.0, if is_sel { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(10, 10))
                        .show(ui, |ui| {
                            ui.set_width(total_w);
                            ui.horizontal_top(|ui| {
                                ui.vertical(|ui| {
                                    ui.set_width(col_id);
                                    ui.strong(format!("#{lid}"));
                                    ui.label(RichText::new(&spk).small().color(t.muted));
                                    let lg_lbl = match lg_buf.as_str() {
                                        "male" => "Male",
                                        "female" => "Female",
                                        _ => "Auto",
                                    };
                                    bounded_combo(ui, ("s4_to", &lid), 90.0, lg_lbl, |ui| {
                                        for (val, lbl) in [("", "Auto (infer from nearby speakers)"), ("male", "Male (addressing a man/boy)"), ("female", "Female (addressing a woman/girl)")] {
                                            if ui.selectable_value(&mut lg_buf, val.to_owned(), lbl).clicked() {
                                                lg_changed = true;
                                            }
                                        }
                                    }).response.on_hover_text("Listener gender — who is being spoken to ('you'). Used for Hindi gender agreement when re-translating.");
                                });
                                ui.vertical(|ui| {
                                    ui.set_width(col_orig);
                                    ui.add(egui::Label::new(&src_txt).wrap());
                                });
                                let en_id = ui.make_persistent_id(("s4_en", idx, &lid));
                                let hi_id = ui.make_persistent_id(("s4_hi", idx, &lid));
                                ui.add(TextEdit::multiline(&mut en_buf).id(en_id).desired_rows(3).desired_width(col_en));
                                ui.vertical(|ui| {
                                    ui.set_width(col_hi);
                                    self.hindi_textedit(ui, hi_id, &mut hi_buf, 3, col_hi, "Type Hinglish + Space → हिंदी");
                                });
                                ui.vertical(|ui| {
                                    ui.set_width(col_act);
                                    let flashed = self.saved_flash.as_ref().map(|(s, inst)| s == &lid && inst.elapsed().as_secs_f32() < 1.5).unwrap_or(false);
                                    ui.horizontal(|ui| {
                                        if primary_btn(ui, t, if flashed { "Saved ✓" } else { "Save & Re-dub" })
                                            .on_hover_text("Save this translation and immediately regenerate this line's voice clip with automatic style/pitch matching")
                                            .clicked()
                                        {
                                            self.saved_flash = Some((lid.clone(), std::time::Instant::now()));
                                            save_spec = Some(json!({
                                                "op": "update_segment", "project": self.project, "line_id": lid,
                                                "en_text": en_buf, "hi_text": hi_buf, "listener_gender": lg_buf,
                                                "redub": true,
                                            }));
                                        }
                                        if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                            play_id = Some(lid.clone());
                                        }
                                    });
                                    if ui.add_sized([col_act, 32.0], egui::Button::new(bold_text("↻ Translate", 12.5))).clicked() {
                                        tr_id = Some(lid.clone());
                                    }
                                });
                            });
                        })
                        .response;

                    self.lines[idx].english = en_buf;
                    self.lines[idx].hindi = hi_buf;
                    self.lines[idx].listener_gender = lg_buf.clone();
                    if lg_changed {
                        lg_spec = Some(json!({ "op": "update_segment", "project": self.project,
                                                "line_id": lid, "listener_gender": lg_buf }));
                    }
                    if row_background_clicked(ui, resp.rect, save_spec.is_some() || tr_id.is_some() || lg_changed || play_id.as_deref() == Some(lid.as_str())) {
                        click_id = Some(lid);
                    }
                    ui.add_space(1.0);
                }
            });

        if let Some(spec) = save_spec {
            self.run_op(spec, ctx);
        } else if let Some(spec) = lg_spec {
            self.run_op(spec, ctx);
        } else if let Some(id) = tr_id {
            self.pill_text = format!("Translating #{id}...");
            self.run_op(json!({ "op": "translate_segment", "project": self.project, "line_id": id }), ctx);
        } else if let Some(id) = play_id {
            self.preview_segment(&id, None, ctx);
        } else if let Some(id) = click_id {
            self.select_segment(&id, true, ctx);
        }
    }

    // ===================================================================== STAGE 5
    fn render_stage_5(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        let q_ids: Vec<String> = self.lines.iter().filter(|l| l.status == "queued").map(|l| l.id_str()).collect();
        ui.horizontal_wrapped(|ui| {
            ui.heading("Stage 5 — Voice-Cloned Hindi Dubbing");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if primary_btn(ui, t, "Auto-Dub Episode")
                    .on_hover_text("Smart one-click dub: reuses existing work, fills missing stages, matches pitch/emotion and verifies voice cloning")
                    .clicked()
                {
                    self.show_auto_dub = true;
                }
                if primary_btn(ui, t, "Dub All Lines").clicked() {
                    self.run_stage("dubmix", json!({}), ctx);
                }
                ui.add_enabled_ui(!q_ids.is_empty(), |ui| {
                    if ui.button(format!("Process Queue ({})", q_ids.len())).clicked() {
                        self.busy = true;
                        self.prog_pct = 0.0;
                        self.active_stage = Some("process_queue".to_owned());
                        self.stage_activity.clear();
                        self.stage_activity.push(format!("Processing {} queued line(s)...", q_ids.len()));
                        self.pill_text = format!("Processing {} queued...", q_ids.len());
                        self.run_op(json!({ "op": "process_queue", "project": self.project, "line_ids": q_ids, "remix": false }), ctx);
                    }
                });
            });
        });
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);
        let mut act: Option<Value> = None;
        let mut play_id: Option<String> = None;
        let mut click_id: Option<String> = None;

        let outer_w = ui.available_width();
        let total_w = (outer_w - 18.0).max(480.0);
        let hindi_w = (total_w - 450.0).max(160.0);

        egui::Frame::NONE
            .fill(t.chip)
            .stroke(Stroke::new(1.0, t.line))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width((outer_w - 20.0).max(480.0));
                ui.horizontal(|ui| {
                    th_label(ui, 40.0, t, "#");
                    th_label(ui, 105.0, t, "SPEAKER");
                    th_label(ui, hindi_w, t, "HINDI LINE");
                    th_label(ui, 100.0, t, "STATUS");
                    th_label(ui, 165.0, t, "ACTIONS");
                });
            });

        egui::ScrollArea::vertical()
            .id_salt(("stage_scroll", &self.project, 5usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for line in &mut self.lines {
                    let lid = line.id_str();
                    let is_sel = self.selected_id.as_deref() == Some(lid.as_str());
                    let resp = egui::Frame::NONE
                        .fill(if is_sel { t.chip } else { t.panel })
                        .stroke(Stroke::new(1.0, if is_sel { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(10, 10))
                        .show(ui, |ui| {
                            ui.set_width(total_w);
                            ui.horizontal_top(|ui| {
                                ui.add_sized([40.0, 22.0], egui::Label::new(RichText::new(format!("#{lid}")).strong()));
                                ui.add_sized([105.0, 0.0], egui::Label::new(speaker_label(&line.speaker, &self.speakers_info)).wrap());
                                ui.add_sized([hindi_w, 0.0], egui::Label::new(if line.hindi.is_empty() { "—" } else { &line.hindi }).wrap());
                                let st = if line.status == "queued" {
                                    "Queued".to_owned()
                                } else if !line.dub_audio.is_empty() {
                                    format!("Dubbed ({:.2}s)", line.gen_dur)
                                } else {
                                    "Pending".to_owned()
                                };
                                let low_voice = line.voice_sim > 0.0 && line.voice_sim < 0.50;
                                let qa_tip = if line.voice_sim > 0.0 {
                                    format!(
                                        "Voice match {:.0}% (WavLM) · pitch shift {:+.2} st · delivery: {}",
                                        line.voice_sim * 100.0,
                                        line.pitch_shift,
                                        if line.style_prompt.is_empty() { "natural" } else { line.style_prompt.as_str() }
                                    )
                                } else {
                                    "No automatic QA metrics yet — run Auto-Dub or Dub".to_owned()
                                };
                                ui.add_sized([100.0, 22.0], egui::Label::new(RichText::new(st).small().color(if line.dub_audio.is_empty() { t.muted } else if low_voice { t.danger } else { t.good }))).on_hover_text(qa_tip);
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        if primary_btn(ui, t, "Dub").clicked() {
                                            act = Some(json!({ "op": "line_audio", "project": self.project, "line_id": lid }));
                                        }
                                        if ui.button("Clone Seg").clicked() {
                                            act = Some(json!({ "op": "line_audio", "project": self.project, "line_id": lid, "clone_segment": true }));
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        let q_lbl = if line.status == "queued" { "Unqueue" } else { "+ Queue" };
                                        if ui.button(q_lbl).clicked() {
                                            let next = if line.status == "queued" { "" } else { "queued" };
                                            line.status = next.to_owned();
                                            act = Some(json!({ "op": "update_segment", "project": self.project, "line_id": lid, "status": next }));
                                        }
                                        if icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                                            play_id = Some(lid.clone());
                                        }
                                    });
                                });
                            });
                        })
                        .response;
                    if row_background_clicked(ui, resp.rect, act.is_some() || play_id.as_deref() == Some(lid.as_str())) {
                        click_id = Some(lid);
                    }
                    ui.add_space(1.0);
                }
            });

        if let Some(spec) = act {
            self.run_op(spec, ctx);
        } else if let Some(id) = play_id {
            self.preview_segment(&id, Some(MonMode::Dub), ctx);
        } else if let Some(id) = click_id {
            self.select_segment(&id, true, ctx);
        }
    }

    // ===================================================================== STAGE 6
    fn render_stage_6(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Stage 6 — Speed, Delivery & Lip-Sync Check");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                for (fm, lbl) in [
                    (FilterMode::Unreviewed, "Unreviewed"),
                    (FilterMode::Ok, "Good Fit"),
                    (FilterMode::Overrun, "Overrun"),
                    (FilterMode::Short, "Too Short"),
                    (FilterMode::All, &format!("All ({})", self.lines.len())),
                ] {
                    if toggle_btn(ui, t, self.filter == fm, lbl).clicked() {
                        self.filter = fm;
                    }
                }
            });
        });
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);

        let mut act: Option<Value> = None;
        let mut play_id: Option<String> = None;
        let mut click_id: Option<String> = None;

        egui::ScrollArea::both()
            .id_salt(("stage_scroll", &self.project, 6usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let total_w = (ui.available_width() - 18.0).max(860.0);
                let col_num = 74.0;
                let col_slot = 66.0;
                let col_dub = 66.0;
                let col_deliv = 198.0;
                let col_act = 236.0;
                let hindi_w = (total_w - (col_num + col_slot + col_dub + col_deliv + col_act + 54.0)).max(160.0);

                // Header row aligned pixel-for-pixel with table columns
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(1.0, t.line))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(total_w);
                        ui.horizontal(|ui| {
                            th_label(ui, col_num, t, "#");
                            th_label(ui, col_slot, t, "SLOT");
                            th_label(ui, col_dub, t, "DUB");
                            th_label(ui, col_deliv, t, "DELIVERY CHECK");
                            th_label(ui, hindi_w, t, "HINDI");
                            th_label(ui, col_act, t, "STRETCH & LIP-SYNC");
                        });
                    });

                for line in &mut self.lines {
                    let d = delivery_info(line);
                    let keep = match self.filter {
                        FilterMode::All => true,
                        FilterMode::Short => d.kind == DeliveryKind::Short,
                        FilterMode::Overrun => d.kind == DeliveryKind::Overrun,
                        FilterMode::Ok => d.kind == DeliveryKind::Ok,
                        FilterMode::Unreviewed => !line.reviewed,
                    };
                    if !keep {
                        continue;
                    }
                    let lid = line.id_str();
                    let is_sel = self.selected_id.as_deref() == Some(lid.as_str());
                    if line.speed < 0.5 {
                        line.speed = d.suggest_speed;
                    }
                    let resp = egui::Frame::NONE
                        .fill(if is_sel { t.chip } else { t.panel })
                        .stroke(Stroke::new(1.0, if is_sel { t.line_strong } else { t.line }))
                        .inner_margin(Margin::symmetric(10, 10))
                        .show(ui, |ui| {
                            ui.set_width(total_w);
                            ui.horizontal_top(|ui| {
                                ui.vertical(|ui| {
                                    ui.set_width(col_num);
                                    ui.strong(format!("#{lid}"));
                                    ui.label(RichText::new(&line.time).small().color(t.muted));
                                });
                                ui.add_sized([col_slot, 24.0], egui::Label::new(format!("{:.2}s", d.slot)));
                                ui.add_sized([col_dub, 24.0], egui::Label::new(if d.dub > 0.0 { format!("{:.2}s", d.dub) } else { "—".to_owned() }));
                                ui.vertical(|ui| {
                                    ui.set_width(col_deliv);
                                    egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(7, 4)).show(ui, |ui| {
                                        ui.set_width((col_deliv - 16.0).max(120.0));
                                        let col = if d.kind == DeliveryKind::Overrun { t.danger } else { t.ink };
                                        ui.add(egui::Label::new(RichText::new(&d.label).small().color(col)).wrap());
                                    });
                                });
                                ui.add_sized([hindi_w, 0.0], egui::Label::new(&line.hindi).wrap());
                                ui.vertical(|ui| {
                                    ui.set_width(col_act);
                                    ui.horizontal(|ui| {
                                        ui.add_sized([76.0, 32.0], egui::DragValue::new(&mut line.speed).range(0.55..=1.75).speed(0.05).fixed_decimals(2))
                                            .on_hover_text("Stretch factor (0.55x–1.75x)");
                                        if ui.button("Stretch").clicked() {
                                            act = Some(json!({ "op": "stretch_segment", "project": self.project, "line_id": lid, "factor": line.speed }));
                                        }
                                        if ui.button("Re-dub").clicked() {
                                            act = Some(json!({ "op": "line_audio", "project": self.project, "line_id": lid, "speed": line.speed }));
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        if primary_btn(ui, t, "Lip-Sync").clicked() {
                                            play_id = Some(lid.clone());
                                        }
                                        let ok_lbl = if line.reviewed { "✓ Approved" } else { "Approve" };
                                        if ui.button(ok_lbl).clicked() {
                                            line.reviewed = !line.reviewed;
                                            act = Some(json!({ "op": "update_segment", "project": self.project, "line_id": lid, "reviewed": line.reviewed }));
                                        }
                                    });
                                });
                            });
                        })
                        .response;
                    if row_background_clicked(ui, resp.rect, act.is_some() || play_id.as_deref() == Some(lid.as_str())) {
                        click_id = Some(lid);
                    }
                    ui.add_space(1.0);
                }
            });

        if let Some(spec) = act {
            self.run_op(spec, ctx);
        } else if let Some(id) = play_id {
            self.preview_segment(&id, Some(MonMode::Dub), ctx);
        } else if let Some(id) = click_id {
            self.select_segment(&id, true, ctx);
        }
    }

    // ===================================================================== STAGE 7
    fn render_stage_7(&mut self, ui: &mut Ui, t: &Tokens, ctx: &egui::Context) {
        ui.heading("Stage 7 — Combine Dubbed Audio + Background & Final Video");
        ui.add_space(6.0);
        self.render_stage_progress_banner(ui, t);
        let dubbed_cnt = self.lines.iter().filter(|l| !l.dub_audio.is_empty()).count();

        egui::ScrollArea::vertical().id_salt(("stage_scroll", &self.project, 7usize)).show(ui, |ui| {
            // Card 1: Mix Settings
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::same(12)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("Mix Settings");
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Background Volume (gain):");
                    ui.add(egui::DragValue::new(&mut self.bg_gain).range(0.0..=3.0).speed(0.1).fixed_decimals(2));
                    ui.add_space(12.0);
                    ui.label("Duck Music Under Speech (dB):");
                    ui.add(egui::DragValue::new(&mut self.duck_db).range(-18.0..=0.0).speed(1.0).fixed_decimals(0));
                });
                ui.add_space(4.0);
                if ui.button("Save Mix Settings").clicked() {
                    self.run_op(json!({ "op": "project_meta", "project": self.project, "bg_gain": self.bg_gain, "duck_db": self.duck_db }), ctx);
                }
            });
            ui.add_space(10.0);

            // Card 2: Combine Dubbed Clips + Background Bed
            let is_s7_playing = self
                .media
                .clock
                .lock()
                .map(|ck| ck.playing && ck.target == PlayTarget::Stage7)
                .unwrap_or(false);
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::same(12)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("1. Combine Dubbed Clips + Background Bed");
                ui.label(RichText::new(format!("{dubbed_cnt} / {} lines ready. Overlapping speakers mix simultaneously.", self.lines.len())).small().color(t.muted));
                ui.horizontal(|ui| {
                    if primary_btn(ui, t, "Combine & Mix Audio (dub_mix.wav)").clicked() {
                        self.run_stage("dubmix", json!({}), ctx);
                    }
            ui.add_enabled_ui(!self.dub_mix.is_empty(), |ui| {
                if !self.dub_mix.is_empty() && icon_btn(ui, t, BtnIcon::Play, false, "Play Mix").clicked() {
                    let p = PathBuf::from(&self.dub_mix);
                    let d = probe_duration(&p);
                    self.media.play_audio_only(p, 0.0, if d > 0.0 { Some(d) } else { None }, "dub_mix.wav".to_owned(), PlayTarget::Stage7, ctx.clone());
                }
            });
            if is_s7_playing && icon_btn(ui, t, BtnIcon::Stop, false, "Stop").clicked() {
                self.media.stop();
            }
                });
            });
            ui.add_space(10.0);

            // Card 3: Export Final Video
            egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("2. Attach Combined Audio to Video");
                ui.label(RichText::new("Muxes dub_mix.wav into the final Hindi video in Dubbed/.").small().color(t.muted));
                ui.horizontal(|ui| {
                    if primary_btn(ui, t, "Export Final Video").clicked() {
                        self.run_stage("mux", json!({}), ctx);
                    }
                    if !self.dub_video.is_empty() && icon_btn(ui, t, BtnIcon::Play, false, "Play").clicked() {
                        self.media.play_video_with_audio(
                            Some(PathBuf::from(&self.dub_video)),
                            None,
                            None,
                            0.0,
                            0.0,
                            0.0,
                            None,
                            1.0,
                            0.0,
                            "Final Dub Video".to_owned(),
                            PlayTarget::Stage7,
                            ctx.clone(),
                        );
                    }
                    if is_s7_playing && icon_btn(ui, t, BtnIcon::Stop, false, "Stop").clicked() {
                        self.media.stop();
                    }
                });
                if !self.dub_video.is_empty() {
                    ui.label(RichText::new(format!("Ready: {}", self.dub_video)).small());
                }
            });
        });
    }

    // ===================================================================== MODALS
    fn render_modal_frame<H, F>(
        ctx: &egui::Context,
        t: &Tokens,
        blur_tex: Option<&TextureHandle>,
        id_salt: &str,
        title: &str,
        width: f32,
        open: &mut bool,
        head_extra: H,
        body: F,
    ) where
        H: FnOnce(&mut Ui),
        F: FnOnce(&mut Ui),
    {
        let screen = ctx.content_rect();
        let root_id = Id::from(ctx.viewport_id());
        let win_bg = if t.dark { Color32::from_gray(14) } else { t.panel };
        let win_border = if t.dark { Color32::from_gray(43) } else { Color32::from_rgb(200, 200, 194) };
        let head_bg = if t.dark { Color32::from_gray(18) } else { t.chip };
        let modal_w = width.min((screen.width() - 32.0).max(360.0));

        let resp = egui::Modal::new(root_id.with(id_salt))
            .backdrop_color(Color32::TRANSPARENT)
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                // Paint blurred workspace + dim scrim BEFORE the modal window in the same layer so z-index never flips.
                let bp = ui.painter().with_clip_rect(screen);
                if let Some(btex) = blur_tex {
                    bp.image(
                        btex.id(),
                        screen,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    bp.rect_filled(screen, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(6, 10, 18, 178));
                } else {
                    bp.rect_filled(screen, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(6, 10, 18, 212));
                }

                egui::Frame::NONE
                    .fill(win_bg)
                    .stroke(Stroke::new(1.0, win_border))
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 18],
                        blur: 48,
                        spread: 0,
                        color: Color32::from_rgba_unmultiplied(0, 0, 0, 140),
                    })
                    .inner_margin(Margin::ZERO)
                    .show(ui, |ui| {
                        ui.set_width(modal_w);
                        ui.set_max_height((screen.height() - 48.0).max(300.0));
                        // .modal-head
                        egui::Frame::NONE
                            .fill(head_bg)
                            .inner_margin(Margin::symmetric(18, 13))
                            .show(ui, |ui| {
                                ui.set_width((modal_w - 36.0).max(300.0));
                                ui.horizontal(|ui| {
                                    ui.label(bold_text(title, 15.5));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.add_sized([30.0, 28.0], egui::Button::new(bold_text("✕", 12.5))).clicked() {
                                            *open = false;
                                        }
                                        head_extra(ui);
                                    });
                                });
                            });
                        let (sep_r, _) = ui.allocate_exact_size(Vec2::new(modal_w, 1.0), Sense::hover());
                        ui.painter().rect_filled(sep_r, CornerRadius::ZERO, t.line);

                        // .modal-body
                        egui::Frame::NONE
                            .inner_margin(Margin::symmetric(18, 16))
                            .show(ui, |ui| {
                                ui.set_width((modal_w - 36.0).max(300.0));
                                body(ui);
                            });
                    });
            });
        if resp.should_close() {
            *open = false;
        }
    }

    fn render_modals(&mut self, ctx: &egui::Context, t: &Tokens) {
        let blur_tex = self.blur_tex.clone();
        if self.show_auto_dub {
            let mut open = self.show_auto_dub;
            let mut retranslate = self.auto_retranslate;
            let mut start_review = false;
            let mut start_full = false;
            let mut cancel = false;
            let project_name = if self.project.is_empty() { "(no project open)".to_owned() } else { self.project.clone() };
            let engine_label = if root().join(".venv-voxcpm").is_dir() {
                "VoxCPM2 2B — emotion style + pitch match + voice-clone check"
            } else {
                "XTTS-v2 — pitch match + voice-clone check (VoxCPM2 not installed)"
            };
            let n_lines = self.lines.len();
            let translated = self.lines.iter().filter(|l| !l.hindi.trim().is_empty()).count();
            Self::render_modal_frame(
                ctx, t, blur_tex.as_ref(), "modal_auto_dub", "Auto-Dub Episode", 700.0,
                &mut open, |_| {},
                |ui| {
                    ui.label(bold_text("Smart dubbing for the open project", 14.0).color(t.ink));
                    ui.label(RichText::new(format!("Project: {project_name}")).small().color(t.muted));
                    ui.label(RichText::new("Reuses existing stems, lines, speakers, references and existing Hindi translations. Only missing stages run; each stage's model is released before the next one.").small().color(t.muted));
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(bold_text("LINES", 10.5).color(t.faint));
                        ui.label(RichText::new(format!("{translated}/{n_lines} translated")).small().color(t.ink));
                        ui.add_space(8.0);
                        ui.label(bold_text("VOICE ENGINE", 10.5).color(t.faint));
                        ui.label(RichText::new(engine_label).small().color(t.ink));
                    });
                    ui.add_space(8.0);
                    egui::Frame::NONE.fill(t.chip).stroke(Stroke::new(1.0, t.line)).inner_margin(Margin::symmetric(12, 10)).show(ui, |ui| {
                        ui.set_width((ui.available_width() - 2.0).max(280.0));
                        if ui.checkbox(&mut retranslate, "Re-translate ALL lines with gender-aware Hy-MT3 1.8B").changed() {}
                        ui.label(RichText::new("Uses speaker gender + inferred listener gender for correct Hindi first/second-person agreement. Leave unchecked to keep existing Hindi, including any manual edits.").small().color(t.muted));
                        if retranslate {
                            ui.add_space(2.0);
                            ui.label(RichText::new("Warning: existing Hindi translations (including manual edits) will be overwritten.").small().color(t.danger));
                        }
                    });
                    ui.add_space(10.0);
                    ui.label(RichText::new("Translate & Review First stops after translation and opens Stage 4 — edit any line, then click Auto-Dub again and choose Auto-Dub Now. Unchanged lines reuse cached audio; only edited translations are re-voiced.").small().color(t.muted));
                    ui.add_space(10.0);
                    ui.horizontal_wrapped(|ui| {
                        if primary_btn(ui, t, "Auto-Dub Now").clicked() { start_full = true; }
                        if primary_btn(ui, t, "Translate & Review First").clicked() { start_review = true; }
                        if ui.button("Cancel").clicked() { cancel = true; }
                    });
                    ui.label(RichText::new("Tip: After Auto-Dub you can also edit a line in Stage 4 and press Save & Re-dub to regenerate just that line.").small().color(t.muted));
                },
            );
            self.auto_retranslate = retranslate;
            self.show_auto_dub = open && !cancel;
            if start_full || start_review {
                self.show_auto_dub = false;
                self.start_auto_dub(ctx, start_review && !start_full);
            }
        }
        if self.show_batch {
            let mut open = self.show_batch;
            let mut do_scan = false;
            let mut do_run = false;
            Self::render_modal_frame(
                ctx,
                t,
                blur_tex.as_ref(),
                "modal_batch",
                "Batch Dubbing — Whole Season",
                680.0,
                &mut open,
                |_| {},
                |ui| {
                    let bw = ui.available_width();
                    field_label(ui, t, "FOLDER OR GLOB");
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let browse_w = 96.0;
                        let inp_w = (bw - browse_w - 8.0).max(200.0);
                        ui.add_sized(
                            [inp_w, 34.0],
                            TextEdit::singleline(&mut self.batch_path)
                                .hint_text(r"D:\anime\Mob Psycho S01   or   D:\anime\S01\*.mkv"),
                        );
                        if ui.add_sized([browse_w, 34.0], egui::Button::new(bold_text("Browse…", 12.5))).clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                self.batch_path = dir.join("*.mkv").display().to_string();
                            }
                        }
                    });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if ui.button(bold_text("Scan folder", 12.5)).clicked() && !self.batch_path.trim().is_empty() {
                            do_scan = true;
                        }
                        if primary_btn(ui, t, "Dub every episode").clicked() && !self.batch_path.trim().is_empty() {
                            do_run = true;
                        }
                    });
                    ui.add_space(8.0);
                    ui.label(RichText::new("Episodes run one after another.").small().color(t.muted));
                    ui.add_space(8.0);

                    // .prog-top + .bar
                    let stage_lbl = if self.batch_stage.is_empty() { "Idle" } else { &self.batch_stage };
                    let pct = self.batch_pct.clamp(0.0, 100.0);
                    ui.horizontal(|ui| {
                        ui.set_width(bw);
                        ui.label(bold_text(stage_lbl, 12.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(format!("{pct:.0}%")).small().color(t.muted));
                        });
                    });
                    ui.add_space(4.0);
                    let (bar_r, _) = ui.allocate_exact_size(Vec2::new(bw, 6.0), Sense::hover());
                    ui.painter().rect_filled(bar_r, CornerRadius::ZERO, if t.dark { Color32::from_gray(32) } else { t.line });
                    let fill_w = (pct / 100.0) * bar_r.width();
                    if fill_w > 0.5 {
                        ui.painter().rect_filled(Rect::from_min_size(bar_r.min, Vec2::new(fill_w, 6.0)), CornerRadius::ZERO, t.invert_bg);
                    }
                    ui.add_space(10.0);

                    // Console output box (<pre class="out">) matching v0.2.28-tauri
                    let mut out_lines: Vec<String> = Vec::new();
                    for (name, st) in &self.batch_list {
                        if st.is_empty() {
                            out_lines.push(name.clone());
                        } else {
                            out_lines.push(format!("{name}  ({st})"));
                        }
                    }
                    out_lines.extend(self.batch_logs.iter().cloned());
                    let console_txt = out_lines.join("\n");
                    render_console_box(ui, t, "batch_out_scroll", bw, 210.0, "No batch output yet.", &console_txt);
                },
            );
            if do_scan {
                let pat = self.batch_path.trim();
                let p_path = std::path::Path::new(pat);
                let folder = if p_path.is_dir() {
                    pat.to_owned()
                } else {
                    p_path.parent().map(|p| p.display().to_string()).unwrap_or_else(|| pat.to_owned())
                };
                self.batch_stage = "Scanning...".to_owned();
                self.batch_logs.clear();
                self.run_op(json!({ "op": "scan", "path": folder }), ctx);
            }
            if do_run {
                self.batch_running = true;
                self.batch_stage = "Starting batch...".to_owned();
                self.batch_pct = 0.0;
                self.batch_logs.clear();
                self.run_op(
                    json!({
                        "op": "batch",
                        "pattern": self.batch_path.trim(),
                        "settings": {
                            "language": self.language,
                            "hindi_style": self.hindi_style,
                            "voice_engine": self.voice_engine,
                        }
                    }),
                    ctx,
                );
            }
            self.show_batch = open;
        }

        if self.show_settings {
            let mut open = self.show_settings;
            let mut do_save_cfg = false;
            let mut do_download = false;
            let mut do_refresh = false;
            let total_gb: f64 = self.models.iter().map(|m| m.size_gb).sum();
            let model_cnt = self.models.len();

            Self::render_modal_frame(ctx, t, blur_tex.as_ref(), "modal_settings", "Settings & Models", 780.0, &mut open, |_| {}, |ui| {
                let bw = ui.available_width();

                // Card 1: Dubbing Pipeline Config
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(1.0, t.line))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        let cw = (bw - 28.0).max(320.0);
                        ui.set_width(cw);
                        let cfg_flashed = self.saved_flash.as_ref().map(|(s, i)| s == "__cfg__" && i.elapsed().as_secs_f32() < 2.5).unwrap_or(false);
                        ui.horizontal(|ui| {
                            ui.set_width(cw);
                            ui.label(bold_text("Dubbing Pipeline Config", 13.5));
                            if cfg_flashed {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(bold_text("Saved ✓", 12.0).color(t.ink));
                                });
                            }
                        });
                        ui.add_space(8.0);
                        let btn_w = 112.0;
                        let col_w = ((cw - btn_w - 24.0) / 3.0).max(110.0);

                        let lang_label = match self.language.as_str() {
                            "en" => "English (en)",
                            "ja" => "Japanese (ja)",
                            "zh" => "Chinese (zh)",
                            _ => "Auto-detect",
                        };
                        let style_label = match self.hindi_style.as_str() {
                            "standard" => "Standard (clean)",
                            "hinglish" => "Hinglish",
                            _ => "Everyday (natural)",
                        };
                        let eng_label = match self.voice_engine.as_str() {
                            "audio8" => "Audio8-TTS",
                            "voxcpm" => "VoxCPM2 (48 kHz Clone)",
                            _ => "XTTS-v2 (Voice Clone)",
                        };

                        let mut cfg_changed = false;
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.set_width(col_w);
                                field_label(ui, t, "SOURCE LANGUAGE");
                                bounded_combo(ui, "cfg_lang", col_w, lang_label, |ui| {
                                    for (val, lbl) in [("auto", "Auto-detect"), ("en", "English (en)"), ("ja", "Japanese (ja)"), ("zh", "Chinese (zh)")] {
                                        if ui.selectable_value(&mut self.language, val.to_owned(), lbl).clicked() {
                                            cfg_changed = true;
                                        }
                                    }
                                });
                            });
                            ui.vertical(|ui| {
                                ui.set_width(col_w);
                                field_label(ui, t, "HINDI STYLE");
                                bounded_combo(ui, "cfg_style", col_w, style_label, |ui| {
                                    for (val, lbl) in [("everyday", "Everyday (natural)"), ("standard", "Standard (clean)"), ("hinglish", "Hinglish")] {
                                        if ui.selectable_value(&mut self.hindi_style, val.to_owned(), lbl).clicked() {
                                            cfg_changed = true;
                                        }
                                    }
                                });
                            });
                            ui.vertical(|ui| {
                                ui.set_width(col_w);
                                field_label(ui, t, "VOICE ENGINE");
                                bounded_combo(ui, "cfg_eng", col_w, eng_label, |ui| {
                                    for (val, lbl) in [("voxcpm", "VoxCPM2 (48 kHz Clone)"), ("xtts", "XTTS-v2 (Voice Clone)"), ("audio8", "Audio8-TTS")] {
                                        if ui.selectable_value(&mut self.voice_engine, val.to_owned(), lbl).clicked() {
                                            cfg_changed = true;
                                        }
                                    }
                                });
                            });
                            ui.with_layout(Layout::right_to_left(Align::BOTTOM), |ui| {
                                if primary_btn(ui, t, "Save Config").clicked() {
                                    do_save_cfg = true;
                                }
                            });
                        });
                        if cfg_changed {
                            self.save_prefs();
                        }
                    });

                ui.add_space(12.0);

                // Card 2: AI Models Cache
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(1.0, t.line))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        let cw = (bw - 28.0).max(320.0);
                        ui.set_width(cw);
                        ui.horizontal(|ui| {
                            ui.set_width(cw);
                            ui.label(bold_text("AI Models Cache", 13.5));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let note = if model_cnt == 0 {
                                    "Reading the model cache…".to_owned()
                                } else {
                                    format!("{model_cnt} models · {total_gb:.2} GB total")
                                };
                                ui.label(RichText::new(note).small().color(t.muted));
                            });
                        });
                        ui.add_space(8.0);

                        // Inner full-width bordered table box (scrollbar flush on right edge!)
                        egui::Frame::NONE
                            .fill(t.panel)
                            .stroke(Stroke::new(1.0, t.line))
                            .inner_margin(Margin::ZERO)
                            .show(ui, |ui| {
                                ui.set_width(cw);
                                let col_sz = 92.0;
                                let col_st = 112.0;
                                let col_mod = (cw - col_sz - col_st - 48.0).max(160.0);

                                // Sticky Header strip
                                egui::Frame::NONE
                                    .fill(t.chip)
                                    .inner_margin(Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.set_width((cw - 24.0).max(280.0));
                                        ui.horizontal(|ui| {
                                            th_label(ui, col_mod, t, "MODEL");
                                            th_label(ui, col_sz, t, "SIZE");
                                            th_label(ui, col_st, t, "STATUS");
                                        });
                                    });
                                let (hsep, _) = ui.allocate_exact_size(Vec2::new(cw, 1.0), Sense::hover());
                                ui.painter().rect_filled(hsep, CornerRadius::ZERO, t.line);

                                egui::ScrollArea::vertical()
                                    .id_salt("settings_models_scroll")
                                    .max_height(210.0)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        let row_inner_w = (cw - 24.0 - 14.0).max(260.0);
                                        let r_mod = (row_inner_w - col_sz - col_st - 16.0).max(160.0);
                                        for m in &self.models {
                                            egui::Frame::NONE
                                                .inner_margin(Margin::symmetric(12, 8))
                                                .show(ui, |ui| {
                                                    ui.set_width(row_inner_w);
                                                    ui.horizontal(|ui| {
                                                        ui.add_sized([r_mod, 20.0], egui::Label::new(RichText::new(&m.name).color(t.ink)));
                                                        ui.add_sized([col_sz, 20.0], egui::Label::new(RichText::new(format!("{:.2} GB", m.size_gb)).color(t.ink)));
                                                        let (st, st_col) = if m.present {
                                                            ("on disk", t.ink)
                                                        } else if m.required {
                                                            ("missing", t.danger)
                                                        } else {
                                                            ("optional", t.muted)
                                                        };
                                                        ui.add_sized([col_st, 20.0], egui::Label::new(bold_text(st, 12.0).color(st_col)));
                                                    });
                                                });
                                            let (rsep, _) = ui.allocate_exact_size(Vec2::new(cw - 14.0, 1.0), Sense::hover());
                                            ui.painter().rect_filled(rsep, CornerRadius::ZERO, t.line);
                                        }
                                    });
                            });

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            if primary_btn(ui, t, "Download missing").clicked() {
                                do_download = true;
                            }
                            if ui.button(bold_text("Refresh", 12.5)).clicked() {
                                do_refresh = true;
                            }
                        });
                    });

                ui.add_space(12.0);

                // Card 3: Install Info (key-value pairs)
                let base = root();
                let engine_path = engine_script();
                egui::Frame::NONE
                    .fill(t.chip)
                    .stroke(Stroke::new(1.0, t.line))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        let cw = (bw - 28.0).max(320.0);
                        ui.set_width(cw);
                        for (k, v_str) in [
                            ("Install folder", base.display().to_string()),
                            ("Engine", engine_path.display().to_string()),
                            ("Version", env!("CARGO_PKG_VERSION").to_owned()),
                        ] {
                            ui.horizontal(|ui| {
                                ui.set_width(cw);
                                ui.label(RichText::new(k).color(t.muted));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(bold_text(&v_str, 12.5));
                                });
                            });
                        }
                    });
            });

            if do_save_cfg {
                self.save_prefs();
                self.saved_flash = Some(("__cfg__".to_owned(), std::time::Instant::now()));
                self.pill_text = "Settings saved".to_owned();
                if !self.project.is_empty() {
                    self.run_op(
                        json!({
                            "op": "project_meta",
                            "project": self.project,
                            "language": self.language,
                            "source_lang": self.language,
                            "hindi_style": self.hindi_style,
                            "voice_engine": self.voice_engine,
                        }),
                        ctx,
                    );
                }
            }
            if do_download {
                self.busy = true;
                self.pill_text = "Downloading missing models...".to_owned();
                self.run_op(json!({ "op": "download" }), ctx);
            }
            if do_refresh {
                self.run_op(json!({ "op": "models" }), ctx);
            }
            self.show_settings = open;
        }

        if self.show_logs {
            let mut open = self.show_logs;
            let mut do_clear = false;
            Self::render_modal_frame(
                ctx,
                t,
                blur_tex.as_ref(),
                "modal_logs",
                "Engine Logs",
                820.0,
                &mut open,
                |ui| {
                    if ui.button(bold_text("Clear", 12.5)).clicked() {
                        do_clear = true;
                    }
                },
                |ui| {
                    let bw = ui.available_width();
                    let joined = self.logs.join("\n");
                    render_console_box(ui, t, "logs_scroll", bw, 400.0, "Engine progress and logs appear here.", &joined);
                },
            );
            if do_clear {
                self.logs.clear();
            }
            self.show_logs = open;
        }
    }
}

trait StrNonEmpty {
    fn is_owned_nonempty(&self) -> bool;
}
impl StrNonEmpty for str {
    fn is_owned_nonempty(&self) -> bool {
        !self.is_empty()
    }
}
