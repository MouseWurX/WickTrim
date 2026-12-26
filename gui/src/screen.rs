//! The one screen: what to make on the left; what is happening, and then the result, on the right.
use crate::run::{llama_args, program, Job, Run};
use egui::{Align, CornerRadius, Frame, Layout, Margin, RichText, ScrollArea, Stroke, TextEdit, Ui};
use lightsmith_ui::icons::icon;
use lightsmith_ui::tokens::*;
use lightsmith_ui::widgets::{badge, divider, strong, theme, Kind, Status};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepState { Waiting, Running, Done }

#[derive(Clone, Debug)]
pub struct Step { pub name: String, pub state: StepState, pub seconds: f64, pub note: String }

#[derive(Clone, Debug, PartialEq)]
pub enum View { Start, Working, Result, Failed(String), Lost(String), Stopped }

pub const BITS: [&str; 5] = ["2", "3", "4", "5", "6"];

pub struct Screen {
    pub job: Job,
    /// A size in GB instead of bits.
    pub by_gb: bool,
    pub bits: usize,
    pub gb: String,
    pub view: View,
    pub steps: Vec<Step>,
    /// What the run warned about.
    pub warnings: Vec<String>,
    pub report: Option<Value>,
    /// What `wicktrim check` said: name, good, how to fix it.
    pub checks: Vec<(String, bool, String)>,
    pub room: Option<(f64, bool)>,
    pub check_problem: Option<String>,
    checking: Option<Run>,
    run: Option<Run>,
    began: Option<Instant>,
    picked: Option<Receiver<(Pick, PathBuf)>>,
    settings: Option<PathBuf>,
    logo: Option<egui::TextureHandle>,
}

#[derive(Clone, Copy)]
enum Pick { Model, Prompts, Beat, Out, Llama }

impl Screen {
    /// `settings`: the file the choices are kept in. None keeps nothing (pictures and tests).
    pub fn new(settings: Option<PathBuf>) -> Self {
        let mut s = Screen { job: Job::default(), by_gb: false, bits: 1, gb: String::new(), view: View::Start, steps: vec![], warnings: vec![], report: None, checks: vec![], room: None,
            check_problem: None, checking: None, run: None, began: None, picked: None, settings, logo: None };
        if let Some(v) = s.settings.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str::<Value>(&t).ok()) { s.load(&v); }
        s
    }

    fn load(&mut self, v: &Value) {
        let t = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        self.job = Job { model: t("model"), prompts: t("prompts"), beat: t("beat"), out: t("out"), llama: t("llama"), size: String::new() };
        self.gb = t("gb");
        self.by_gb = v["by_gb"].as_bool().unwrap_or(false);
        self.bits = (v["bits"].as_u64().unwrap_or(1) as usize).min(BITS.len() - 1);
    }

    fn save(&self) {
        let Some(p) = &self.settings else { return };
        let j = &self.job;
        let v = json!({ "model": j.model, "prompts": j.prompts, "beat": j.beat, "out": j.out, "llama": j.llama, "gb": self.gb, "by_gb": self.by_gb, "bits": self.bits });
        if let Some(d) = p.parent() { let _ = std::fs::create_dir_all(d); }
        let _ = std::fs::write(p, v.to_string());
    }

    pub fn job(&self) -> Job {
        let gb = self.gb.trim().trim_end_matches(['G', 'B', 'g', 'b']).trim().replace(',', ".");
        Job { size: if self.by_gb { format!("{gb}GB") } else { BITS[self.bits].into() }, ..self.job.clone() }
    }

    /// Look again at what this computer has.
    pub fn check(&mut self, ctx: &egui::Context) {
        self.checks.clear();
        self.room = None;
        self.check_problem = None;
        let mut a = vec!["check".to_string(), "--progress".into()];
        a.extend(llama_args(&self.job.llama));
        let c = ctx.clone();
        match Run::start(&program(), &a, move || c.request_repaint()) { Ok(r) => self.checking = Some(r), Err(e) => self.check_problem = Some(e) }
    }

    pub fn start(&mut self, ctx: &egui::Context) {
        let j = self.job();
        if j.problem().is_some() || self.run.is_some() { return; }
        self.save();
        self.steps.clear();
        self.report = None;
        self.began = Some(Instant::now());
        let c = ctx.clone();
        match Run::start(&program(), &j.args(), move || c.request_repaint()) {
            Ok(r) => {
                // the clock beside the running step. This window's drawing library takes "repaint in a second" as "repaint now", over and over
                let (c, alive) = (ctx.clone(), Arc::downgrade(&r.alive));
                std::thread::spawn(move || while alive.upgrade().is_some() { c.request_repaint(); std::thread::sleep(std::time::Duration::from_secs(1)); });
                self.run = Some(r); self.view = View::Working;
            }
            Err(e) => self.view = View::Failed(e),
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut r) = self.run.take() {
            r.stop();
            std::thread::spawn(move || drop(r)); // waiting for it to end must not hold the window
            self.view = View::Stopped;
        }
    }

    /// One line from a run.
    pub fn heard(&mut self, v: &Value) {
        if let Some(l) = v["steps"].as_array() {
            self.warnings.clear();
            self.steps = l.iter().filter_map(Value::as_str).map(|n| Step { name: n.into(), state: StepState::Waiting, seconds: 0.0, note: String::new() }).collect();
        }
        if let (Some(n), Some(note)) = (v["step"].as_str(), v["note"].as_str()) {
            if let Some(s) = self.steps.iter_mut().find(|s| s.name == n) { s.note = note.into(); }
        } else if let Some(n) = v["step"].as_str() {
            if let Some(s) = self.steps.iter_mut().find(|s| s.name == n) {
                s.state = if v["state"] == "done" { StepState::Done } else { StepState::Running };
                s.seconds = v["seconds"].as_f64().unwrap_or(0.0);
                self.began = Some(Instant::now());
            }
        }
        if let Some(w) = v["warning"].as_str() { self.warnings.push(w.into()); }
        if let Some(e) = v["failed"].as_str() { self.view = View::Failed(e.into()); }
        if let Some(e) = v["lost"].as_str() { self.view = View::Lost(for_window(e)); }
        if v["finished"] == true {
            let p = Path::new(self.job.out.trim()).join("report.json");
            match std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()) {
                Some(r) => { self.report = Some(r); self.view = View::Result; }
                None => self.view = View::Failed(format!("The run ended but its report could not be read: {}", p.display())),
            }
        }
        if let Some(e) = v["ended"].as_str() {
            self.run = None;
            if self.view == View::Working { self.view = View::Failed(if e.is_empty() { "The program ended without saying why.".into() } else { e.into() }); }
        }
    }

    /// Take in what the programs said since the last frame.
    pub fn pump(&mut self) {
        let said: Vec<Value> = self.run.iter().flat_map(|r| r.lines.try_iter()).collect();
        for v in &said { self.heard(v); }
        let said: Vec<Value> = self.checking.iter().flat_map(|r| r.lines.try_iter()).collect();
        for v in &said { self.heard_check(v); }
        if let Some(Ok((what, p))) = self.picked.as_ref().map(|r| r.try_recv()) {
            let p = p.to_string_lossy().to_string();
            match what { Pick::Model => self.job.model = p, Pick::Prompts => self.job.prompts = p, Pick::Beat => self.job.beat = p, Pick::Out => self.job.out = p, Pick::Llama => { self.job.llama = p; self.checks.clear(); } }
            self.picked = None;
            self.save();
        }
    }

    pub fn heard_check(&mut self, v: &Value) {
        if let Some(n) = v["check"].as_str() { self.checks.push((n.into(), v["ok"] == true, v["fix"].as_str().unwrap_or_default().into())); }
        if let Some(r) = v["room"].as_f64() { self.room = Some((r, v["card"] == true)); }
        if let Some(e) = v["ended"].as_str() {
            self.checking = None;
            if self.checks.is_empty() { self.check_problem = Some(if e.is_empty() { "The wicktrim program said nothing.".into() } else { e.into() }); }
        }
    }

    pub fn ready(&self) -> bool { !self.checks.is_empty() && self.checking.is_none() && self.checks.iter().all(|c| c.1) }

    fn pick(&mut self, ctx: &egui::Context, what: Pick) {
        let (tx, rx) = channel();
        self.picked = Some(rx);
        let c = ctx.clone();
        std::thread::spawn(move || {
            let d = rfd::FileDialog::new();
            let p = match what {
                Pick::Beat => d.set_title("The file to beat").add_filter("Model file", &["gguf"]).pick_file(),
                Pick::Prompts => d.set_title("Your prompts").add_filter("Prompts", &["txt", "jsonl"]).pick_file(),
                Pick::Model => d.set_title("The model's folder").pick_folder(),
                Pick::Out => d.set_title("Save in").pick_folder(),
                Pick::Llama => d.set_title("Your llama.cpp folder").pick_folder(),
            };
            if let Some(p) = p { let _ = tx.send((what, p)); }
            c.request_repaint();
        });
    }

    pub fn show(&mut self, ui: &mut Ui) {
        self.pump();
        let t = theme(ui);
        ui.painter().rect_filled(ui.max_rect(), CornerRadius::ZERO, t.background);
        let all = ui.max_rect().shrink(SPACE[4]);
        let left = egui::Rect::from_min_size(all.min, egui::vec2(340.0_f32.min(all.width() * 0.45), all.height()));
        let right = egui::Rect::from_min_max(egui::pos2(left.right() + SPACE[4], all.top()), all.max);
        ui.scope_builder(egui::UiBuilder::new().id_salt("form").max_rect(left).layout(Layout::top_down(Align::Min)), |ui| {
            ScrollArea::vertical().id_salt("form-scroll").show(ui, |ui| self.form(ui));
        });
        ui.scope_builder(egui::UiBuilder::new().id_salt("work").max_rect(right).layout(Layout::top_down(Align::Min)), |ui| {
            card(ui, |ui| {
                let h = ui.available_height();
                ScrollArea::vertical().id_salt("work-scroll").max_height(h).auto_shrink([false, false]).show(ui, |ui| match self.view.clone() {
                    View::Start => self.start_view(ui),
                    View::Working => self.working(ui),
                    View::Result => self.result(ui),
                    View::Failed(e) => self.ended(ui, Status::Bad, "Failed", "The run failed", &e),
                    View::Lost(e) => self.lost(ui, &e),
                    View::Stopped => self.ended(ui, Status::Off, "Stopped", "The run was stopped", "What it had finished is kept. Start it again to go on from there."),
                });
            });
        });
    }

    fn form(&mut self, ui: &mut Ui) {
        let t = theme(ui);
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let ctx = ui.ctx().clone();
            let logo = self.logo.get_or_insert_with(|| crate::logo::picture(&ctx));
            ui.add(egui::Image::new((logo.id(), egui::Vec2::splat(44.0))));
            ui.label(strong("WickTrim", DISPLAY).color(t.text));
        });
        ui.label(RichText::new("Squeeze a model to an exact file size.").color(t.muted));
        ui.add_space(SPACE[3]);
        let ctx = ui.ctx().clone();
        let mut want = None;
        ui.add_enabled_ui(self.view != View::Working, |ui| {
            if field(ui, "Model", "A Hugging Face name, or a folder with the original weights", &mut self.job.model, "Qwen/Qwen3-0.6B", Some("folder")) { want = Some(Pick::Model); }
            let sized = self.job.beat.trim().is_empty();
            label(ui, "Size", if !sized { "The same as the file to beat" } else if self.by_gb { "The file stays under this size" } else { "Bits for each weight. Fewer bits, smaller file" });
            ui.add_enabled_ui(sized, |ui| ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = SPACE[0];
                for (i, b) in BITS.iter().enumerate() { if choice(ui, b, !self.by_gb && self.bits == i) { self.bits = i; self.by_gb = false; } }
                if choice(ui, "GB", self.by_gb) { self.by_gb = true; }
                if self.by_gb { boxed(ui, |ui| { ui.add(TextEdit::singleline(&mut self.gb).hint_text("14").frame(Frame::NONE).desired_width(f32::INFINITY)); }); }
            }));
            ui.add_space(SPACE[2]);
            if field(ui, "Your prompts (optional)", "One a line. The rounding is fitted to the model's answers", &mut self.job.prompts, "Public text is used without them", Some("document")) { want = Some(Pick::Prompts); }
            if field(ui, "File to beat (optional)", "Another maker's finished file. Yours gets the same size", &mut self.job.beat, "Only llama.cpp's own files", Some("document")) { want = Some(Pick::Beat); }
            if field(ui, "Save in", "", &mut self.job.out, "A folder with plenty of room", Some("folder")) { want = Some(Pick::Out); }
        });
        ui.add_space(SPACE[3]);
        if let Some(w) = want { self.pick(&ctx, w); }
        if self.view == View::Working {
            if button(ui, Kind::Secondary, Some("close"), "Stop").clicked() { self.stop(); }
        } else {
            let p = self.job().problem();
            ui.horizontal(|ui| {
                ui.add_enabled_ui(p.is_none(), |ui| if button(ui, Kind::Primary, None, "Make the file").clicked() { self.start(&ctx); });
                if let Some(p) = p { ui.label(RichText::new(p).size(SMALL).color(t.muted)); }
            });
        }
    }

    fn start_view(&mut self, ui: &mut Ui) {
        let t = theme(ui);
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            ui.label(strong("This computer", TITLE));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.checking.is_none() && button(ui, Kind::Ghost, None, "Check again").clicked() { self.check(&ctx); }
                let (s, w) = if self.checking.is_some() { (Status::Busy, "Checking") } else if self.ready() { (Status::Ok, "Ready") }
                    else if self.checks.is_empty() && self.check_problem.is_none() { (Status::Off, "Not checked") } else { (Status::Warn, "Something is missing") };
                badge(ui, s, w);
            });
        });
        ui.add_space(SPACE[2]);
        if let Some(e) = &self.check_problem { ui.label(RichText::new(e).color(t.danger)); ui.add_space(SPACE[2]); }
        ui.spacing_mut().item_spacing.y = 6.0;
        for (name, ok, fix) in &self.checks {
            ui.horizontal(|ui| {
                ui.set_height(20.0);
                mark(ui, if *ok { "check" } else { "warning" }, if *ok { t.success } else { t.warning });
                ui.add(egui::Label::new(name).truncate());
            });
            if !ok { ui.indent(name, |ui| ui.label(RichText::new(fix).size(SMALL).color(t.muted))); }
        }
        if let Some((bytes, card)) = self.room {
            ui.add_space(SPACE[2]);
            ui.label(RichText::new(format!("Models up to about {:.0} GB on disk fit {}.", bytes / 1e9, if card { "on the graphics card" } else { "in memory. There is no graphics card PyTorch can use, so this will be slow" })).color(t.muted));
        }
        ui.add_space(SPACE[3]);
        let ctx = ui.ctx().clone();
        if field(ui, "llama.cpp folder", "Where you built llama.cpp", &mut self.job.llama, "llama.cpp", Some("folder")) { self.pick(&ctx, Pick::Llama); }
    }

    fn working(&mut self, ui: &mut Ui) {
        let t = theme(ui);
        let done = self.steps.iter().filter(|s| s.state == StepState::Done).count();
        ui.horizontal(|ui| {
            ui.label(strong("Making the file", TITLE));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| { badge(ui, Status::Busy, &if self.steps.is_empty() { "Starting".into() } else { format!("{done} of {} steps", self.steps.len()) }); });
        });
        ui.add_space(SPACE[1]);
        ui.label(RichText::new("Every part of the model is tested alone at every size first, which takes hours. What is finished is kept if you stop.").size(SMALL).color(t.muted));
        ui.add_space(SPACE[2]);
        warned(ui, &self.warnings);
        let now = self.began.map_or(0.0, |b| b.elapsed().as_secs_f64());
        ui.spacing_mut().item_spacing.y = 6.0;
        for s in &self.steps {
            ui.horizontal(|ui| {
                ui.set_height(20.0);
                match s.state {
                    StepState::Done => mark(ui, "check", t.success),
                    StepState::Running => mark(ui, "chevronRight", t.accent),
                    StepState::Waiting => { ui.add_space(ICON_SMALL + ui.spacing().item_spacing.x); }
                }
                let name = sentence(&s.name);
                ui.label(if s.state == StepState::Running { strong(&name, BODY).color(t.text) } else { RichText::new(name).color(if s.state == StepState::Done { t.text } else { t.muted }) });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let sec = match s.state { StepState::Done => s.seconds, StepState::Running => now, StepState::Waiting => return };
                    ui.label(RichText::new(duration(sec)).size(SMALL).color(t.muted));
                });
            });
            if s.state == StepState::Running && !s.note.is_empty() {
                ui.horizontal(|ui| { ui.add_space(ICON_SMALL + ui.spacing().item_spacing.x); ui.label(RichText::new(&s.note).size(SMALL).color(t.muted)); });
            }
        }
    }

    fn result(&mut self, ui: &mut Ui) {
        let t = theme(ui);
        let Some(r) = self.report.clone() else { return };
        let word = r["verdict"].as_str().unwrap_or("");
        let (s, w, line) = verdict(word);
        ui.horizontal(|ui| {
            ui.label(strong("Result", TITLE));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| { badge(ui, s, w); });
        });
        ui.add_space(SPACE[1]);
        ui.label(line);
        warned(ui, &r["warnings"].as_array().map(|l| l.iter().filter_map(Value::as_str).map(String::from).collect::<Vec<_>>()).unwrap_or_default());
        if r["beat"].is_null() { ui.label(RichText::new("Only llama.cpp's own files were tested against. Name another maker's file to see whether yours beats it.").size(SMALL).color(t.muted)); }
        ui.add_space(SPACE[3]);
        table(ui, &r, "test", "Closeness to the full model, on Wikipedia");
        for (which, title) in [("code", "The same, on source code"), ("medicine", "The same, on medicine"), ("science", "The same, on science and engineering"), ("math", "The same, on math"),
            ("tools", "The same, on tool calls"), ("long", "The same, on long chats"), ("pictures", "The same, on questions about pictures"), ("yours", "The same, on answers to your held-back prompts")] {
            if r["results"][which].is_object() { ui.add_space(SPACE[3]); table(ui, &r, which, title); }
        }
        ui.add_space(SPACE[2]);
        ui.label(RichText::new("KLD is how far a file's next words are from the full model's. Lower is closer.").size(SMALL).color(t.muted));
        ui.add_space(SPACE[3]);
        ui.label(strong(r["file"].as_str().unwrap_or(""), BODY));
        ui.add_space(SPACE[1]);
        let out = PathBuf::from(self.job.out.trim());
        ui.horizontal(|ui| {
            if button(ui, Kind::Primary, Some("folder"), "Open folder").clicked() { let _ = open::that_detached(&out); }
            if button(ui, Kind::Secondary, Some("document"), "Open report").clicked() { let _ = open::that_detached(out.join("report.md")); }
            if button(ui, Kind::Ghost, None, "Done").clicked() { self.view = View::Start; }
        });
    }

    /// A check said no, so nothing was rounded.
    fn lost(&mut self, ui: &mut Ui, text: &str) {
        self.told(ui, Status::Warn, "Stopped early", "A check stopped this run", text);
        if button(ui, Kind::Secondary, None, "Back").clicked() { self.view = View::Start; }
    }

    fn ended(&mut self, ui: &mut Ui, s: Status, word: &str, title: &str, text: &str) {
        self.told(ui, s, word, title, text);
        if button(ui, Kind::Secondary, None, "Back").clicked() { self.view = View::Start; }
    }

    fn told(&self, ui: &mut Ui, s: Status, word: &str, title: &str, text: &str) {
        ui.horizontal(|ui| {
            ui.label(strong(title, TITLE));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| { badge(ui, s, word); });
        });
        ui.add_space(SPACE[2]);
        ui.add(egui::Label::new(text).selectable(true).wrap());
        ui.add_space(SPACE[3]);
    }
}

/// The program's words for a command line, without their indents.
pub fn for_window(text: &str) -> String { text.lines().map(|l| l.trim_start_matches("  ")).collect::<Vec<_>>().join("\n") }

/// The result in a word and a sentence. The words are the program's (report.py).
pub fn verdict(w: &str) -> (Status, &'static str, &'static str) {
    match w {
        "better" => (Status::Ok, "Better", "Closer to the full model than every other file it was tested against."),
        "slower" => (Status::Warn, "Better, but slower", "Closer to the full model than every other file it was tested against, but it writes slower."),
        "tie" => (Status::Off, "Tie", "No clear difference from another file it was tested against. Use the stock file: it is the safer pick."),
        "worse" => (Status::Bad, "Worse", "Another file it was tested against is closer to the full model. Use that one."),
        "broken" => (Status::Bad, "Broken", "Do not use this file. It fails a simple question the full model answers."),
        _ => (Status::Warn, "Unknown", "This report was made by another version of WickTrim."),
    }
}

pub fn sentence(s: &str) -> String {
    if s.starts_with("llama.cpp") { return s.into(); }
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

pub fn duration(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s < 60 { format!("{s} s") } else if s < 3600 { format!("{} min {} s", s / 60, s % 60) } else { format!("{} h {} min", s / 3600, s % 3600 / 60) }
}

fn card(ui: &mut Ui, body: impl FnOnce(&mut Ui)) {
    let t = theme(ui);
    Frame::new().fill(t.surface).stroke(Stroke::new(1.0_f32, t.border)).corner_radius(CornerRadius::same(RADIUS_PANEL)).inner_margin(Margin::same(SPACE[4] as i8)).show(ui, |ui| {
        ui.set_min_size(ui.available_size());
        body(ui);
    });
}

/// Lightsmith's button with its words in the middle (there, at the version used here, they sit 4 points to the right).
fn button(ui: &mut Ui, kind: Kind, icon_name: Option<&str>, text: &str) -> egui::Response {
    let t = theme(ui);
    let (fill, ink, line) = match kind {
        Kind::Primary => (t.accent, t.on_accent, Stroke::NONE),
        Kind::Secondary => (t.surface2, t.text, Stroke::new(1.0_f32, t.border)),
        Kind::Ghost => (egui::Color32::TRANSPARENT, t.text, Stroke::NONE),
        Kind::Danger => (t.danger, egui::Color32::WHITE, Stroke::NONE),
    };
    let words = RichText::new(text).size(BODY).color(ink);
    let b = match icon_name.and_then(|n| icon(ui.ctx(), n, ICON_SMALL, ink)) { Some(i) => egui::Button::image_and_text(i, words), None => egui::Button::new(words) };
    ui.scope(|ui| {
        ui.spacing_mut().button_padding.x = SPACE[2];
        ui.add(b.fill(fill).stroke(line).corner_radius(CornerRadius::same(RADIUS_CONTROL)).min_size(egui::vec2(CONTROL, CONTROL)).wrap_mode(egui::TextWrapMode::Extend))
    }).inner.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// What the run warned about, each with its sign.
fn warned(ui: &mut Ui, all: &[String]) {
    let t = theme(ui);
    for w in all {
        ui.horizontal_top(|ui| { mark(ui, "warning", t.warning); ui.add(egui::Label::new(RichText::new(sentence(w)).size(SMALL)).wrap()); });
        ui.add_space(SPACE[1]);
    }
}

fn mark(ui: &mut Ui, name: &str, c: egui::Color32) { if let Some(i) = icon(ui.ctx(), name, ICON_SMALL, c) { ui.add(i); } }

fn label(ui: &mut Ui, name: &str, about: &str) {
    let t = theme(ui);
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.label(name);
        if !about.is_empty() { ui.label(RichText::new(about).size(SMALL).color(t.muted)); }
    });
}

fn boxed(ui: &mut Ui, body: impl FnOnce(&mut Ui)) {
    let t = theme(ui);
    Frame::new().fill(t.surface2).stroke(Stroke::new(1.0_f32, t.border)).corner_radius(CornerRadius::same(RADIUS_CONTROL)).inner_margin(Margin::symmetric(10, 5)).show(ui, body);
}

/// A named text field, with a button beside it that opens a file window. True when that was clicked.
fn field(ui: &mut Ui, name: &str, about: &str, value: &mut String, hint: &str, pick: Option<&str>) -> bool {
    let mut clicked = false;
    label(ui, name, about);
    ui.horizontal(|ui| {
        let w = ui.available_width() - if pick.is_some() { 92.0 } else { 0.0 };
        ui.allocate_ui(egui::vec2(w, CONTROL), |ui| boxed(ui, |ui| { ui.add(TextEdit::singleline(value).id_salt(name).hint_text(hint).frame(Frame::NONE).desired_width(f32::INFINITY)); }));
        if pick.is_some() { clicked = button(ui, Kind::Secondary, None, "Browse").clicked(); }
    });
    ui.add_space(SPACE[2]);
    clicked
}

fn choice(ui: &mut Ui, text: &str, on: bool) -> bool { button(ui, if on { Kind::Primary } else { Kind::Secondary }, None, text).clicked() }

fn table(ui: &mut Ui, r: &Value, which: &str, title: &str) {
    let t = theme(ui);
    let Some(rows) = r["results"][which].as_object() else { return };
    ui.label(strong(title, SUBTITLE));
    ui.add_space(SPACE[1]);
    let mut rows: Vec<(&String, &Value)> = rows.iter().collect();
    rows.sort_by(|a, b| a.1["kld"].as_f64().partial_cmp(&b.1["kld"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    let most = rows.iter().filter_map(|x| x.1["kld"].as_f64()).fold(1e-9, f64::max);
    let line = |ui: &mut Ui, cells: [RichText; 4], bar: Option<(f64, bool)>| {
        let w = ui.available_width();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (i, (c, k)) in cells.into_iter().zip([0.34, 0.34, 0.16, 0.16]).enumerate() {
                ui.allocate_ui_with_layout(egui::vec2(w * k, 24.0), Layout::left_to_right(Align::Center), |ui| {
                    ui.set_width(w * k);
                    if let (1, Some((f, ours))) = (i, bar) {
                        let (rect, _) = ui.allocate_exact_size(egui::vec2((w * k - 72.0).max(20.0), 8.0), egui::Sense::hover());
                        let mut b = rect;
                        b.set_width((rect.width() * f as f32).max(2.0));
                        ui.painter().rect_filled(b, CornerRadius::same(2), if ours { t.accent } else { t.muted });
                        ui.add_space(SPACE[1]);
                    }
                    ui.label(c);
                });
            }
        });
    };
    let small = |s: &str| RichText::new(s).size(SMALL).color(t.muted);
    line(ui, [small("File"), small("KLD"), small("Size"), small("Speed")], None);
    for (name, v) in rows {
        divider(ui);
        let (k, ours) = (v["kld"].as_f64().unwrap_or(0.0), name == "WickTrim");
        let n = if ours { strong(name, BODY) } else { RichText::new(name) };
        let speed = r["results"]["speed"][name].as_f64().map_or("not measured".into(), |s| format!("{s:.0} t/s"));
        line(ui, [n, RichText::new(format!("{k:.4}")), RichText::new(format!("{:.2} GB", r["bytes"][name].as_f64().unwrap_or(0.0) / 1e9)), RichText::new(speed)], Some((k / most, ours)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled() -> Screen {
        let mut s = Screen::new(None);
        s.job = Job { model: "a/b".into(), out: "x".into(), ..Default::default() };
        s
    }

    #[test]
    fn the_command_is_what_was_filled_in() {
        let mut s = filled();
        assert_eq!(s.job().args(), ["make", "a/b", "--out", "x", "--progress", "--size", "3"]);
        s.by_gb = true;
        for (typed, size) in [("14", "14GB"), ("13,5 gb", "13.5GB"), ("14GB", "14GB")] { s.gb = typed.into(); assert_eq!(s.job().size, size); assert!(s.job().problem().is_none()); }
        s.job.prompts = "p.txt".into(); s.job.llama = "l".into();
        assert_eq!(&s.job().args()[5..], ["--size", "14GB", "--prompts", "p.txt", "--llama", "l"]);
        s.job.beat = "b.gguf".into(); s.gb = String::new();
        assert_eq!(&s.job().args()[5..], ["--prompts", "p.txt", "--beat", "b.gguf", "--llama", "l"]);
        assert!(s.job().problem().is_none());
    }

    #[test]
    fn a_job_says_what_is_missing() {
        assert_eq!(Screen::new(None).job().problem(), Some("Choose a model"));
        let mut s = filled();
        s.by_gb = true;
        assert_eq!(s.job().problem(), Some("Give the file size in GB"));
        for bad in ["big", "-3", "0"] { s.gb = bad.into(); assert!(s.job().problem().is_some(), "{bad}"); }
    }

    #[test]
    fn steps_follow_the_program() {
        let mut s = filled();
        s.view = View::Working;
        s.heard(&json!({ "steps": ["one", "two"] }));
        s.heard(&json!({ "step": "one", "state": "done", "seconds": 61.5 }));
        s.heard(&json!({ "step": "two", "state": "running" }));
        assert_eq!(s.steps.iter().map(|x| x.state).collect::<Vec<_>>(), [StepState::Done, StepState::Running]);
        s.heard(&json!({ "step": "two", "note": "81 of 190 tests, about 8 min left" }));
        assert_eq!((s.steps[1].state, s.steps[1].note.as_str()), (StepState::Running, "81 of 190 tests, about 8 min left"));
        s.heard(&json!({ "warning": "reads wiki badly" }));
        assert_eq!(s.warnings, ["reads wiki badly"]);
        s.heard(&json!({ "failed": "no room" }));
        s.heard(&json!({ "ended": "noise" }));
        assert_eq!(s.view, View::Failed("no room".into()));
    }

    #[test]
    fn a_plan_that_would_lose_is_not_a_failure() {
        let mut s = filled();
        s.view = View::Working;
        s.heard(&json!({ "lost": "Stopped.\n  - further" }));
        s.heard(&json!({ "ended": "" }));
        assert_eq!(s.view, View::Lost("Stopped.\n- further".into()));
        s.job.beat = "b.gguf".into();
        assert_eq!(&s.job().args()[5..], ["--beat", "b.gguf"]);
    }

    #[test]
    fn a_run_that_just_ends_is_a_failure() {
        let mut s = filled();
        s.view = View::Working;
        s.heard(&json!({ "ended": "Killed" }));
        assert_eq!(s.view, View::Failed("Killed".into()));
    }

    #[test]
    fn every_result_word_has_its_text() {
        for w in ["better", "slower", "tie", "worse", "broken"] { assert_ne!(verdict(w).1, "Unknown"); }
        let py = include_str!("../../src/wicktrim/report.py");
        for w in ["better", "slower", "tie", "worse", "broken"] { assert!(py.contains(&format!("\"{w}\":"))); }
        assert_eq!((duration(5.9), duration(125.0), duration(7300.0)), ("5 s".into(), "2 min 5 s".into(), "2 h 1 min".into()));
    }

    #[test]
    fn choices_are_kept() {
        let p = std::env::temp_dir().join(format!("wicktrim-test-{}.json", std::process::id()));
        let mut s = Screen::new(Some(p.clone()));
        s.job.model = "a/b".into(); s.by_gb = true; s.gb = "9".into();
        s.save();
        let b = Screen::new(Some(p.clone()));
        std::fs::remove_file(p).unwrap();
        assert_eq!((b.job().model, b.job().size), ("a/b".to_string(), "9GB".to_string()));
    }
}
