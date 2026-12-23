#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use egui_software_backend::{SoftwareBackend, SoftwareBackendAppConfiguration};
use lightsmith_ui::tokens::Theme;
use std::path::PathBuf;
use wicktrim_app::Screen;

struct App(Screen);

impl egui_software_backend::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut SoftwareBackend) { self.0.show(ui); }
}

/// Where the choices are kept between runs.
fn settings() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let d = if cfg!(windows) { var("APPDATA") } else if cfg!(target_os = "macos") { var("HOME").map(|h| h.join("Library/Application Support")) }
        else { var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|h| h.join(".config"))) };
    Some(d?.join("wicktrim").join("window.json"))
}

fn main() {
    let light = std::env::args().any(|a| a == "--light");
    let cfg = SoftwareBackendAppConfiguration::new().inner_size(Some(egui::vec2(980.0, 680.0))).min_inner_size(Some(egui::vec2(760.0, 480.0))).title(Some("WickTrim".to_string()))
        .icon(Some(std::sync::Arc::new(wicktrim_app::logo::window_icon())));
    let r = egui_software_backend::run_app_with_software_backend(cfg, move |ctx| {
        lightsmith_ui::install(&ctx, if light { Theme::light() } else { Theme::dark() });
        ctx.all_styles_mut(|s| s.visuals.text_cursor.blink = false); // a blinking cursor would redraw the window without a pause
        let mut s = Screen::new(settings());
        s.check(&ctx);
        App(s)
    });
    if let Err(e) = r { eprintln!("WickTrim couldn't open a window: {e:?}"); std::process::exit(1); }
}
