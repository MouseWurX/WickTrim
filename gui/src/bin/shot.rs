//! Pictures of every screen with no window:  wicktrim-shot OUT_DIR [REPORT.json]
//! The numbers in them are made up unless a report is given.
use egui::{Context, RawInput, Rect, Vec2};
use egui_software_backend::{BufferMutRef, ColorFieldOrder, EguiSoftwareRender};
use lightsmith_ui::tokens::Theme;
use serde_json::{json, Value};
use wicktrim_app::screen::{Screen, View};

fn shot(r: &mut EguiSoftwareRender, ctx: &Context, s: &mut Screen, path: std::path::PathBuf) {
    let (size, scale) = (Vec2::new(980.0, 680.0), 2.0);
    let (w, h) = ((size.x * scale) as usize, (size.y * scale) as usize);
    let mut buf = vec![[0u8; 4]; w * h];
    for i in 0..4 {
        ctx.set_pixels_per_point(scale);
        let out = ctx.run_ui(RawInput { screen_rect: Some(Rect::from_min_size(Default::default(), size)), time: Some(i as f64), ..Default::default() }, |ui| s.show(ui));
        let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        r.render(&mut BufferMutRef::new(&mut buf, w, h), &prims, &out.textures_delta, out.pixels_per_point);
    }
    let mut pm = resvg::tiny_skia::Pixmap::new(w as u32, h as u32).unwrap();
    for (d, s) in pm.data_mut().chunks_exact_mut(4).zip(&buf) { d.copy_from_slice(&[s[0], s[1], s[2], 255]); }
    pm.save_png(path).unwrap();
}

fn main() {
    let mut a = std::env::args().skip(1);
    let out = std::path::PathBuf::from(a.next().unwrap_or_else(|| ".".into()));
    std::fs::create_dir_all(&out).unwrap();
    let report: Value = a.next().map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|| json!({
        "verdict": "better", "file": "Wicked-Example-4B-1.7GB-IQ3_XXS.gguf", "bytes": { "WickTrim": 1.7e9, "stock IQ3_XXS": 1.7e9, "llama.cpp planner": 1.7e9 },
        "results": { "test": { "WickTrim": { "kld": 0.1 }, "stock IQ3_XXS": { "kld": 0.2 }, "llama.cpp planner": { "kld": 0.15 } }, "code": { "WickTrim": { "kld": 0.08 }, "stock IQ3_XXS": { "kld": 0.17 }, "llama.cpp planner": { "kld": 0.12 } }, "speed": { "WickTrim": 100.0, "stock IQ3_XXS": 100.0, "llama.cpp planner": 100.0 } } }));
    let ctx = Context::default();
    lightsmith_ui::install(&ctx, Theme::dark());
    let mut r = EguiSoftwareRender::new(ColorFieldOrder::Rgba);
    let mut s = Screen::new(None);
    s.job.model = "Qwen/Qwen3-0.6B".into();
    s.job.out = "models/qwen3-3bit".into();
    for (n, ok, fix) in [("Python 3.12", true, ""), ("torch", true, ""), ("transformers", true, ""), ("llama.cpp", false, "Not found. Build llama.cpp, then choose its folder below."), ("WickTrim's own scripts", true, "")] {
        s.heard_check(&json!({ "check": n, "ok": ok, "fix": fix }));
    }
    s.heard_check(&json!({ "room": 12.8e9, "card": true }));
    shot(&mut r, &ctx, &mut s, out.join("start.png"));
    let py = include_str!("../../../src/wicktrim/make.py");
    let names: Vec<&str> = py.split("STEPS = (").nth(1).unwrap().split("\")").next().unwrap().split('"').filter(|x| !x.trim().trim_matches(',').trim().is_empty()).collect();
    s.view = View::Working;
    s.heard(&json!({ "steps": names }));
    for (n, t) in names.iter().zip([6.0, 10.0, 3.0, 1.0, 197.0, 305.0, 2.0]) { s.heard(&json!({ "step": n, "state": "done", "seconds": t })); }
    s.heard(&json!({ "step": names[7], "state": "running" }));
    s.heard(&json!({ "step": names[7], "note": "1,480 of 3,700 tests, about 3 h 5 min left" }));
    shot(&mut r, &ctx, &mut s, out.join("working.png"));
    s.heard(&json!({ "warning": "the full model itself reads the wiki text badly (perplexity over 25). Some chat models do that with plain text. Their prices on it can't be trusted, and may not add up" }));
    shot(&mut r, &ctx, &mut s, out.join("warned.png"));
    s.heard(&json!({ "lost": "Stopped before the slow part: this plan would not beat Other-4B-IQ3_XXS.\n  - Wikipedia: 0.1200 against 0.1100, 9.1% more drift (needs 2% less)\n  - code: 0.0900 against 0.1000, 10.0% less drift\nWhat you can do: use Other-4B-IQ3_XXS, or ask for another size." }));
    shot(&mut r, &ctx, &mut s, out.join("stopped-early.png"));
    s.report = Some(report);
    s.view = View::Result;
    shot(&mut r, &ctx, &mut s, out.join("result.png"));
}
