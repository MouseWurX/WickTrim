//! WickTrim's window. All the work is the `wicktrim` program's (Python): this starts it with `--progress`, reads one line
//! of JSON for each thing that happens, and shows it. `Screen::show` draws into any egui area, so Lightsmith can use it as
//! a page.
pub mod logo;
pub mod run;
pub mod screen;
pub use screen::Screen;
