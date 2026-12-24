//! The `wicktrim` program as a child process.
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};

/// What to make, as the person filled it in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Job { pub model: String, pub size: String, pub prompts: String, pub beat: String, pub out: String, pub llama: String }

impl Job {
    pub fn args(&self) -> Vec<String> {
        let mut a: Vec<String> = ["make", self.model.trim(), "--out", self.out.trim(), "--progress"].map(String::from).into();
        if self.beat.trim().is_empty() { a.extend(["--size".into(), self.size.trim().into()]); } // the file to beat sets the size
        if !self.prompts.trim().is_empty() { a.extend(["--prompts".into(), self.prompts.trim().into()]); }
        if !self.beat.trim().is_empty() { a.extend(["--beat".into(), self.beat.trim().into()]); }
        a.extend(llama_args(&self.llama));
        a
    }
    /// The first thing that is missing, in plain words.
    pub fn problem(&self) -> Option<&'static str> {
        if self.model.trim().is_empty() { return Some("Choose a model"); }
        if self.model.trim().starts_with('-') { return Some("That is not a model name"); }
        let sized = self.beat.trim().is_empty();
        if sized && (self.size.trim().is_empty() || self.size.trim() == "GB") { return Some("Give the file size in GB"); }
        if sized && self.size.strip_suffix("GB").is_some_and(|n| !n.trim().parse::<f64>().is_ok_and(|n| n > 0.0 && n.is_finite())) { return Some("The file size must be a number of GB"); }
        if self.out.trim().is_empty() { return Some("Choose a folder to save in"); }
        None
    }
}

pub fn llama_args(folder: &str) -> Vec<String> {
    if folder.trim().is_empty() { vec![] } else { vec!["--llama".into(), folder.trim().into()] }
}

/// Where the program is: the WICKTRIM variable, beside this window's own file, a `.venv` there, then the usual places.
pub fn program() -> PathBuf {
    if let Some(p) = std::env::var_os("WICKTRIM") { return p.into(); }
    let name = if cfg!(windows) { "wicktrim.exe" } else { "wicktrim" };
    let here = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    [here.join(name), here.join(".venv").join(if cfg!(windows) { "Scripts" } else { "bin" }).join(name)].into_iter().find(|p| p.is_file()).unwrap_or(name.into())
}

/// A running program. Dropping it, or `stop`, closes its input, which is how it knows to stop with everything it started.
pub struct Run { pub lines: Receiver<Value>, pub alive: Arc<()>, child: Child }

impl Run {
    pub fn start(program: &Path, args: &[String], wake: impl Fn() + Send + 'static) -> Result<Run, String> {
        let mut c = Command::new(program);
        c.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).env("PYTHONUTF8", "1");
        #[cfg(windows)]
        { use std::os::windows::process::CommandExt; c.creation_flags(0x0800_0000); } // no console window
        let mut child = c.spawn().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "The wicktrim program is not installed, or not where this window looks for it. Install it with: pip install ./WickTrim".to_string(),
            _ => format!("The wicktrim program did not start: {e}"),
        })?;
        let (tx, lines) = channel();
        // what it writes beside its JSON lines (warnings, a crash): only the end is kept, for a run that ends without a reason
        let err = Arc::new(Mutex::new(Vec::<u8>::new()));
        let (mut e, keep) = (child.stderr.take().unwrap(), err.clone());
        let reader = std::thread::spawn(move || {
            let mut b = [0u8; 4096];
            while let Ok(n) = e.read(&mut b) {
                if n == 0 { break; }
                let mut k = keep.lock().unwrap();
                k.extend_from_slice(&b[..n]);
                let over = k.len().saturating_sub(4000);
                k.drain(..over);
            }
        });
        let out = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines() {
                let Ok(l) = l else { break };
                if let Ok(v) = serde_json::from_str::<Value>(&l) { if v.is_object() && tx.send(v).is_err() { return; } wake(); }
            }
            let _ = reader.join();
            let _ = tx.send(serde_json::json!({ "ended": String::from_utf8_lossy(&err.lock().unwrap()).trim() }));
            wake();
        });
        Ok(Run { lines, alive: Arc::new(()), child })
    }
    pub fn stop(&mut self) { drop(self.child.stdin.take()); }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.stop();
        // it needs a moment to end what it started; a program that doesn't is ended here
        for _ in 0..50 {
            if !matches!(self.child.try_wait(), Ok(None)) { return; }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
