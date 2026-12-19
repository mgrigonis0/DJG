// SHP-Harmo desktop shell: opens the window with the UI and starts the background process (the Python "sidecar"
// in app/backend: storage, library scan, analysis, local API). The sidecar prints {"port","token"} once it listens;
// the UI asks for them with the `backend_info` command. The sidecar exits when the app quits (its stdin closes).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::Manager;

#[derive(Clone, serde::Serialize, Default)]
struct BackendInfo {
    port: u16,
    token: String,
    error: Option<String>,
}

struct Backend {
    info: Arc<Mutex<BackendInfo>>,
    child: Mutex<Option<Child>>,
}

#[tauri::command]
fn backend_info(state: tauri::State<Backend>) -> Result<Option<BackendInfo>, String> {
    let i = state.info.lock().unwrap().clone();
    if let Some(e) = i.error {
        return Err(e);
    }
    Ok(if i.port > 0 { Some(i) } else { None })
}

fn backend_command(app: &tauri::AppHandle) -> Command {
    // Bundled app: Contents/Resources/backend/djg-backend (PyInstaller folder). Development: python3 app/backend/djg_main.py
    if let Ok(res) = app.path().resource_dir() {
        let exe = res.join("backend").join("djg-backend");
        if exe.exists() {
            return Command::new(exe);
        }
    }
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../backend/djg_main.py");
    let mut c = Command::new(std::env::var("DJG_PYTHON").unwrap_or_else(|_| "python3".into()));
    c.arg(script);
    c
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let info = Arc::new(Mutex::new(BackendInfo::default()));
            let mut cmd = backend_command(app.handle());
            // the background process's messages and errors go to ~/Library/Logs/SHP-Harmo/backend.log
            let log = app.path().home_dir().ok().and_then(|h| {
                let dir = h.join("Library").join("Logs").join("SHP-Harmo");
                std::fs::create_dir_all(&dir).ok()?;
                std::fs::File::create(dir.join("backend.log")).ok()
            });
            let err = match log { Some(f) => Stdio::from(f), None => Stdio::inherit() };
            cmd.arg("--watch-stdin").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(err);
            let child = match cmd.spawn() {
                Ok(mut child) => {
                    let out = child.stdout.take().unwrap();
                    let inf = info.clone();
                    std::thread::spawn(move || {
                        let mut lines = BufReader::new(out).lines();
                        match lines.next() {
                            Some(Ok(line)) => match serde_json::from_str::<serde_json::Value>(&line) {
                                Ok(v) => {
                                    let mut i = inf.lock().unwrap();
                                    i.port = v["port"].as_u64().unwrap_or(0) as u16;
                                    i.token = v["token"].as_str().unwrap_or("").to_string();
                                }
                                Err(e) => inf.lock().unwrap().error = Some(format!("background process said: {line} ({e})")),
                            },
                            _ => inf.lock().unwrap().error = Some("the background process stopped before it was ready".into()),
                        }
                        for _ in lines {} // keep draining so it never blocks on a full pipe
                    });
                    Some(child)
                }
                Err(e) => {
                    info.lock().unwrap().error = Some(format!("could not start the background process: {e}"));
                    None
                }
            };
            app.manage(Backend { info, child: Mutex::new(child) });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![backend_info])
        .build(tauri::generate_context!())
        .expect("error while building SHP-Harmo")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(mut c) = app.state::<Backend>().child.lock().unwrap().take() {
                    let _ = c.kill();
                }
            }
        });
}
