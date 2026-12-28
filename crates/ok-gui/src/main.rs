//! Standalone developer launcher for `ok-gui` (official release ships the unified `ok-cfd.exe`).

fn main() {
    let res = if std::env::args().any(|a| a == "--smoke-test") {
        ok_gui::run_smoke_test()
    } else {
        ok_gui::run_gui()
    };
    if let Err(err) = res {
        eprintln!("ok-gui error: {err}");
        std::process::exit(1);
    }
}
