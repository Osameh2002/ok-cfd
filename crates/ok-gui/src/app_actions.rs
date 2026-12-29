//! Child module of [`crate::app`] housing save/load, lab-loading, and BYOK/tool dispatch
//! methods so `app.rs` stays well below its size ceiling (`<= 94,180` bytes).

use std::sync::mpsc;

use ok_core::sha256_file;
use ok_io::save_okproj;
use serde_json::json;

use super::{OkGuiApp, StatusState, RELEASE_LABEL};
use crate::ai_hub::{spawn_approved_tool, spawn_byok_turn, ByokRequest};
use crate::project_bridge::{build_okproj_from_gui, lab_okproj_path, BUILTIN_LABS};
use crate::ui::console_dock::ConsoleLevel;
use crate::ui::ribbon::RibbonTab;
use crate::ui::task_page::TaskPageAction;
use crate::worker::{
    build_case_spec_from_params, build_simple_from_custom_msh, default_custom_bcs_for_patches,
    inspect_gmsh_for_gui, run_gui_gci_study, save_case_spec_json, CaseChoice,
};

impl OkGuiApp {
    pub(super) fn save_project_to_path(&mut self, path: &std::path::Path) {
        let tol = 10.0_f64.powf(self.residual_tol_exp);
        let case_name = self
            .snapshot
            .as_ref()
            .map_or_else(|| "ok_cfd_project".to_owned(), |s| s.case_label.clone());
        let proj = build_okproj_from_gui(
            self.case_choice,
            self.transient_selected,
            self.coord_system,
            case_name,
            self.grid_n,
            self.param_val,
            self.mesh_stretch_beta,
            self.use_wall_stretch,
            &self.custom_path,
            &self.geo_state,
            self.parametric_mesh.is_some(),
            &self.custom_fluid,
            &self.custom_patch_bcs,
            self.backend_choice,
            self.precond_choice,
            self.max_iterations,
            tol,
            self.max_threads,
            self.vortex_re,
            self.vortex_dt,
            self.vortex_steps,
            self.outcome.as_ref(),
            &self.history,
            &self.vortex_samples,
            &self.cached_xy_curves,
            self.last_gci_summary.as_ref(),
        );
        match save_okproj(&proj, path) {
            Ok(()) => {
                self.workbench_error = None;
                self.project_path = Some(path.to_path_buf());
                self.project_dirty = false;
                self.status_state = StatusState::Bilingual {
                    en: format!("Project saved: {}", path.display()),
                    fa: format!("پروژه ذخیره شد: {}", path.display()),
                };
            }
            Err(e) => {
                self.workbench_error = Some(e.to_string());
                self.status_state = StatusState::Message(e.to_string());
            }
        }
    }

    pub(super) fn trigger_save_case(&mut self, quick_if_known: bool) {
        if quick_if_known {
            if let Some(existing) = self.project_path.clone() {
                self.save_project_to_path(&existing);
                return;
            }
        }
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("ok_cfd_project.okproj")
            .add_filter("OK-CFD Project (.okproj)", &["okproj"])
            .add_filter("OK-CFD Case JSON (.json)", &["json"])
            .save_file()
        {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "json" {
                let tol = 10.0_f64.powf(self.residual_tol_exp);
                let params = self.current_run_params(None, tol);
                let spec_res = if let Some(info) = &self.loaded_mesh_info {
                    ok_mesh::gmsh::parse_gmsh_v41_file(&info.path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            let cname = info
                                .path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("custom_msh");
                            build_simple_from_custom_msh(
                                &m,
                                &info.path,
                                &self.custom_fluid,
                                &self.custom_patch_bcs,
                                self.max_iterations,
                                tol,
                                cname,
                            )
                            .map(|(_, _, s, _)| s)
                        })
                } else {
                    let mesh_ref = if self.custom_path.to_ascii_lowercase().ends_with(".msh") {
                        self.custom_path.clone()
                    } else {
                        "meshes/poiseuille_2d_medium.msh".to_owned()
                    };
                    Ok(build_case_spec_from_params(&params, &mesh_ref))
                };
                match spec_res.and_then(|spec| save_case_spec_json(&spec, &path)) {
                    Ok(()) => {
                        self.workbench_error = None;
                        self.loaded_case_summary = Some(format!("Saved: {}", path.display()));
                        self.status_state =
                            StatusState::Message(format!("Case saved: {}", path.display()));
                    }
                    Err(e) => {
                        self.workbench_error = Some(e);
                    }
                }
            } else {
                let target = if ext == "okproj" {
                    path
                } else {
                    path.with_extension("okproj")
                };
                self.save_project_to_path(&target);
            }
        }
    }

    pub(super) fn load_lab_by_index(&mut self, idx: usize) {
        let Some(lab) = BUILTIN_LABS.get(idx).copied() else {
            return;
        };
        self.show_welcome = false;
        self.console
            .push(ConsoleLevel::Info, format!("Loaded {}", lab.title_en));
        if let Some(p) = lab_okproj_path(&lab) {
            self.load_project_from_path(&p);
            self.labs_drawer_open = false;
            return;
        }
        self.transient_selected = lab.transient_vortex;
        self.coord_system = lab.coord_system;
        self.grid_n = lab.grid_n;
        self.param_val = lab.param;
        if let Some(dt) = lab.dt {
            self.vortex_dt = dt;
        }
        if let Some(st) = lab.steps {
            self.vortex_steps = st;
        }
        if let Some(shape) = lab.parametric_shape {
            self.geo_state.shape = shape;
            if shape == crate::worker::ParametricShape::Bfs {
                self.geo_state.bfs = ok_mesh::ParametricBfsParams::compact_er1125(12);
            }
            self.build_and_load_parametric_mesh();
        } else {
            self.case_choice = lab.case_choice;
            self.loaded_mesh_info = None;
            self.parametric_mesh = None;
            self.parametric_label = None;
            self.refresh_preset_preview();
        }
        self.project_path = None;
        self.project_dirty = false;
        self.labs_drawer_open = false;
        self.status_state = StatusState::Bilingual {
            en: format!("Loaded {}", lab.title_en),
            fa: format!("بارگذاری شد: {}", lab.title_fa),
        };
    }

    pub(super) fn load_msh_from_path(&mut self, path: &std::path::Path) {
        match inspect_gmsh_for_gui(path) {
            Ok((snap, info)) => {
                self.case_choice = CaseChoice::CustomFile;
                self.transient_selected = false;
                self.custom_path = path.display().to_string();
                self.status_state = StatusState::Message(format!(
                    "MeshLoaded | {} cells | quality={}",
                    info.n_cells, info.quality_status
                ));
                self.snapshot = Some(snap);
                self.viewport.is_preview_only = true;
                self.viewport.show_wireframe = true;
                self.viewport.selected_patch = None;
                self.viewport.invalidate_texture();
                self.viewport.request_fit();
                self.workbench_error = None;
                self.loaded_case_summary = None;
                self.outcome = None;
                self.custom_patch_bcs = default_custom_bcs_for_patches(&info.patches);
                self.parametric_mesh = None;
                self.parametric_label = None;
                self.project_dirty = true;
                self.last_case_sha256 = sha256_file(path).ok();
                self.last_case_source = Some(path.display().to_string());
                self.loaded_mesh_info = Some(info);
                self.active_tab = RibbonTab::PhysicsBcs;
            }
            Err(e) => {
                self.workbench_error = Some(e);
            }
        }
    }

    pub(super) fn trigger_load_msh(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Gmsh v4.1 Mesh", &["msh"])
            .pick_file()
        {
            self.load_msh_from_path(&path);
        }
    }

    pub(super) fn send_byok_message(&mut self, user_text: String) {
        let trimmed = user_text.trim().to_owned();
        if trimmed.is_empty() || self.byok_busy {
            return;
        }
        if self.byok_provider.requires_key() && self.byok_key.is_empty() {
            self.byok_chat.push((
                "Error".to_owned(),
                self.lang.t(
                    "Enter an API key (RAM-only) or switch to Ollama (Local).",
                    "کلید API را وارد کنید (فقط در RAM) یا Ollama محلی را انتخاب کنید.",
                ),
            ));
            return;
        }
        self.byok_history
            .push(json!({ "role": "user", "content": trimmed }));
        self.byok_chat.push(("You".to_owned(), trimmed));
        self.byok_prompt.clear();
        self.pending_tool = None;
        self.byok_busy = true;
        let (tx, rx) = mpsc::channel();
        self.byok_rx = Some(rx);
        spawn_byok_turn(
            ByokRequest {
                base_url: self.byok_base_url.clone(),
                model: self.byok_model.clone(),
                api_key: self.byok_key.clone(),
                requires_key: self.byok_provider.requires_key(),
                workspace_root: self.mcp_workspace_root.clone(),
                snapshot_json: self.live_snapshot_json(),
                messages: self.byok_history.clone(),
            },
            tx,
        );
    }

    pub(super) fn approve_pending_tool(&mut self) {
        let Some(pending) = self.pending_tool.take() else {
            return;
        };
        self.byok_busy = true;
        let (tx, rx) = mpsc::channel();
        self.byok_rx = Some(rx);
        spawn_approved_tool(
            ByokRequest {
                base_url: self.byok_base_url.clone(),
                model: self.byok_model.clone(),
                api_key: self.byok_key.clone(),
                requires_key: self.byok_provider.requires_key(),
                workspace_root: self.mcp_workspace_root.clone(),
                snapshot_json: self.live_snapshot_json(),
                messages: self.byok_history.clone(),
            },
            pending,
            tx,
        );
    }

    pub(super) fn handle_task_action(&mut self, ctx: &egui::Context, act: TaskPageAction) {
        if let Some(r) = act.to_ribbon_action() {
            self.handle_ribbon_action(ctx, r);
            return;
        }
        match act {
            TaskPageAction::CoordChanged => {
                self.project_dirty = true;
                self.console.push(
                    ConsoleLevel::Param,
                    format!("Coord: {:?}", self.coord_system),
                );
            }
            TaskPageAction::OpenWelcome => self.show_welcome = true,
            TaskPageAction::ToggleCutLine => {
                self.viewport.cut_line_open = !self.viewport.cut_line_open
            }
            TaskPageAction::ToggleHeatSinkDrawer => {
                self.tools.heatsink.open = !self.tools.heatsink.open;
            }
            TaskPageAction::ToggleEuler2dDrawer => {
                self.tools.euler2d.open = !self.tools.euler2d.open;
            }
            TaskPageAction::RunGciAuto => self.trigger_one_click_gci_auto(),
            TaskPageAction::PowerProfileChanged => {
                let p = self.tools.governor.cal.profile;
                self.max_threads = p.recommended_threads(self.logical_cpus);
                let _ = ok_linalg::configure_max_threads(Some(self.max_threads));
                self.console.push(
                    ConsoleLevel::Param,
                    format!(
                        "ComputeGovernor profile={} (threads={}, crossover={})",
                        p.as_str(),
                        self.max_threads,
                        self.tools.governor.cal.crossover_cells
                    ),
                );
            }
            TaskPageAction::RecalibrateGovernor => {
                let cache =
                    std::path::PathBuf::from(&self.mcp_workspace_root).join("hw_profile.json");
                let p = self.tools.governor.cal.profile;
                self.tools.governor = ok_linalg::ComputeGovernor::init(Some(&cache), p, true);
                let cal = &self.tools.governor.cal;
                self.console.push(
                    ConsoleLevel::Info,
                    format!(
                        "Governor recalibrated in {:.1} ms: crossover={} cells (CPU {:.1} / GPU {:.1} Mcell/s)",
                        cal.calibration_ms,
                        cal.crossover_cells,
                        cal.cpu_mcells_per_s,
                        cal.gpu_mcells_per_s
                    ),
                );
            }
            TaskPageAction::SelectDockTab(t) => self.dock_tab = t,
            _ => {}
        }
    }

    pub(super) fn sync_window_title(&mut self, ctx: &egui::Context) {
        let name = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .or_else(|| self.snapshot.as_ref().map(|s| s.case_label.clone()))
            .unwrap_or_else(|| "Untitled".to_owned());
        let star = if self.project_dirty { " *" } else { "" };
        let title = format!("OK (ok-cfd {RELEASE_LABEL}) — {name}{star}");
        if title != self.last_window_title {
            self.last_window_title = title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }

    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let (cs, co, cr, cz, cy) = ctx.input(|i| {
            let c = i.modifiers.ctrl || i.modifiers.command;
            let sh = i.modifiers.shift;
            (
                c && i.key_pressed(egui::Key::S),
                c && i.key_pressed(egui::Key::O),
                c && i.key_pressed(egui::Key::R),
                c && !sh && i.key_pressed(egui::Key::Z),
                (c && i.key_pressed(egui::Key::Y)) || (c && sh && i.key_pressed(egui::Key::Z)),
            )
        });
        if cs {
            self.trigger_save_case(true);
        } else if co {
            self.trigger_open_case();
        } else if cr && !self.running {
            if self.transient_selected {
                self.start_vortex_run();
            } else {
                self.start_run();
            }
        } else if cz {
            let cur = self.snap_case("edit");
            if let Some(p) = self.tools.undo.undo(cur) {
                self.restore_case(p, "Undo");
            }
        } else if cy {
            let cur = self.snap_case("edit");
            if let Some(n) = self.tools.undo.redo(cur) {
                self.restore_case(n, "Redo");
            }
        }
    }

    pub(super) fn live_telemetry(&self) -> Option<ok_linalg::RuntimeTelemetry> {
        let cells = self.snapshot.as_ref().map_or(0, |s| s.mesh.n_cells);
        let elapsed_s = self
            .tools
            .solve_start
            .map_or(0.0, |t0| t0.elapsed().as_secs_f64());
        if self.running && elapsed_s > 0.01 {
            let dec = self.tools.governor.decide(
                ok_linalg::ComputeBackend::Auto,
                ok_linalg::SolverWorkloadKind::LaminarSimple,
                cells.max(64),
                cells.max(64).saturating_mul(2),
            );
            Some(ok_linalg::RuntimeTelemetry::compute(
                self.latest_iter.unwrap_or(0),
                self.max_iterations,
                cells,
                elapsed_s,
                &dec,
                &self.tools.governor.cal.hw.gpu_name,
            ))
        } else {
            None
        }
    }

    fn trigger_one_click_gci_auto(&mut self) {
        if self.gci_running {
            return;
        }
        let slug = match self.case_choice {
            CaseChoice::Cavity => "cavity",
            CaseChoice::DeVahlDavis => "de_vahl_davis",
            CaseChoice::Bfs => "bfs",
            CaseChoice::PipeAxisym => "pipe_axisym",
            _ => "poiseuille",
        };
        let out_dir = std::path::PathBuf::from(&self.mcp_workspace_root)
            .join("gci_auto")
            .join(slug);
        let _ = std::fs::create_dir_all(&out_dir);
        let json_path = out_dir.join("gci_auto.json");
        let case = self.case_choice;
        let param = self.param_val;
        let base_n = self.grid_n.max(16);
        let (tx, rx) = mpsc::channel();
        self.gci_running = true;
        self.gci_rx = Some(rx);
        self.console.push(
            ConsoleLevel::Solver,
            format!(
                "One-Click GCI ({RELEASE_LABEL}): {slug} -> {}",
                out_dir.display()
            ),
        );
        self.status_state = StatusState::Bilingual {
            en: format!("Running one-click 3-grid GCI ({slug})..."),
            fa: format!("در حال اجرای مطالعهٔ GCI خودکار (۳ مش: {slug})..."),
        };
        std::thread::spawn(move || {
            let _ = tx.send(run_gui_gci_study(case, param, base_n, &json_path));
        });
    }
}
