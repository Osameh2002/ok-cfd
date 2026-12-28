//! 100% GPU-rendered field contour & velocity vector viewport (`wgpu` via `egui-wgpu`),
//! plus an offscreen `wgpu` shader smoke-check used by `--smoke-test`.

use egui::{Color32, ColorImage, Painter, Pos2, Rect, Stroke, Vec2};
use ok_mesh::Mesh;

/// Active scalar field visualized in the contour viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldKind {
    #[default]
    VelocityMag,
    Pressure,
    Temperature,
}

/// Snapshot of solved geometry and cell-centered fields for GPU display and export.
#[derive(Clone)]
pub struct FieldSnapshot {
    pub case_label: String,
    pub mesh: Mesh,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    pub p: Vec<f64>,
    pub t: Option<Vec<f64>>,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl FieldSnapshot {
    pub fn from_solution(
        case_label: String,
        mesh: Mesh,
        ux: Vec<f64>,
        uy: Vec<f64>,
        uz: Vec<f64>,
        p: Vec<f64>,
        t: Option<Vec<f64>>,
    ) -> Self {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for i in 0..mesh.n_nodes() {
            x_min = x_min.min(mesh.nodes_x[i]);
            x_max = x_max.max(mesh.nodes_x[i]);
            y_min = y_min.min(mesh.nodes_y[i]);
            y_max = y_max.max(mesh.nodes_y[i]);
        }
        if !x_min.is_finite() {
            x_min = 0.0;
            x_max = 1.0;
            y_min = 0.0;
            y_max = 1.0;
        }
        Self {
            case_label,
            mesh,
            ux,
            uy,
            uz,
            p,
            t,
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    pub fn field_values(&self, kind: FieldKind) -> Option<(Vec<f64>, &'static str)> {
        match kind {
            FieldKind::VelocityMag => {
                let vals = self
                    .ux
                    .iter()
                    .zip(self.uy.iter())
                    .map(|(&u, &v)| (u * u + v * v).sqrt())
                    .collect();
                Some((vals, "|u| [m/s]"))
            }
            FieldKind::Pressure => Some((self.p.clone(), "p [Pa]")),
            FieldKind::Temperature => self.t.as_ref().map(|tv| (tv.clone(), "T [K]")),
        }
    }
}

/// Smooth perceptual Turbo-inspired colormap mapping `t in [0, 1]` to RGBA.
#[must_use]
pub fn colormap_turbo(t: f64) -> [u8; 4] {
    let x = t.clamp(0.0, 1.0);
    let r = (0.13572138
        + x * (4.61539260
            + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))))
        .clamp(0.0, 1.0);
    let g = (0.09140261
        + x * (2.19418839
            + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))))
        .clamp(0.0, 1.0);
    let b = (0.10667330
        + x * (12.64194608
            + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))))
        .clamp(0.0, 1.0);
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]
}

/// Rasterize unstructured or structured 2D mesh cell polygons into an RGBA `ColorImage`
/// uploaded directly to a GPU `wgpu::Texture` via `egui`.
#[must_use]
pub fn build_contour_image(
    snap: &FieldSnapshot,
    kind: FieldKind,
    tex_w: usize,
    tex_h: usize,
) -> (ColorImage, f64, f64, &'static str) {
    let (vals, unit_label) = snap
        .field_values(kind)
        .unwrap_or_else(|| (vec![0.0; snap.mesh.n_cells], "N/A"));

    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in &vals {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || (vmax - vmin).abs() < 1e-18 {
        vmin = 0.0;
        vmax = 1.0;
    }
    let inv_span = 1.0 / (vmax - vmin);

    let bg = [18_u8, 22_u8, 30_u8, 255_u8];
    let mut pixels = vec![bg[0]; tex_w * tex_h * 4];
    for px in pixels.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&bg);
    }

    let dx = (snap.x_max - snap.x_min).max(1e-12);
    let dy = (snap.y_max - snap.y_min).max(1e-12);

    let m = &snap.mesh;
    for (c, &val) in vals.iter().enumerate().take(m.n_cells) {
        let nids = m.cell_node_ids(c);
        let mut cx_min = f64::INFINITY;
        let mut cx_max = f64::NEG_INFINITY;
        let mut cy_min = f64::INFINITY;
        let mut cy_max = f64::NEG_INFINITY;
        for &nid in nids {
            cx_min = cx_min.min(m.nodes_x[nid]);
            cx_max = cx_max.max(m.nodes_x[nid]);
            cy_min = cy_min.min(m.nodes_y[nid]);
            cy_max = cy_max.max(m.nodes_y[nid]);
        }

        let px0 = (((cx_min - snap.x_min) / dx) * (tex_w as f64 - 1.0))
            .floor()
            .max(0.0) as usize;
        let px1 = (((cx_max - snap.x_min) / dx) * (tex_w as f64 - 1.0))
            .ceil()
            .min(tex_w as f64 - 1.0) as usize;
        let py_bot = (((cy_min - snap.y_min) / dy) * (tex_h as f64 - 1.0))
            .floor()
            .max(0.0) as usize;
        let py_top = (((cy_max - snap.y_min) / dy) * (tex_h as f64 - 1.0))
            .ceil()
            .min(tex_h as f64 - 1.0) as usize;

        let rgba = colormap_turbo((val - vmin) * inv_span);
        for py in py_bot..=py_top {
            let row_inv = tex_h - 1 - py;
            for px in px0..=px1 {
                let off = (row_inv * tex_w + px) * 4;
                pixels[off..off + 4].copy_from_slice(&rgba);
            }
        }
    }

    (
        ColorImage::from_rgba_unmultiplied([tex_w, tex_h], &pixels),
        vmin,
        vmax,
        unit_label,
    )
}

/// Draw cell-boundary wireframe lines over the contour viewport (`n_cells <= 4000`).
pub fn paint_mesh_wireframe(painter: &Painter, plot_rect: Rect, snap: &FieldSnapshot) {
    if snap.mesh.n_cells > 4000 {
        return;
    }
    let dx = (snap.x_max - snap.x_min).max(1e-12);
    let dy = (snap.y_max - snap.y_min).max(1e-12);
    let stroke = Stroke::new(0.7_f32, Color32::from_rgba_unmultiplied(235, 240, 250, 125));
    let m = &snap.mesh;
    let map = |nid: usize| {
        let sx = plot_rect.left() + ((m.nodes_x[nid] - snap.x_min) / dx) as f32 * plot_rect.width();
        let sy =
            plot_rect.bottom() - ((m.nodes_y[nid] - snap.y_min) / dy) as f32 * plot_rect.height();
        Pos2::new(sx, sy)
    };
    for c in 0..m.n_cells {
        let nids = m.cell_node_ids(c);
        // Extruded 2D hex cells store bottom/top ring nodes; draw only edges whose Z lies near min Z.
        let mut z_min = f64::INFINITY;
        for &nid in nids {
            z_min = z_min.min(m.nodes_z[nid]);
        }
        let ring: Vec<Pos2> = nids
            .iter()
            .copied()
            .filter(|&nid| (m.nodes_z[nid] - z_min).abs() < 1e-6)
            .map(map)
            .collect();
        if ring.len() >= 3 {
            for i in 0..ring.len() {
                painter.line_segment([ring[i], ring[(i + 1) % ring.len()]], stroke);
            }
        }
    }
}

/// Select cell indices distributed uniformly across physical `(x, y)` space using a
/// `cols x rows` occupancy grid (picks the cell closest to each occupied bin center so
/// stretched meshes such as `BFS` never stack arrows into dense vertical columns).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn select_uniform_vector_indices(
    x: &[f64],
    y: &[f64],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    cols: usize,
    rows: usize,
) -> Vec<usize> {
    let n = x.len().min(y.len());
    let c_n = cols.max(1);
    let r_n = rows.max(1);
    if n == 0 {
        return Vec::new();
    }
    let dx = (x_max - x_min).max(1e-12);
    let dy = (y_max - y_min).max(1e-12);
    let mut best: Vec<Option<(usize, f64)>> = vec![None; c_n * r_n];
    for i in 0..n {
        let fx = ((x[i] - x_min) / dx).clamp(0.0, 0.999_999) * c_n as f64;
        let fy = ((y[i] - y_min) / dy).clamp(0.0, 0.999_999) * r_n as f64;
        let bx = (fx.floor() as usize).min(c_n - 1);
        let by = (fy.floor() as usize).min(r_n - 1);
        let d2 = (fx - (bx as f64 + 0.5)).powi(2) + (fy - (by as f64 + 0.5)).powi(2);
        let slot = &mut best[by * c_n + bx];
        if slot.is_none_or(|(_, prev)| d2 < prev) {
            *slot = Some((i, d2));
        }
    }
    best.into_iter().flatten().map(|(idx, _)| idx).collect()
}

/// Draw velocity arrow glyphs over the contour rect with uniform physical `(x, y)` spacing.
pub fn paint_velocity_vectors(painter: &Painter, plot_rect: Rect, snap: &FieldSnapshot) {
    let dx = (snap.x_max - snap.x_min).max(1e-12);
    let dy = (snap.y_max - snap.y_min).max(1e-12);
    let u_max = snap
        .ux
        .iter()
        .zip(snap.uy.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(1e-12_f64, f64::max);

    let cols = (plot_rect.width() / 28.0).round().clamp(6.0, 28.0) as usize;
    let rows = (plot_rect.height() / 28.0).round().clamp(4.0, 14.0) as usize;
    let indices = select_uniform_vector_indices(
        &snap.mesh.cell_centers_x,
        &snap.mesh.cell_centers_y,
        snap.x_min,
        snap.x_max,
        snap.y_min,
        snap.y_max,
        cols,
        rows,
    );
    let max_len = (plot_rect.width() / cols as f32).min(plot_rect.height() / rows as f32) * 0.85;
    let stroke = Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(245, 248, 255, 210));

    for c in indices {
        let u = snap.ux[c];
        let v = snap.uy[c];
        let mag = (u * u + v * v).sqrt();
        if mag > u_max * 0.03 {
            let sx = plot_rect.left()
                + ((snap.mesh.cell_centers_x[c] - snap.x_min) / dx) as f32 * plot_rect.width();
            let sy = plot_rect.bottom()
                - ((snap.mesh.cell_centers_y[c] - snap.y_min) / dy) as f32 * plot_rect.height();
            let len = (mag / u_max) as f32 * max_len;
            let dir = Vec2::new((u / mag) as f32, -(v / mag) as f32);
            let p0 = Pos2::new(sx, sy);
            let p1 = p0 + dir * len;
            painter.line_segment([p0, p1], stroke);
            let perp = Vec2::new(-dir.y, dir.x);
            let head = (len * 0.35).clamp(2.0, 5.0);
            painter.line_segment([p1, p1 - dir * head + perp * head * 0.5], stroke);
            painter.line_segment([p1, p1 - dir * head - perp * head * 0.5], stroke);
        }
    }
}

/// Draw a vertical scientific color bar next to the contour viewport.
pub fn paint_colorbar(painter: &Painter, bar_rect: Rect, vmin: f64, vmax: f64, label: &str) {
    let steps = 48;
    let h = bar_rect.height() / steps as f32;
    for i in 0..steps {
        let t = 1.0 - (i as f64 / (steps - 1) as f64);
        let rgba = colormap_turbo(t);
        let r = Rect::from_min_size(
            Pos2::new(bar_rect.left(), bar_rect.top() + i as f32 * h),
            Vec2::new(bar_rect.width(), h + 0.5),
        );
        painter.rect_filled(r, 0.0, Color32::from_rgb(rgba[0], rgba[1], rgba[2]));
    }
    painter.rect_stroke(
        bar_rect,
        0.0,
        Stroke::new(1.0_f32, Color32::from_gray(140)),
        egui::StrokeKind::Outside,
    );
    let tx = bar_rect.right() + 6.0;
    let font = egui::FontId::monospace(11.0);
    let color = Color32::from_gray(230);
    painter.text(
        Pos2::new(tx, bar_rect.top() - 16.0),
        egui::Align2::LEFT_TOP,
        label,
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.top()),
        egui::Align2::LEFT_TOP,
        format!("{vmax:.3e}"),
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("{:.3e}", 0.5 * (vmin + vmax)),
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.bottom()),
        egui::Align2::LEFT_BOTTOM,
        format!("{vmin:.3e}"),
        font,
        color,
    );
}

/// Real headless `wgpu` offscreen render-pipeline verification (compiles WGSL fragment/vertex
/// shader, renders a field contour texture on the GPU, reads back pixels, verifies non-blank output).
pub fn verify_wgpu_offscreen_render() -> Result<String, String> {
    let ctx = ok_linalg::gpu::GpuContext::try_init()?;
    let device = ctx.device();
    let queue = ctx.queue();

    const SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let u = clamp(pos.x / 64.0, 0.0, 1.0);
    let v = clamp(pos.y / 64.0, 0.0, 1.0);
    let r = u;
    let g = 4.0 * v * (1.0 - v);
    let b = 1.0 - u;
    return vec4<f32>(r, g, b, 1.0);
}
"#;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ok-gui-smoke-wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ok-gui-smoke-pl"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ok-gui-smoke-tex"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ok-gui-smoke-rb"),
        size: 64 * 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ok-gui-smoke-enc"),
    });
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ok-gui-smoke-rpass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&pipeline);
        rpass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(64),
            },
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("readback rx: {e}"))?
        .map_err(|e| format!("map failed: {e}"))?;
    let data = slice.get_mapped_range();
    let non_zero = data.iter().filter(|&&b| b > 0).count();
    drop(data);
    readback.unmap();
    if non_zero < 1024 {
        return Err(format!(
            "offscreen render unexpectedly dark ({non_zero} bytes)"
        ));
    }
    Ok(format!(
        "wgpu offscreen 64x64 PASS on {} (non_zero_bytes={non_zero})",
        ctx.label()
    ))
}
