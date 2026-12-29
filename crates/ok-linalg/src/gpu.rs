//! Optional Clean-Room `wgpu` WGSL mixed-precision compute backend (`--features gpu`).
//!
//! Phase 6B (`V1.0`) Architecture:
//! - Safe VRAM budget (`SAFE_VRAM_BUDGET_BYTES = 1 GiB`) guards against drivers such as
//!   `Quadro P600` (4096 MiB VRAM) that report `max_buffer_size = u64::MAX`.
//! - **`GpuResidentContext`** uploads the CSR matrix, Jacobi diagonal preconditioner, and working
//!   vectors **once** into VRAM. Inner **`Jacobi-PCG`** and **`BiCGSTAB`** iterations execute
//!   completely resident in `f32` VRAM (using `workgroup`-memory parallel reductions and
//!   device-side scalars) with **zero per-iteration PCIe vector readbacks**.
//! - Dispatches are chunked (`16–32` iterations per `queue.submit`) to prevent Windows TDR resets.
//! - Outer defect-correction residual evaluation (`r = b - A x`) and accumulation (`x += s * d`)
//!   remain strictly in **`f64` on CPU**, converging down to `rel_res_f64 <= 1e-9` with automatic
//!   safe fallback to CPU `f64` if no adapter is present or VRAM is insufficient.
//! - All Phase 6A APIs (`GpuContext`, `GpuCsrMatrix`, `solve_mixed_precision_ir`,
//!   `solve_mixed_or_cpu_fallback`) remain preserved unchanged in behavior.

use std::sync::{mpsc, Arc};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::CsrMatrix;

const WORKGROUP_SIZE: u32 = 256;

/// Safe per-solve VRAM ceiling (`3 GiB`, leaving `>= 1 GiB` OS margin on 4 GB GPUs such as
/// `Quadro P600`) to avoid trusting unbounded driver reports (`u64::MAX`).
pub const SAFE_VRAM_BUDGET_BYTES: u64 = 3 * 1024 * 1024 * 1024;

/// Default chunk size (iterations per `queue.submit`) keeping submits short under Windows TDR.
pub const DEFAULT_CHUNK_SIZE: usize = 24;

/// Scalar buffer length in `f32` elements (48 bytes, 16-byte aligned).
/// Layout:
/// - `[0]`: `rz` (`r·z` for PCG, `rho` for BiCGSTAB)
/// - `[1]`: `rz_new` (`r·z` new for PCG, `rho_prev` for BiCGSTAB)
/// - `[2]`: `pAp` (`p·Ap` for PCG, `rhat·v` for BiCGSTAB)
/// - `[3]`: `alpha`
/// - `[4]`: `beta`
/// - `[5]`: `rr` (`r·r`)
/// - `[6]`: `converged` (`0.0` active, `1.0` converged/stopped)
/// - `[7]`: `target_sq`
/// - `[8]`: `iters_done` (exact inner iterations executed)
/// - `[9]`: `omega` (BiCGSTAB)
/// - `[10]`: `s_norm_sq` (BiCGSTAB)
/// - `[11]`: `hit_s_stop` (BiCGSTAB early stop on `s`)
const SCALAR_SLOTS: usize = 12;

const CSR_SPMV_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    omega_bits: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> x_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var sum: f32 = 0.0;
    for (var k = start; k < end; k = k + 1u) {
        sum = sum + vals[k] * x_in[col_idx[k]];
    }
    y_out[row] = sum;
}
"#;

const JACOBI_STEP_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    omega: f32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(5) var<storage, read> rhs: array<f32>;
@group(0) @binding(6) var<storage, read> x_in: array<f32>;
@group(0) @binding(7) var<storage, read_write> x_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var ax: f32 = 0.0;
    for (var k = start; k < end; k = k + 1u) {
        ax = ax + vals[k] * x_in[col_idx[k]];
    }
    let res = rhs[row] - ax;
    x_out[row] = x_in[row] + params.omega * inv_diag[row] * res;
}
"#;

// --- Resident GPU Compute WGSL Kernels ---

const RES_PCG_INIT_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(2) var<storage, read> r_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> z_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> p_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    x_buf[i] = 0.0;
    let zi = inv_diag[i] * r_buf[i];
    z_buf[i] = zi;
    p_buf[i] = zi;
}
"#;

const RES_SPMV_GUARDED_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> x_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(6) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var sum: f32 = 0.0;
    for (var k = start; k < end; k = k + 1u) {
        sum = sum + vals[k] * x_in[col_idx[k]];
    }
    y_out[row] = sum;
}
"#;

const RES_DOT1_STAGE1_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> a_vec: array<f32>;
@group(0) @binding(2) var<storage, read> b_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> scalars: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let is_active = (scalars[6] == 0.0) && (gid.x < params.n_rows);
    var v: f32 = 0.0;
    if (is_active) {
        v = a_vec[gid.x] * b_vec[gid.x];
    }
    sdata[lid.x] = v;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            sdata[lid.x] = sdata[lid.x] + sdata[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        partials[wgid.x] = vec2<f32>(sdata[0], 0.0);
    }
}
"#;

const RES_DOT2_STAGE1_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> a_vec: array<f32>;
@group(0) @binding(2) var<storage, read> b_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> scalars: array<f32>;

var<workgroup> s1: array<f32, 256>;
var<workgroup> s2: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let is_active = (scalars[6] == 0.0) && (gid.x < params.n_rows);
    var v1: f32 = 0.0;
    var v2: f32 = 0.0;
    if (is_active) {
        let av = a_vec[gid.x];
        v1 = av * b_vec[gid.x];
        v2 = av * av;
    }
    s1[lid.x] = v1;
    s2[lid.x] = v2;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            s1[lid.x] = s1[lid.x] + s1[lid.x + stride];
            s2[lid.x] = s2[lid.x] + s2[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        partials[wgid.x] = vec2<f32>(s1[0], s2[0]);
    }
}
"#;

const RES_PCG_STAGE2_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    mode: u32, // 0 = init, 1 = alpha, 2 = beta
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> partials: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> scalars: array<f32>;

var<workgroup> s1: array<f32, 256>;
var<workgroup> s2: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sum1: f32 = 0.0;
    var sum2: f32 = 0.0;
    var i: u32 = lid.x;
    loop {
        if (i >= params.num_groups) {
            break;
        }
        let p = partials[i];
        sum1 = sum1 + p.x;
        sum2 = sum2 + p.y;
        i = i + 256u;
    }
    s1[lid.x] = sum1;
    s2[lid.x] = sum2;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            s1[lid.x] = s1[lid.x] + s1[lid.x + stride];
            s2[lid.x] = s2[lid.x] + s2[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x != 0u) {
        return;
    }

    if (params.mode == 0u) {
        // init: s1 = rz0, s2 = rr0
        let rz0 = s1[0];
        let rr0 = s2[0];
        scalars[0] = rz0;
        scalars[1] = rz0;
        scalars[2] = 0.0;
        scalars[3] = 0.0;
        scalars[4] = 0.0;
        scalars[5] = rr0;
        scalars[7] = params.target_sq;
        scalars[8] = 0.0;
        if (!(rr0 == rr0) || !(rz0 > 0.0) || rr0 <= params.target_sq) {
            scalars[6] = 1.0;
        } else {
            scalars[6] = 0.0;
        }
    } else if (params.mode == 1u) {
        // alpha: s1 = pAp
        if (scalars[6] != 0.0) {
            return;
        }
        let rz = scalars[0];
        let pap = s1[0];
        scalars[2] = pap;
        if (!(pap > 1e-34) || !(pap == pap) || !(rz > 1e-34)) {
            scalars[3] = 0.0;
            scalars[6] = 1.0;
        } else {
            scalars[3] = rz / pap;
        }
    } else {
        // beta: s1 = rz_new, s2 = rr
        if (scalars[6] != 0.0) {
            return;
        }
        let rz_old = scalars[0];
        let rz_new = s1[0];
        let rr = s2[0];
        scalars[1] = rz_new;
        scalars[5] = rr;
        scalars[8] = scalars[8] + 1.0;
        if (!(rr == rr) || rr <= scalars[7] || !(rz_new > 1e-34) || !(rz_old > 1e-34)) {
            scalars[4] = 0.0;
            scalars[6] = 1.0;
        } else {
            scalars[4] = rz_new / rz_old;
            scalars[0] = rz_new;
        }
    }
}
"#;

const RES_PCG_AXPY_XRZ_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(2) var<storage, read> p_buf: array<f32>;
@group(0) @binding(3) var<storage, read> ap_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> r_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> z_buf: array<f32>;
@group(0) @binding(7) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    let alpha = scalars[3];
    x_buf[i] = x_buf[i] + alpha * p_buf[i];
    let rn = r_buf[i] - alpha * ap_buf[i];
    r_buf[i] = rn;
    z_buf[i] = inv_diag[i] * rn;
}
"#;

const RES_PCG_XPAY_P_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> z_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> p_buf: array<f32>;
@group(0) @binding(3) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    let beta = scalars[4];
    p_buf[i] = z_buf[i] + beta * p_buf[i];
}
"#;

// --- BiCGSTAB GPU-Resident WGSL kernels (for non-symmetric momentum equations) ---

const RES_BICG_INIT_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> r_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> rhat_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    rhat_buf[i] = r_buf[i];
    x_buf[i] = 0.0;
    p_buf[i] = 0.0;
    v_buf[i] = 0.0;
}
"#;

const RES_BICG_UPDATE_P_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> r_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> phat_buf: array<f32>;
@group(0) @binding(6) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    let beta = scalars[4];
    let omega = scalars[9];
    let pi = r_buf[i] + beta * (p_buf[i] - omega * v_buf[i]);
    p_buf[i] = pi;
    phat_buf[i] = inv_diag[i] * pi;
}
"#;

const RES_BICG_UPDATE_S_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> r_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(4) var<storage, read_write> s_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> shat_buf: array<f32>;
@group(0) @binding(6) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    let alpha = scalars[3];
    let si = r_buf[i] - alpha * v_buf[i];
    s_buf[i] = si;
    shat_buf[i] = inv_diag[i] * si;
}
"#;

const RES_BICG_UPDATE_XR_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    _pad: u32,
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> phat_buf: array<f32>;
@group(0) @binding(2) var<storage, read> shat_buf: array<f32>;
@group(0) @binding(3) var<storage, read> s_buf: array<f32>;
@group(0) @binding(4) var<storage, read> t_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> r_buf: array<f32>;
@group(0) @binding(7) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (scalars[6] != 0.0) {
        return;
    }
    let i = gid.x;
    if (i >= params.n_rows) {
        return;
    }
    let alpha = scalars[3];
    let omega = scalars[9];
    if (scalars[11] != 0.0) {
        x_buf[i] = x_buf[i] + alpha * phat_buf[i];
        r_buf[i] = s_buf[i];
    } else {
        x_buf[i] = x_buf[i] + alpha * phat_buf[i] + omega * shat_buf[i];
        r_buf[i] = s_buf[i] - omega * t_buf[i];
    }
}
"#;

const RES_BICG_STAGE2_WGSL: &str = r#"
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    mode: u32, // 0=init(rr0), 1=rho_beta, 2=alpha(rhat.v), 3=omega(t.s,t.t), 4=check_rr
}
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> partials: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> scalars: array<f32>;

var<workgroup> s1: array<f32, 256>;
var<workgroup> s2: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sum1: f32 = 0.0;
    var sum2: f32 = 0.0;
    var i: u32 = lid.x;
    loop {
        if (i >= params.num_groups) {
            break;
        }
        let p = partials[i];
        sum1 = sum1 + p.x;
        sum2 = sum2 + p.y;
        i = i + 256u;
    }
    s1[lid.x] = sum1;
    s2[lid.x] = sum2;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            s1[lid.x] = s1[lid.x] + s1[lid.x + stride];
            s2[lid.x] = s2[lid.x] + s2[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x != 0u) {
        return;
    }

    if (params.mode == 0u) {
        let rr0 = s1[0];
        scalars[0] = 1.0; // rho
        scalars[1] = 1.0; // rho_prev
        scalars[2] = 0.0;
        scalars[3] = 1.0; // alpha
        scalars[4] = 0.0; // beta
        scalars[5] = rr0;
        scalars[7] = params.target_sq;
        scalars[8] = 0.0;
        scalars[9] = 1.0; // omega
        scalars[10] = rr0;
        scalars[11] = 0.0;
        if (!(rr0 == rr0) || rr0 <= params.target_sq) {
            scalars[6] = 1.0;
        } else {
            scalars[6] = 0.0;
        }
    } else if (params.mode == 1u) {
        if (scalars[6] != 0.0) { return; }
        let rho = s1[0];
        let rho_prev = scalars[1];
        let alpha = scalars[3];
        let omega = scalars[9];
        scalars[0] = rho;
        if (!(rho == rho) || abs(rho) < 1e-34 || abs(rho_prev) < 1e-34 || abs(omega) < 1e-34) {
            scalars[4] = 0.0;
            scalars[6] = 1.0;
        } else {
            scalars[4] = (rho / rho_prev) * (alpha / omega);
            scalars[1] = rho;
        }
    } else if (params.mode == 2u) {
        if (scalars[6] != 0.0) { return; }
        let rhv = s1[0];
        let rho = scalars[0];
        scalars[2] = rhv;
        if (!(rhv == rhv) || abs(rhv) < 1e-34) {
            scalars[3] = 0.0;
            scalars[6] = 1.0;
        } else {
            scalars[3] = rho / rhv;
        }
    } else if (params.mode == 3u) {
        if (scalars[6] != 0.0) { return; }
        // partials = (t.s, t.t) from dot2(t, s)
        let ts = s1[0];
        let tt = s2[0];
        if (!(tt == tt) || !(tt > 1e-34)) {
            scalars[9] = 0.0;
            scalars[11] = 1.0;
        } else {
            let om = ts / tt;
            if (!(om == om) || abs(om) < 1e-34) {
                scalars[9] = 0.0;
                scalars[11] = 1.0;
            } else {
                scalars[9] = om;
                scalars[11] = 0.0;
            }
        }
    } else {
        if (scalars[6] != 0.0) { return; }
        let rr = s1[0];
        scalars[5] = rr;
        scalars[8] = scalars[8] + 1.0;
        if (!(rr == rr) || rr <= scalars[7] || scalars[11] != 0.0) {
            scalars[6] = 1.0;
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    n_rows: u32,
    omega: f32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResParams {
    n_rows: u32,
    num_groups: u32,
    target_sq: f32,
    mode: u32,
}

/// Metadata queried from the selected `wgpu` adapter.
#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    /// Hardware adapter name reported by Vulkan/DX12.
    pub name: String,
    /// PCI vendor ID.
    pub vendor: u32,
    /// Adapter classification (`DiscreteGpu`, `IntegratedGpu`, `Cpu`, ...).
    pub device_type: String,
    /// Active graphics/compute backend (`Vulkan`, `Dx12`, ...).
    pub backend: String,
    /// Whether native `SHADER_F64` feature is advertised by the adapter.
    pub supports_shader_f64: bool,
    /// Maximum buffer size reported by driver (may be `u64::MAX` on some GPUs).
    pub max_buffer_size: u64,
    /// Maximum single storage buffer binding size in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Detected physical dedicated GPU VRAM in bytes (`0` if unavailable on host OS).
    pub total_vram_bytes: u64,
    /// Safe usable VRAM cap enforced by `ok-cfd` (`<= SAFE_VRAM_BUDGET_BYTES`, preserving `~1 GiB` OS margin).
    pub safe_vram_budget_bytes: u64,
}

/// Separated wall-clock timings for a GPU SpMV operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSpMvTiming {
    /// Host-to-device upload time (`ms`).
    pub upload_ms: f64,
    /// GPU compute queue dispatch + synchronization time (`ms`).
    pub kernel_ms: f64,
    /// Device-to-host staging readback time (`ms`).
    pub readback_ms: f64,
    /// Number of kernel dispatches executed inside `kernel_ms`.
    pub dispatches: usize,
}

/// Median benchmark result after warm-up runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSpMvMedianReport {
    /// Median host-to-device upload time (`ms`).
    pub upload_ms: f64,
    /// Median total GPU kernel time across `reps` dispatches (`ms`).
    pub kernel_ms: f64,
    /// Median per-dispatch kernel time (`ms`).
    pub kernel_per_ms: f64,
    /// Median device-to-host readback time (`ms`).
    pub readback_ms: f64,
    /// Median one-shot total (`upload + kernel_per + readback`, `ms`).
    pub total_1shot_ms: f64,
    /// Warm-up runs discarded before timing.
    pub warmup_runs: usize,
    /// Timed runs aggregated via median.
    pub sample_runs: usize,
}

/// Summary returned by mixed-precision GPU iterative refinement (or CPU fallback).
#[derive(Debug, Clone)]
pub struct MixedPrecisionSolveReport {
    /// Active execution path (`"wgpu-f32/cpu-f64"` or `"cpu-f64-fallback"`).
    pub backend_used: String,
    /// Outer `f64` refinement iterations executed.
    pub outer_iters: usize,
    /// Total inner `f32` GPU Jacobi sweeps (or CPU sweeps on fallback).
    pub inner_sweeps_total: usize,
    /// Final exact `f64` relative residual `||b - A x||_2 / ||b||_2`.
    pub final_rel_res_f64: f64,
    /// `true` if `final_rel_res_f64 <= rel_tol`.
    pub converged: bool,
    /// Cumulative host-to-device upload time (`ms`).
    pub upload_ms: f64,
    /// Cumulative GPU compute kernel time (`ms`).
    pub kernel_ms: f64,
    /// Cumulative device-to-host readback time (`ms`).
    pub readback_ms: f64,
    /// Cumulative CPU `f64` residual + update time (`ms`).
    pub cpu_f64_ms: f64,
    /// Total elapsed wall time (`ms`).
    pub total_ms: f64,
}

/// Configuration for [`GpuResidentContext`] Krylov solves (`Jacobi-PCG` / `BiCGSTAB`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidentSolveConfig {
    /// Outer exact `f64` relative residual target `||b - A x||_2 / ||b||_2`.
    pub rel_tol: f64,
    /// Maximum outer `f64` defect-correction iterations.
    pub max_outer: usize,
    /// Inner `f32` relative residual tolerance per outer defect correction.
    pub inner_rel_tol: f32,
    /// Maximum inner Krylov iterations per outer refinement step.
    pub max_inner_iters: usize,
    /// Kernel iterations batched per `queue.submit` (`16–32` recommended for Windows TDR).
    pub chunk_size: usize,
    /// Safe VRAM ceiling in bytes (capped to [`SAFE_VRAM_BUDGET_BYTES`]).
    pub vram_budget_bytes: u64,
}

impl Default for ResidentSolveConfig {
    fn default() -> Self {
        Self {
            rel_tol: 1e-9,
            max_outer: 12,
            inner_rel_tol: 1e-4,
            max_inner_iters: 2048,
            chunk_size: DEFAULT_CHUNK_SIZE,
            vram_budget_bytes: SAFE_VRAM_BUDGET_BYTES,
        }
    }
}

/// Detailed timing and convergence report for a `GPU-Resident` Krylov solve.
#[derive(Debug, Clone)]
pub struct ResidentSolveReport {
    /// Exact honest execution path description.
    pub backend_used: String,
    /// `true` if GPU kernels actually solved the system.
    pub used_gpu: bool,
    /// Outer `f64` defect-correction steps executed.
    pub outer_iters: usize,
    /// Total inner `f32` Krylov iterations executed across all outer steps.
    pub inner_iters_total: usize,
    /// Final exact `f64` relative residual `||b - A x||_2 / ||b||_2`.
    pub final_rel_res_f64: f64,
    /// `true` if `final_rel_res_f64 <= cfg.rel_tol`.
    pub converged: bool,
    /// One-time matrix CSR upload time (`ms`, measured when uploading/updating CSR).
    pub matrix_upload_ms: f64,
    /// Cumulative RHS upload time (`ms`).
    pub rhs_upload_ms: f64,
    /// Cumulative GPU compute queue execution time (`ms`, excludes matrix upload & vector readback).
    pub kernel_ms: f64,
    /// Cumulative 48-byte device-to-host scalar status sync time (`ms`, once per chunk).
    pub scalar_sync_ms: f64,
    /// Cumulative `4*N`-byte solution vector readback time (`ms`, once per outer step).
    pub readback_ms: f64,
    /// Cumulative CPU `f64` residual evaluation and update time (`ms`).
    pub cpu_f64_ms: f64,
    /// Total wall-clock time of the solve call (excludes one-time matrix upload) (`ms`).
    pub total_ms: f64,
    /// Estimated total VRAM allocated for this resident context (`bytes`).
    pub estimated_vram_bytes: u64,
}

struct GpuCore {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuAdapterInfo,

    // Phase 6A legacy pipelines
    spmv_pipeline: wgpu::ComputePipeline,
    spmv_bgl: wgpu::BindGroupLayout,
    jacobi_pipeline: wgpu::ComputePipeline,
    jacobi_bgl: wgpu::BindGroupLayout,

    // Phase 6B resident PCG pipelines
    pcg_init_pl: wgpu::ComputePipeline,
    pcg_init_bgl: wgpu::BindGroupLayout,
    res_spmv_pl: wgpu::ComputePipeline,
    res_spmv_bgl: wgpu::BindGroupLayout,
    dot1_s1_pl: wgpu::ComputePipeline,
    dot2_s1_pl: wgpu::ComputePipeline,
    dot_s1_bgl: wgpu::BindGroupLayout,
    pcg_s2_pl: wgpu::ComputePipeline,
    stage2_bgl: wgpu::BindGroupLayout,
    pcg_axpy_pl: wgpu::ComputePipeline,
    pcg_axpy_bgl: wgpu::BindGroupLayout,
    pcg_xpay_pl: wgpu::ComputePipeline,
    pcg_xpay_bgl: wgpu::BindGroupLayout,

    // Phase 6B resident BiCGSTAB pipelines
    bicg_init_pl: wgpu::ComputePipeline,
    bicg_init_bgl: wgpu::BindGroupLayout,
    bicg_up_p_pl: wgpu::ComputePipeline,
    bicg_up_p_bgl: wgpu::BindGroupLayout,
    bicg_up_s_pl: wgpu::ComputePipeline,
    bicg_up_s_bgl: wgpu::BindGroupLayout,
    bicg_up_xr_pl: wgpu::ComputePipeline,
    bicg_up_xr_bgl: wgpu::BindGroupLayout,
    bicg_s2_pl: wgpu::ComputePipeline,
}

/// Active `wgpu` device, queue, and compiled compute pipelines.
#[derive(Clone)]
pub struct GpuContext {
    core: Arc<GpuCore>,
    /// Inspected hardware metadata.
    pub info: GpuAdapterInfo,
}

impl GpuContext {
    /// Probe Vulkan/DX12 adapters preferring a discrete high-performance GPU.
    pub fn try_init() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no compatible Vulkan/DX12 GPU adapter found".to_owned())?;

        let raw_info = adapter.get_info();
        let limits = adapter.limits();
        let supports_shader_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
        let total_vram_bytes =
            crate::reorder::detect_host_dedicated_vram_bytes(raw_info.vendor, raw_info.device)
                .unwrap_or(0);
        let os_reserve_bytes: u64 = 1024 * 1024 * 1024; // Reserve ~1 GiB for OS / compositor
        let host_usable = if total_vram_bytes > os_reserve_bytes {
            total_vram_bytes
                .saturating_sub(os_reserve_bytes)
                .clamp(512 * 1024 * 1024, SAFE_VRAM_BUDGET_BYTES)
        } else {
            1024 * 1024 * 1024
        };
        let safe_vram_budget_bytes = limits
            .max_buffer_size
            .min(host_usable)
            .min(SAFE_VRAM_BUDGET_BYTES);
        let info = GpuAdapterInfo {
            name: raw_info.name,
            vendor: raw_info.vendor,
            device_type: format!("{:?}", raw_info.device_type),
            backend: format!("{:?}", raw_info.backend),
            supports_shader_f64,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: u64::from(limits.max_storage_buffer_binding_size),
            total_vram_bytes,
            safe_vram_budget_bytes,
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ok-cfd-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("failed to request GPU device: {e}"))?;

        let spmv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-spmv-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let spmv_pipeline = make_pipeline(&device, "ok-csr-spmv-f32", CSR_SPMV_WGSL, &spmv_bgl);

        let jacobi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-jacobi-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
            ],
        });
        let jacobi_pipeline =
            make_pipeline(&device, "ok-jacobi-f32", JACOBI_STEP_WGSL, &jacobi_bgl);

        // Resident PCG layouts & pipelines
        let pcg_init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-pcg-init-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let pcg_init_pl = make_pipeline(&device, "ok-pcg-init", RES_PCG_INIT_WGSL, &pcg_init_bgl);

        let res_spmv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-res-spmv-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let res_spmv_pl =
            make_pipeline(&device, "ok-res-spmv", RES_SPMV_GUARDED_WGSL, &res_spmv_bgl);

        let dot_s1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-dot-s1-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
            ],
        });
        let dot1_s1_pl = make_pipeline(&device, "ok-dot1-s1", RES_DOT1_STAGE1_WGSL, &dot_s1_bgl);
        let dot2_s1_pl = make_pipeline(&device, "ok-dot2-s1", RES_DOT2_STAGE1_WGSL, &dot_s1_bgl);

        let stage2_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-stage2-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let pcg_s2_pl = make_pipeline(&device, "ok-pcg-s2", RES_PCG_STAGE2_WGSL, &stage2_bgl);

        let pcg_axpy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-pcg-axpy-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        });
        let pcg_axpy_pl =
            make_pipeline(&device, "ok-pcg-axpy", RES_PCG_AXPY_XRZ_WGSL, &pcg_axpy_bgl);

        let pcg_xpay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-pcg-xpay-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
            ],
        });
        let pcg_xpay_pl = make_pipeline(&device, "ok-pcg-xpay", RES_PCG_XPAY_P_WGSL, &pcg_xpay_bgl);

        // Resident BiCGSTAB layouts & pipelines
        let bicg_init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-bicg-init-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let bicg_init_pl =
            make_pipeline(&device, "ok-bicg-init", RES_BICG_INIT_WGSL, &bicg_init_bgl);

        let bicg_up_p_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-bicg-up-p-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let bicg_up_p_pl = make_pipeline(
            &device,
            "ok-bicg-up-p",
            RES_BICG_UPDATE_P_WGSL,
            &bicg_up_p_bgl,
        );

        let bicg_up_s_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-bicg-up-s-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let bicg_up_s_pl = make_pipeline(
            &device,
            "ok-bicg-up-s",
            RES_BICG_UPDATE_S_WGSL,
            &bicg_up_s_bgl,
        );

        let bicg_up_xr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-bicg-up-xr-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        });
        let bicg_up_xr_pl = make_pipeline(
            &device,
            "ok-bicg-up-xr",
            RES_BICG_UPDATE_XR_WGSL,
            &bicg_up_xr_bgl,
        );
        let bicg_s2_pl = make_pipeline(&device, "ok-bicg-s2", RES_BICG_STAGE2_WGSL, &stage2_bgl);

        let core = Arc::new(GpuCore {
            device,
            queue,
            info: info.clone(),
            spmv_pipeline,
            spmv_bgl,
            jacobi_pipeline,
            jacobi_bgl,
            pcg_init_pl,
            pcg_init_bgl,
            res_spmv_pl,
            res_spmv_bgl,
            dot1_s1_pl,
            dot2_s1_pl,
            dot_s1_bgl,
            pcg_s2_pl,
            stage2_bgl,
            pcg_axpy_pl,
            pcg_axpy_bgl,
            pcg_xpay_pl,
            pcg_xpay_bgl,
            bicg_init_pl,
            bicg_init_bgl,
            bicg_up_p_pl,
            bicg_up_p_bgl,
            bicg_up_s_pl,
            bicg_up_s_bgl,
            bicg_up_xr_pl,
            bicg_up_xr_bgl,
            bicg_s2_pl,
        });

        Ok(Self { core, info })
    }

    /// Return a human-readable backend label (`"GPU (Quadro P600, Vulkan)"`).
    #[must_use]
    pub fn label(&self) -> String {
        format!("GPU ({}, {})", self.info.name, self.info.backend)
    }

    /// Access underlying `wgpu` device reference (for GUI offscreen verification).
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.core.device
    }

    /// Access underlying `wgpu` queue reference.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.core.queue
    }

    /// Upload a [`CsrMatrix`] into persistent GPU buffers (`f32` values, `u32` indices).
    pub fn upload_csr(&self, csr: &CsrMatrix, omega: f32) -> Result<GpuCsrMatrix, String> {
        let n = csr.n;
        let nnz = csr.val.len();
        let row_bytes = (n * std::mem::size_of::<f32>()) as u64;
        let nnz_bytes = (nnz * std::mem::size_of::<f32>()) as u64;
        let max_bind = self
            .info
            .max_storage_buffer_binding_size
            .min(SAFE_VRAM_BUDGET_BYTES);
        if row_bytes > max_bind || nnz_bytes > max_bind {
            return Err(format!(
                "CSR matrix exceeds safe GPU binding cap ({max_bind} B)"
            ));
        }

        let row_ptr_u32: Vec<u32> = csr.row_ptr.iter().map(|&v| v as u32).collect();
        let col_idx_u32: Vec<u32> = csr.col_idx.iter().map(|&v| v as u32).collect();
        let val_f32: Vec<f32> = csr.val.iter().map(|&v| v as f32).collect();
        let inv_diag_f32: Vec<f32> = csr.inv_diag.iter().map(|&v| v as f32).collect();

        let params = ShaderParams {
            n_rows: n as u32,
            omega,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = create_init_buffer(
            &self.core.device,
            &self.core.queue,
            "ok-params",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let row_ptr_buf = create_init_buffer(
            &self.core.device,
            &self.core.queue,
            "ok-row-ptr",
            bytemuck::cast_slice(&row_ptr_u32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let col_idx_buf = create_init_buffer(
            &self.core.device,
            &self.core.queue,
            "ok-col-idx",
            bytemuck::cast_slice(&col_idx_u32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let vals_buf = create_init_buffer(
            &self.core.device,
            &self.core.queue,
            "ok-vals",
            bytemuck::cast_slice(&val_f32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let inv_diag_buf = create_init_buffer(
            &self.core.device,
            &self.core.queue,
            "ok-inv-diag",
            bytemuck::cast_slice(&inv_diag_f32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let vec_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let x_buf = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-x"),
            size: row_bytes.max(4),
            usage: vec_usage,
            mapped_at_creation: false,
        });
        let y_buf = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-y"),
            size: row_bytes.max(4),
            usage: vec_usage,
            mapped_at_creation: false,
        });
        let rhs_buf = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-rhs"),
            size: row_bytes.max(4),
            usage: vec_usage,
            mapped_at_creation: false,
        });
        let staging_buf = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-staging"),
            size: row_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let spmv_bg = self
            .core
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-spmv-bg"),
                layout: &self.core.spmv_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &row_ptr_buf),
                    bg_entry(2, &col_idx_buf),
                    bg_entry(3, &vals_buf),
                    bg_entry(4, &x_buf),
                    bg_entry(5, &y_buf),
                ],
            });
        let jacobi_bg_ab = self
            .core
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-jacobi-bg-ab"),
                layout: &self.core.jacobi_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &row_ptr_buf),
                    bg_entry(2, &col_idx_buf),
                    bg_entry(3, &vals_buf),
                    bg_entry(4, &inv_diag_buf),
                    bg_entry(5, &rhs_buf),
                    bg_entry(6, &x_buf),
                    bg_entry(7, &y_buf),
                ],
            });
        let jacobi_bg_ba = self
            .core
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-jacobi-bg-ba"),
                layout: &self.core.jacobi_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &row_ptr_buf),
                    bg_entry(2, &col_idx_buf),
                    bg_entry(3, &vals_buf),
                    bg_entry(4, &inv_diag_buf),
                    bg_entry(5, &rhs_buf),
                    bg_entry(6, &y_buf),
                    bg_entry(7, &x_buf),
                ],
            });

        Ok(GpuCsrMatrix {
            n,
            row_bytes,
            x_buf,
            y_buf,
            rhs_buf,
            staging_buf,
            spmv_bg,
            jacobi_bg_ab,
            jacobi_bg_ba,
        })
    }

    /// Build a reusable [`GpuResidentContext`] holding CSR, Jacobi preconditioner, and Krylov vectors in VRAM.
    pub fn create_resident(
        &self,
        csr: &CsrMatrix,
        vram_budget_bytes: u64,
        with_bicgstab: bool,
    ) -> Result<GpuResidentContext, String> {
        GpuResidentContext::from_core(
            Arc::clone(&self.core),
            csr,
            vram_budget_bytes,
            with_bicgstab,
        )
    }

    /// Execute `reps` resident `f32` SpMV dispatches (`y = A * x`), reporting separated
    /// `upload_ms`, `kernel_ms` (total across `reps`), and `readback_ms`.
    pub fn spmv_timed(
        &self,
        mat: &GpuCsrMatrix,
        x_f32: &[f32],
        y_f32: &mut [f32],
        reps: usize,
    ) -> Result<GpuSpMvTiming, String> {
        let reps = reps.max(1);
        let t_up = Instant::now();
        self.core
            .queue
            .write_buffer(&mat.x_buf, 0, bytemuck::cast_slice(x_f32));
        self.core.device.poll(wgpu::Maintain::Wait);
        let upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;

        let groups = (mat.n as u32).div_ceil(WORKGROUP_SIZE);
        let t_k = Instant::now();
        let mut enc = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ok-spmv-enc"),
            });
        for _ in 0..reps {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ok-spmv-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.core.spmv_pipeline);
            pass.set_bind_group(0, &mat.spmv_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.core.queue.submit(Some(enc.finish()));
        self.core.device.poll(wgpu::Maintain::Wait);
        let kernel_ms = t_k.elapsed().as_secs_f64() * 1000.0;

        let t_rb = Instant::now();
        let mut enc_cp = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ok-spmv-rb"),
            });
        enc_cp.copy_buffer_to_buffer(&mat.y_buf, 0, &mat.staging_buf, 0, mat.row_bytes);
        self.core.queue.submit(Some(enc_cp.finish()));
        read_staging_f32(&self.core.device, &mat.staging_buf, y_f32)?;
        let readback_ms = t_rb.elapsed().as_secs_f64() * 1000.0;

        Ok(GpuSpMvTiming {
            upload_ms,
            kernel_ms,
            readback_ms,
            dispatches: reps,
        })
    }

    /// Warm-up and measure median `upload_ms`, `kernel_ms`, `readback_ms` across `sample_runs`.
    pub fn spmv_benchmark_median(
        &self,
        mat: &GpuCsrMatrix,
        x_f32: &[f32],
        y_f32: &mut [f32],
        reps: usize,
        warmup_runs: usize,
        sample_runs: usize,
    ) -> Result<GpuSpMvMedianReport, String> {
        let warm = warmup_runs.max(1);
        let samples = sample_runs.max(1);
        for _ in 0..warm {
            let _ = self.spmv_timed(mat, x_f32, y_f32, reps)?;
        }
        let mut ups = Vec::with_capacity(samples);
        let mut kerns = Vec::with_capacity(samples);
        let mut kern_pers = Vec::with_capacity(samples);
        let mut rbs = Vec::with_capacity(samples);
        let mut totals = Vec::with_capacity(samples);
        for _ in 0..samples {
            let t = self.spmv_timed(mat, x_f32, y_f32, reps)?;
            let kp = t.kernel_ms / t.dispatches as f64;
            ups.push(t.upload_ms);
            kerns.push(t.kernel_ms);
            kern_pers.push(kp);
            rbs.push(t.readback_ms);
            totals.push(t.upload_ms + kp + t.readback_ms);
        }
        Ok(GpuSpMvMedianReport {
            upload_ms: median(&mut ups),
            kernel_ms: median(&mut kerns),
            kernel_per_ms: median(&mut kern_pers),
            readback_ms: median(&mut rbs),
            total_1shot_ms: median(&mut totals),
            warmup_runs: warm,
            sample_runs: samples,
        })
    }

    /// Solve `A x = b` using **mixed-precision iterative refinement** (Phase 6A Jacobi sweeps).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_mixed_precision_ir(
        &self,
        csr_f64: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        rel_tol: f64,
        max_outer: usize,
        inner_sweeps: usize,
        omega: f32,
    ) -> Result<MixedPrecisionSolveReport, String> {
        let t_total = Instant::now();
        let n = csr_f64.n;
        let gpu_mat = self.upload_csr(csr_f64, omega)?;
        let sweeps = inner_sweeps.max(2);
        let groups = (n as u32).div_ceil(WORKGROUP_SIZE);

        let mut r_f64 = vec![0.0_f64; n];
        let mut ax_f64 = vec![0.0_f64; n];
        let mut r_f32 = vec![0.0_f32; n];
        let mut d_f32 = vec![0.0_f32; n];
        let zeros_f32 = vec![0.0_f32; n];

        let b_norm = norm2(b).max(1e-30);
        let mut upload_ms = 0.0_f64;
        let mut kernel_ms = 0.0_f64;
        let mut readback_ms = 0.0_f64;
        let mut cpu_f64_ms = 0.0_f64;
        let mut inner_total = 0_usize;
        let mut outer_done = 0_usize;

        let t_c0 = Instant::now();
        csr_f64.matvec_serial(x, &mut ax_f64);
        for i in 0..n {
            r_f64[i] = b[i] - ax_f64[i];
        }
        let mut rel_res = norm2(&r_f64) / b_norm;
        cpu_f64_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

        for outer in 1..=max_outer {
            if rel_res <= rel_tol {
                break;
            }
            outer_done = outer;

            for i in 0..n {
                r_f32[i] = r_f64[i] as f32;
            }
            let t_up = Instant::now();
            self.core
                .queue
                .write_buffer(&gpu_mat.rhs_buf, 0, bytemuck::cast_slice(&r_f32));
            self.core
                .queue
                .write_buffer(&gpu_mat.x_buf, 0, bytemuck::cast_slice(&zeros_f32));
            self.core.device.poll(wgpu::Maintain::Wait);
            upload_ms += t_up.elapsed().as_secs_f64() * 1000.0;

            let t_k = Instant::now();
            let mut enc =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ok-ir-jacobi"),
                    });
            let mut out_in_y = false;
            for s in 0..sweeps {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ok-ir-step"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.core.jacobi_pipeline);
                if s % 2 == 0 {
                    pass.set_bind_group(0, &gpu_mat.jacobi_bg_ab, &[]);
                    out_in_y = true;
                } else {
                    pass.set_bind_group(0, &gpu_mat.jacobi_bg_ba, &[]);
                    out_in_y = false;
                }
                pass.dispatch_workgroups(groups, 1, 1);
            }
            self.core.queue.submit(Some(enc.finish()));
            self.core.device.poll(wgpu::Maintain::Wait);
            kernel_ms += t_k.elapsed().as_secs_f64() * 1000.0;
            inner_total += sweeps;

            let t_rb = Instant::now();
            let src_buf = if out_in_y {
                &gpu_mat.y_buf
            } else {
                &gpu_mat.x_buf
            };
            let mut enc_cp =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ok-ir-rb"),
                    });
            enc_cp.copy_buffer_to_buffer(src_buf, 0, &gpu_mat.staging_buf, 0, gpu_mat.row_bytes);
            self.core.queue.submit(Some(enc_cp.finish()));
            read_staging_f32(&self.core.device, &gpu_mat.staging_buf, &mut d_f32)?;
            readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;

            let t_c = Instant::now();
            for i in 0..n {
                x[i] += f64::from(d_f32[i]);
            }
            csr_f64.matvec_serial(x, &mut ax_f64);
            for i in 0..n {
                r_f64[i] = b[i] - ax_f64[i];
            }
            rel_res = norm2(&r_f64) / b_norm;
            cpu_f64_ms += t_c.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(MixedPrecisionSolveReport {
            backend_used: format!("wgpu-f32/cpu-f64 ({})", self.info.backend),
            outer_iters: outer_done,
            inner_sweeps_total: inner_total,
            final_rel_res_f64: rel_res,
            converged: rel_res <= rel_tol,
            upload_ms,
            kernel_ms,
            readback_ms,
            cpu_f64_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Persistent VRAM context for GPU-resident `Jacobi-PCG` (and optional `BiCGSTAB`) solves.
///
/// The CSR sparsity pattern, numeric `f32` values, Jacobi preconditioner `inv_diag`, and all
/// Krylov vectors remain in GPU VRAM. Only `48 bytes` of scalar convergence state are synced
/// per chunk (`16–32` iterations), and `x` is read back once per outer `f64` refinement step.
pub struct GpuResidentContext {
    core: Arc<GpuCore>,
    n: usize,
    nnz: usize,
    groups: u32,
    row_bytes: u64,
    /// Estimated total VRAM footprint allocated by this context (`bytes`).
    pub estimated_vram_bytes: u64,
    /// Measured one-time matrix CSR upload duration (`ms`).
    pub matrix_upload_ms: f64,

    // Persistent CSR + Jacobi buffers
    vals_buf: wgpu::Buffer,
    inv_diag_buf: wgpu::Buffer,

    // Reusable host staging scratch (avoids per-solve allocations)
    vals_f32: Vec<f32>,
    inv_diag_f32: Vec<f32>,
    r_f64: Vec<f64>,
    ax_f64: Vec<f64>,
    r_f32: Vec<f32>,
    d_f32: Vec<f32>,

    // Uniform parameter buffers (distinct modes for stage2)
    params_buf: wgpu::Buffer,
    s2_mode0_buf: wgpu::Buffer,

    // Resident vector buffers (PCG)
    x_buf: wgpu::Buffer,
    r_buf: wgpu::Buffer,
    scalars_buf: wgpu::Buffer,
    scalars_staging: wgpu::Buffer,
    x_staging: wgpu::Buffer,

    // Prebuilt PCG bind groups
    pcg_init_bg: wgpu::BindGroup,
    pcg_spmv_bg: wgpu::BindGroup,
    pcg_dot_init_bg: wgpu::BindGroup,
    pcg_dot_pap_bg: wgpu::BindGroup,
    pcg_dot_rz_bg: wgpu::BindGroup,
    pcg_s2_init_bg: wgpu::BindGroup,
    pcg_s2_alpha_bg: wgpu::BindGroup,
    pcg_s2_beta_bg: wgpu::BindGroup,
    pcg_axpy_bg: wgpu::BindGroup,
    pcg_xpay_bg: wgpu::BindGroup,

    // Optional BiCGSTAB buffers & bind groups
    bicg: Option<BicgResidentState>,
}

struct BicgResidentState {
    s2_mode3_buf: wgpu::Buffer,
    s2_mode4_buf: wgpu::Buffer,
    init_bg: wgpu::BindGroup,
    up_p_bg: wgpu::BindGroup,
    spmv_v_bg: wgpu::BindGroup,
    up_s_bg: wgpu::BindGroup,
    spmv_t_bg: wgpu::BindGroup,
    up_xr_bg: wgpu::BindGroup,
    dot_rr_bg: wgpu::BindGroup,
    dot_rho_bg: wgpu::BindGroup,
    dot_rhv_bg: wgpu::BindGroup,
    dot_ts_bg: wgpu::BindGroup,
    s2_init_bg: wgpu::BindGroup,
    s2_rho_bg: wgpu::BindGroup,
    s2_alpha_bg: wgpu::BindGroup,
    s2_omega_bg: wgpu::BindGroup,
    s2_check_bg: wgpu::BindGroup,
}

impl GpuResidentContext {
    /// Allocate and upload a `CSR` matrix once into GPU VRAM, checking the safe VRAM budget.
    pub fn from_csr(
        ctx: &GpuContext,
        csr: &CsrMatrix,
        vram_budget_bytes: u64,
        with_bicgstab: bool,
    ) -> Result<Self, String> {
        Self::from_core(Arc::clone(&ctx.core), csr, vram_budget_bytes, with_bicgstab)
    }

    fn from_core(
        core: Arc<GpuCore>,
        csr: &CsrMatrix,
        vram_budget_bytes: u64,
        with_bicgstab: bool,
    ) -> Result<Self, String> {
        let n = csr.n;
        let nnz = csr.val.len();
        if n == 0 {
            return Err("empty CSR matrix".to_owned());
        }
        let budget = vram_budget_bytes.min(SAFE_VRAM_BUDGET_BYTES);
        let max_bind = core.info.max_storage_buffer_binding_size.min(budget);

        let groups = (n as u32).div_ceil(WORKGROUP_SIZE);
        let row_bytes = (n * 4) as u64;
        let row_ptr_bytes = ((n + 1) * 4) as u64;
        let nnz_bytes = (nnz * 4) as u64;
        let partials_bytes = (u64::from(groups) * 8).max(8);
        let scalars_bytes = (SCALAR_SLOTS * 4) as u64;

        let pcg_vecs = 6_u64; // x, r, z, p, ap, x_staging
        let bicg_vecs = if with_bicgstab { 5_u64 } else { 0_u64 }; // rhat, v, s, shat, t
        let est_vram = row_ptr_bytes
            + 2 * nnz_bytes
            + row_bytes // inv_diag
            + (pcg_vecs + bicg_vecs) * row_bytes
            + partials_bytes
            + 2 * scalars_bytes
            + 256;

        if row_ptr_bytes > max_bind
            || nnz_bytes > max_bind
            || row_bytes > max_bind
            || partials_bytes > max_bind
        {
            return Err(format!(
                "matrix buffer exceeds safe single-binding GPU cap ({max_bind} B)"
            ));
        }
        if est_vram > budget {
            return Err(format!(
                "estimated VRAM footprint {est_vram} B exceeds safe budget {budget} B"
            ));
        }

        let vals_f32: Vec<f32> = csr.val.iter().map(|&v| v as f32).collect();
        let inv_diag_f32: Vec<f32> = csr.inv_diag.iter().map(|&v| v as f32).collect();
        let row_ptr_u32: Vec<u32> = csr.row_ptr.iter().map(|&v| v as u32).collect();
        let col_idx_u32: Vec<u32> = csr.col_idx.iter().map(|&v| v as u32).collect();

        let t_up = Instant::now();
        let row_ptr_buf = create_init_buffer(
            &core.device,
            &core.queue,
            "ok-res-row-ptr",
            bytemuck::cast_slice(&row_ptr_u32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let col_idx_buf = create_init_buffer(
            &core.device,
            &core.queue,
            "ok-res-col-idx",
            bytemuck::cast_slice(&col_idx_u32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let vals_buf = create_init_buffer(
            &core.device,
            &core.queue,
            "ok-res-vals",
            bytemuck::cast_slice(&vals_f32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let inv_diag_buf = create_init_buffer(
            &core.device,
            &core.queue,
            "ok-res-inv-diag",
            bytemuck::cast_slice(&inv_diag_f32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let params_buf = create_init_buffer(
            &core.device,
            &core.queue,
            "ok-res-params",
            bytemuck::bytes_of(&ResParams {
                n_rows: n as u32,
                num_groups: groups,
                target_sq: 1e-8,
                mode: 0,
            }),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let make_mode_buf = |mode: u32, label: &str| {
            create_init_buffer(
                &core.device,
                &core.queue,
                label,
                bytemuck::bytes_of(&ResParams {
                    n_rows: n as u32,
                    num_groups: groups,
                    target_sq: 1e-8,
                    mode,
                }),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
        };
        let s2_mode0_buf = make_mode_buf(0, "ok-s2-m0");
        let s2_mode1_buf = make_mode_buf(1, "ok-s2-m1");
        let s2_mode2_buf = make_mode_buf(2, "ok-s2-m2");

        let vec_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let alloc_vec = |label: &str| {
            core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: row_bytes.max(4),
                usage: vec_usage,
                mapped_at_creation: false,
            })
        };

        let x_buf = alloc_vec("ok-res-x");
        let r_buf = alloc_vec("ok-res-r");
        let z_buf = alloc_vec("ok-res-z");
        let p_buf = alloc_vec("ok-res-p");
        let ap_buf = alloc_vec("ok-res-ap");
        let partials_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-res-partials"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scalars_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-res-scalars"),
            size: scalars_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scalars_staging = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-res-scalars-rb"),
            size: scalars_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let x_staging = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-res-x-rb"),
            size: row_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pcg_init_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-init-bg"),
            layout: &core.pcg_init_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &inv_diag_buf),
                bg_entry(2, &r_buf),
                bg_entry(3, &x_buf),
                bg_entry(4, &z_buf),
                bg_entry(5, &p_buf),
            ],
        });
        let pcg_spmv_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-spmv-bg"),
            layout: &core.res_spmv_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &row_ptr_buf),
                bg_entry(2, &col_idx_buf),
                bg_entry(3, &vals_buf),
                bg_entry(4, &p_buf),
                bg_entry(5, &ap_buf),
                bg_entry(6, &scalars_buf),
            ],
        });
        let pcg_dot_init_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-dot-init-bg"),
            layout: &core.dot_s1_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &r_buf),
                bg_entry(2, &z_buf),
                bg_entry(3, &partials_buf),
                bg_entry(4, &scalars_buf),
            ],
        });
        let pcg_dot_pap_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-dot-pap-bg"),
            layout: &core.dot_s1_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &p_buf),
                bg_entry(2, &ap_buf),
                bg_entry(3, &partials_buf),
                bg_entry(4, &scalars_buf),
            ],
        });
        let pcg_dot_rz_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-dot-rz-bg"),
            layout: &core.dot_s1_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &r_buf),
                bg_entry(2, &z_buf),
                bg_entry(3, &partials_buf),
                bg_entry(4, &scalars_buf),
            ],
        });
        let pcg_s2_init_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-s2-init-bg"),
            layout: &core.stage2_bgl,
            entries: &[
                bg_entry(0, &s2_mode0_buf),
                bg_entry(1, &partials_buf),
                bg_entry(2, &scalars_buf),
            ],
        });
        let pcg_s2_alpha_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-s2-alpha-bg"),
            layout: &core.stage2_bgl,
            entries: &[
                bg_entry(0, &s2_mode1_buf),
                bg_entry(1, &partials_buf),
                bg_entry(2, &scalars_buf),
            ],
        });
        let pcg_s2_beta_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-s2-beta-bg"),
            layout: &core.stage2_bgl,
            entries: &[
                bg_entry(0, &s2_mode2_buf),
                bg_entry(1, &partials_buf),
                bg_entry(2, &scalars_buf),
            ],
        });
        let pcg_axpy_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-axpy-bg"),
            layout: &core.pcg_axpy_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &inv_diag_buf),
                bg_entry(2, &p_buf),
                bg_entry(3, &ap_buf),
                bg_entry(4, &x_buf),
                bg_entry(5, &r_buf),
                bg_entry(6, &z_buf),
                bg_entry(7, &scalars_buf),
            ],
        });
        let pcg_xpay_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-pcg-xpay-bg"),
            layout: &core.pcg_xpay_bgl,
            entries: &[
                bg_entry(0, &params_buf),
                bg_entry(1, &z_buf),
                bg_entry(2, &p_buf),
                bg_entry(3, &scalars_buf),
            ],
        });

        let bicg = if with_bicgstab {
            let s2_mode3_buf = make_mode_buf(3, "ok-s2-m3");
            let s2_mode4_buf = make_mode_buf(4, "ok-s2-m4");
            let rhat_buf = alloc_vec("ok-bicg-rhat");
            let v_buf = alloc_vec("ok-bicg-v");
            let s_buf = alloc_vec("ok-bicg-s");
            let shat_buf = alloc_vec("ok-bicg-shat");
            let t_buf = alloc_vec("ok-bicg-t");
            // Reuse `z_buf` as `phat_buf` and `ap_buf` as nothing extra.
            let phat_buf = &z_buf;

            let init_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-init-bg"),
                layout: &core.bicg_init_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &r_buf),
                    bg_entry(2, &rhat_buf),
                    bg_entry(3, &x_buf),
                    bg_entry(4, &p_buf),
                    bg_entry(5, &v_buf),
                ],
            });
            let up_p_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-up-p-bg"),
                layout: &core.bicg_up_p_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &r_buf),
                    bg_entry(2, &v_buf),
                    bg_entry(3, &inv_diag_buf),
                    bg_entry(4, &p_buf),
                    bg_entry(5, phat_buf),
                    bg_entry(6, &scalars_buf),
                ],
            });
            let spmv_v_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-spmv-v-bg"),
                layout: &core.res_spmv_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &row_ptr_buf),
                    bg_entry(2, &col_idx_buf),
                    bg_entry(3, &vals_buf),
                    bg_entry(4, phat_buf),
                    bg_entry(5, &v_buf),
                    bg_entry(6, &scalars_buf),
                ],
            });
            let up_s_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-up-s-bg"),
                layout: &core.bicg_up_s_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &r_buf),
                    bg_entry(2, &v_buf),
                    bg_entry(3, &inv_diag_buf),
                    bg_entry(4, &s_buf),
                    bg_entry(5, &shat_buf),
                    bg_entry(6, &scalars_buf),
                ],
            });
            let spmv_t_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-spmv-t-bg"),
                layout: &core.res_spmv_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &row_ptr_buf),
                    bg_entry(2, &col_idx_buf),
                    bg_entry(3, &vals_buf),
                    bg_entry(4, &shat_buf),
                    bg_entry(5, &t_buf),
                    bg_entry(6, &scalars_buf),
                ],
            });
            let up_xr_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-up-xr-bg"),
                layout: &core.bicg_up_xr_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, phat_buf),
                    bg_entry(2, &shat_buf),
                    bg_entry(3, &s_buf),
                    bg_entry(4, &t_buf),
                    bg_entry(5, &x_buf),
                    bg_entry(6, &r_buf),
                    bg_entry(7, &scalars_buf),
                ],
            });
            let dot_rr_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-dot-rr-bg"),
                layout: &core.dot_s1_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &r_buf),
                    bg_entry(2, &r_buf),
                    bg_entry(3, &partials_buf),
                    bg_entry(4, &scalars_buf),
                ],
            });
            let dot_rho_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-dot-rho-bg"),
                layout: &core.dot_s1_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &rhat_buf),
                    bg_entry(2, &r_buf),
                    bg_entry(3, &partials_buf),
                    bg_entry(4, &scalars_buf),
                ],
            });
            let dot_rhv_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-dot-rhv-bg"),
                layout: &core.dot_s1_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &rhat_buf),
                    bg_entry(2, &v_buf),
                    bg_entry(3, &partials_buf),
                    bg_entry(4, &scalars_buf),
                ],
            });
            let dot_ts_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-dot-ts-bg"),
                layout: &core.dot_s1_bgl,
                entries: &[
                    bg_entry(0, &params_buf),
                    bg_entry(1, &t_buf),
                    bg_entry(2, &s_buf),
                    bg_entry(3, &partials_buf),
                    bg_entry(4, &scalars_buf),
                ],
            });
            let s2_init_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-s2-init-bg"),
                layout: &core.stage2_bgl,
                entries: &[
                    bg_entry(0, &s2_mode0_buf),
                    bg_entry(1, &partials_buf),
                    bg_entry(2, &scalars_buf),
                ],
            });
            let s2_rho_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-s2-rho-bg"),
                layout: &core.stage2_bgl,
                entries: &[
                    bg_entry(0, &s2_mode1_buf),
                    bg_entry(1, &partials_buf),
                    bg_entry(2, &scalars_buf),
                ],
            });
            let s2_alpha_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-s2-alpha-bg"),
                layout: &core.stage2_bgl,
                entries: &[
                    bg_entry(0, &s2_mode2_buf),
                    bg_entry(1, &partials_buf),
                    bg_entry(2, &scalars_buf),
                ],
            });
            let s2_omega_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-s2-omega-bg"),
                layout: &core.stage2_bgl,
                entries: &[
                    bg_entry(0, &s2_mode3_buf),
                    bg_entry(1, &partials_buf),
                    bg_entry(2, &scalars_buf),
                ],
            });
            let s2_check_bg = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-bicg-s2-check-bg"),
                layout: &core.stage2_bgl,
                entries: &[
                    bg_entry(0, &s2_mode4_buf),
                    bg_entry(1, &partials_buf),
                    bg_entry(2, &scalars_buf),
                ],
            });

            Some(BicgResidentState {
                s2_mode3_buf,
                s2_mode4_buf,
                init_bg,
                up_p_bg,
                spmv_v_bg,
                up_s_bg,
                spmv_t_bg,
                up_xr_bg,
                dot_rr_bg,
                dot_rho_bg,
                dot_rhv_bg,
                dot_ts_bg,
                s2_init_bg,
                s2_rho_bg,
                s2_alpha_bg,
                s2_omega_bg,
                s2_check_bg,
            })
        } else {
            None
        };

        core.device.poll(wgpu::Maintain::Wait);
        let matrix_upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            core,
            n,
            nnz,
            groups,
            row_bytes,
            estimated_vram_bytes: est_vram,
            matrix_upload_ms,
            vals_buf,
            inv_diag_buf,
            vals_f32,
            inv_diag_f32,
            r_f64: vec![0.0; n],
            ax_f64: vec![0.0; n],
            r_f32: vec![0.0; n],
            d_f32: vec![0.0; n],
            params_buf,
            s2_mode0_buf,
            x_buf,
            r_buf,
            scalars_buf,
            scalars_staging,
            x_staging,
            pcg_init_bg,
            pcg_spmv_bg,
            pcg_dot_init_bg,
            pcg_dot_pap_bg,
            pcg_dot_rz_bg,
            pcg_s2_init_bg,
            pcg_s2_alpha_bg,
            pcg_s2_beta_bg,
            pcg_axpy_bg,
            pcg_xpay_bg,
            bicg,
        })
    }

    /// Update numeric CSR values and Jacobi `inv_diag` in-place in VRAM (same sparsity pattern).
    pub fn update_values(&mut self, csr: &CsrMatrix) -> Result<f64, String> {
        if csr.n != self.n || csr.val.len() != self.nnz {
            return Err("CSR sparsity mismatch in GpuResidentContext::update_values".to_owned());
        }
        for (dst, &src) in self.vals_f32.iter_mut().zip(csr.val.iter()) {
            *dst = src as f32;
        }
        for (dst, &src) in self.inv_diag_f32.iter_mut().zip(csr.inv_diag.iter()) {
            *dst = src as f32;
        }
        let t_up = Instant::now();
        self.core
            .queue
            .write_buffer(&self.vals_buf, 0, bytemuck::cast_slice(&self.vals_f32));
        self.core.queue.write_buffer(
            &self.inv_diag_buf,
            0,
            bytemuck::cast_slice(&self.inv_diag_f32),
        );
        self.core.device.poll(wgpu::Maintain::Wait);
        Ok(t_up.elapsed().as_secs_f64() * 1000.0)
    }

    /// Solve SPD `A x = b` via **GPU-Resident `Jacobi-PCG` (`f32` VRAM)** wrapped in outer **`f64`
    /// defect correction**. Sparsity and matrix values remain resident in VRAM throughout.
    pub fn solve_pcg_resident(
        &mut self,
        csr_f64: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        cfg: ResidentSolveConfig,
    ) -> Result<ResidentSolveReport, String> {
        let t_total = Instant::now();
        let n = self.n;
        if csr_f64.n != n || b.len() != n || x.len() != n {
            return Err("dimension mismatch in solve_pcg_resident".to_owned());
        }
        let chunk = cfg.chunk_size.clamp(1, 64);
        let b_norm = norm2(b).max(1e-30);

        let mut rhs_upload_ms = 0.0_f64;
        let mut kernel_ms = 0.0_f64;
        let mut scalar_sync_ms = 0.0_f64;
        let mut readback_ms = 0.0_f64;
        let mut cpu_f64_ms = 0.0_f64;
        let mut inner_total = 0_usize;
        let mut outer_done = 0_usize;

        let t_c0 = Instant::now();
        csr_f64.matvec_serial(x, &mut self.ax_f64);
        for i in 0..n {
            self.r_f64[i] = b[i] - self.ax_f64[i];
        }
        let mut r_norm = norm2(&self.r_f64);
        let mut rel_res = r_norm / b_norm;
        cpu_f64_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

        let zero_scalars = [0.0_f32; SCALAR_SLOTS];
        let mut host_scalars = [0.0_f32; SCALAR_SLOTS];

        for outer in 1..=cfg.max_outer {
            if rel_res <= cfg.rel_tol || r_norm <= 1e-300 {
                break;
            }
            outer_done = outer;

            // Normalize residual before casting to f32 so outer f64 refinement never underflows f32!
            let r_scale = r_norm;
            let inv_scale = 1.0 / r_scale;
            for i in 0..n {
                self.r_f32[i] = (self.r_f64[i] * inv_scale) as f32;
            }
            let target_sq = cfg.inner_rel_tol * cfg.inner_rel_tol;
            let mode0_params = ResParams {
                n_rows: n as u32,
                num_groups: self.groups,
                target_sq,
                mode: 0,
            };

            let t_up = Instant::now();
            self.core
                .queue
                .write_buffer(&self.r_buf, 0, bytemuck::cast_slice(&self.r_f32));
            self.core
                .queue
                .write_buffer(&self.scalars_buf, 0, bytemuck::cast_slice(&zero_scalars));
            self.core
                .queue
                .write_buffer(&self.s2_mode0_buf, 0, bytemuck::bytes_of(&mode0_params));
            self.core
                .queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&mode0_params));
            self.core.device.poll(wgpu::Maintain::Wait);
            rhs_upload_ms += t_up.elapsed().as_secs_f64() * 1000.0;

            // Init pass: x=0, z=M^-1 r, p=z, rz0=r.z, rr0=r.r
            let t_k0 = Instant::now();
            {
                let mut enc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-pcg-init-enc"),
                        });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ok-pcg-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.pcg_init_pl);
                    pass.set_bind_group(0, &self.pcg_init_bg, &[]);
                    pass.dispatch_workgroups(self.groups, 1, 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ok-pcg-dot-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.dot2_s1_pl);
                    pass.set_bind_group(0, &self.pcg_dot_init_bg, &[]);
                    pass.dispatch_workgroups(self.groups, 1, 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ok-pcg-s2-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.pcg_s2_pl);
                    pass.set_bind_group(0, &self.pcg_s2_init_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                self.core.queue.submit(Some(enc.finish()));
                self.core.device.poll(wgpu::Maintain::Wait);
            }
            kernel_ms += t_k0.elapsed().as_secs_f64() * 1000.0;

            let mut it_queued = 0_usize;
            while it_queued < cfg.max_inner_iters {
                let batch = chunk.min(cfg.max_inner_iters - it_queued);
                let t_k = Instant::now();
                let mut enc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-pcg-chunk"),
                        });
                for _ in 0..batch {
                    // 1. Ap = A * p
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-spmv"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.res_spmv_pl);
                        pass.set_bind_group(0, &self.pcg_spmv_bg, &[]);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 2. pAp = dot(p, Ap)
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-dot-pap"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.dot1_s1_pl);
                        pass.set_bind_group(0, &self.pcg_dot_pap_bg, &[]);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-s2-alpha"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.pcg_s2_pl);
                        pass.set_bind_group(0, &self.pcg_s2_alpha_bg, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    // 3. x += alpha*p, r -= alpha*Ap, z = M^-1 r
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-axpy-xrz"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.pcg_axpy_pl);
                        pass.set_bind_group(0, &self.pcg_axpy_bg, &[]);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 4. (rz_new, rr) = (dot(r, z), dot(r, r))
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-dot-rz"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.dot2_s1_pl);
                        pass.set_bind_group(0, &self.pcg_dot_rz_bg, &[]);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-s2-beta"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.pcg_s2_pl);
                        pass.set_bind_group(0, &self.pcg_s2_beta_bg, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    // 5. p = z + beta*p
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pcg-xpay-p"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.core.pcg_xpay_pl);
                        pass.set_bind_group(0, &self.pcg_xpay_bg, &[]);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                }
                self.core.queue.submit(Some(enc.finish()));
                self.core.device.poll(wgpu::Maintain::Wait);
                kernel_ms += t_k.elapsed().as_secs_f64() * 1000.0;
                it_queued += batch;

                // Read only 48 bytes of scalar convergence state per chunk
                let t_sync = Instant::now();
                let mut enc_sc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-pcg-sc-rb"),
                        });
                enc_sc.copy_buffer_to_buffer(
                    &self.scalars_buf,
                    0,
                    &self.scalars_staging,
                    0,
                    (SCALAR_SLOTS * 4) as u64,
                );
                self.core.queue.submit(Some(enc_sc.finish()));
                read_staging_f32(&self.core.device, &self.scalars_staging, &mut host_scalars)?;
                scalar_sync_ms += t_sync.elapsed().as_secs_f64() * 1000.0;

                if host_scalars[6] != 0.0 {
                    break;
                }
            }
            inner_total += host_scalars[8].round() as usize;

            // Readback correction vector once per outer refinement step
            let t_rb = Instant::now();
            let mut enc_cp =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ok-pcg-x-rb"),
                    });
            enc_cp.copy_buffer_to_buffer(&self.x_buf, 0, &self.x_staging, 0, self.row_bytes);
            self.core.queue.submit(Some(enc_cp.finish()));
            read_staging_f32(&self.core.device, &self.x_staging, &mut self.d_f32)?;
            readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;

            let t_c = Instant::now();
            let prev_rel = rel_res;
            for i in 0..n {
                let di = f64::from(self.d_f32[i]);
                if di.is_finite() {
                    x[i] += r_scale * di;
                }
            }
            csr_f64.matvec_serial(x, &mut self.ax_f64);
            for i in 0..n {
                self.r_f64[i] = b[i] - self.ax_f64[i];
            }
            r_norm = norm2(&self.r_f64);
            rel_res = r_norm / b_norm;
            cpu_f64_ms += t_c.elapsed().as_secs_f64() * 1000.0;

            if !rel_res.is_finite() || rel_res >= prev_rel * 0.999 {
                break;
            }
        }

        Ok(ResidentSolveReport {
            backend_used: format!(
                "GPU ({}, {}) — resident Jacobi-PCG (f32 VRAM + f64 refinement)",
                self.core.info.name, self.core.info.backend
            ),
            used_gpu: true,
            outer_iters: outer_done,
            inner_iters_total: inner_total,
            final_rel_res_f64: rel_res,
            converged: rel_res <= cfg.rel_tol,
            matrix_upload_ms: self.matrix_upload_ms,
            rhs_upload_ms,
            kernel_ms,
            scalar_sync_ms,
            readback_ms,
            cpu_f64_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            estimated_vram_bytes: self.estimated_vram_bytes,
        })
    }

    /// Solve general (nonsymmetric) `A x = b` via **GPU-Resident `Jacobi-BiCGSTAB` (`f32` VRAM)**
    /// with outer **`f64` defect correction**. Requires `with_bicgstab = true` at creation.
    pub fn solve_bicgstab_resident(
        &mut self,
        csr_f64: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        cfg: ResidentSolveConfig,
    ) -> Result<ResidentSolveReport, String> {
        let bicg = self
            .bicg
            .as_ref()
            .ok_or_else(|| "GpuResidentContext created with with_bicgstab = false".to_owned())?;
        let t_total = Instant::now();
        let n = self.n;
        if csr_f64.n != n || b.len() != n || x.len() != n {
            return Err("dimension mismatch in solve_bicgstab_resident".to_owned());
        }
        let chunk = cfg.chunk_size.clamp(1, 48);
        let b_norm = norm2(b).max(1e-30);

        let mut rhs_upload_ms = 0.0_f64;
        let mut kernel_ms = 0.0_f64;
        let mut scalar_sync_ms = 0.0_f64;
        let mut readback_ms = 0.0_f64;
        let mut cpu_f64_ms = 0.0_f64;
        let mut inner_total = 0_usize;
        let mut outer_done = 0_usize;

        let t_c0 = Instant::now();
        csr_f64.matvec_serial(x, &mut self.ax_f64);
        for i in 0..n {
            self.r_f64[i] = b[i] - self.ax_f64[i];
        }
        let mut r_norm = norm2(&self.r_f64);
        let mut rel_res = r_norm / b_norm;
        cpu_f64_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

        let zero_scalars = [0.0_f32; SCALAR_SLOTS];
        let mut host_scalars = [0.0_f32; SCALAR_SLOTS];

        for outer in 1..=cfg.max_outer {
            if rel_res <= cfg.rel_tol || r_norm <= 1e-300 {
                break;
            }
            outer_done = outer;

            let r_scale = r_norm;
            let inv_scale = 1.0 / r_scale;
            for i in 0..n {
                self.r_f32[i] = (self.r_f64[i] * inv_scale) as f32;
            }
            let target_sq = cfg.inner_rel_tol * cfg.inner_rel_tol;
            let mode0_params = ResParams {
                n_rows: n as u32,
                num_groups: self.groups,
                target_sq,
                mode: 0,
            };
            let _ = (&bicg.s2_mode3_buf, &bicg.s2_mode4_buf);

            let t_up = Instant::now();
            self.core
                .queue
                .write_buffer(&self.r_buf, 0, bytemuck::cast_slice(&self.r_f32));
            self.core
                .queue
                .write_buffer(&self.scalars_buf, 0, bytemuck::cast_slice(&zero_scalars));
            self.core
                .queue
                .write_buffer(&self.s2_mode0_buf, 0, bytemuck::bytes_of(&mode0_params));
            self.core
                .queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&mode0_params));
            self.core.device.poll(wgpu::Maintain::Wait);
            rhs_upload_ms += t_up.elapsed().as_secs_f64() * 1000.0;

            let t_k0 = Instant::now();
            {
                let mut enc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-bicg-init-enc"),
                        });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bicg-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.bicg_init_pl);
                    pass.set_bind_group(0, &bicg.init_bg, &[]);
                    pass.dispatch_workgroups(self.groups, 1, 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bicg-dot-rr0"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.dot1_s1_pl);
                    pass.set_bind_group(0, &bicg.dot_rr_bg, &[]);
                    pass.dispatch_workgroups(self.groups, 1, 1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bicg-s2-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.core.bicg_s2_pl);
                    pass.set_bind_group(0, &bicg.s2_init_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                self.core.queue.submit(Some(enc.finish()));
                self.core.device.poll(wgpu::Maintain::Wait);
            }
            kernel_ms += t_k0.elapsed().as_secs_f64() * 1000.0;

            let mut it_queued = 0_usize;
            while it_queued < cfg.max_inner_iters {
                let batch = chunk.min(cfg.max_inner_iters - it_queued);
                let t_k = Instant::now();
                let mut enc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-bicg-chunk"),
                        });
                for _ in 0..batch {
                    // 1. rho = dot(rhat, r), beta
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-dot-rho"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.dot1_s1_pl);
                        p.set_bind_group(0, &bicg.dot_rho_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-s2-rho"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_s2_pl);
                        p.set_bind_group(0, &bicg.s2_rho_bg, &[]);
                        p.dispatch_workgroups(1, 1, 1);
                    }
                    // 2. p, phat
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-up-p"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_up_p_pl);
                        p.set_bind_group(0, &bicg.up_p_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 3. v = A * phat
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-spmv-v"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.res_spmv_pl);
                        p.set_bind_group(0, &bicg.spmv_v_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 4. alpha = rho / dot(rhat, v)
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-dot-rhv"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.dot1_s1_pl);
                        p.set_bind_group(0, &bicg.dot_rhv_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-s2-alpha"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_s2_pl);
                        p.set_bind_group(0, &bicg.s2_alpha_bg, &[]);
                        p.dispatch_workgroups(1, 1, 1);
                    }
                    // 5. s, shat
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-up-s"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_up_s_pl);
                        p.set_bind_group(0, &bicg.up_s_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 6. t = A * shat
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-spmv-t"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.res_spmv_pl);
                        p.set_bind_group(0, &bicg.spmv_t_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 7. omega = dot(t, s) / dot(t, t)
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-dot-ts"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.dot2_s1_pl);
                        p.set_bind_group(0, &bicg.dot_ts_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-s2-omega"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_s2_pl);
                        p.set_bind_group(0, &bicg.s2_omega_bg, &[]);
                        p.dispatch_workgroups(1, 1, 1);
                    }
                    // 8. x, r update
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-up-xr"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_up_xr_pl);
                        p.set_bind_group(0, &bicg.up_xr_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    // 9. rr = dot(r, r)
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-dot-rr"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.dot1_s1_pl);
                        p.set_bind_group(0, &bicg.dot_rr_bg, &[]);
                        p.dispatch_workgroups(self.groups, 1, 1);
                    }
                    {
                        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bicg-s2-check"),
                            timestamp_writes: None,
                        });
                        p.set_pipeline(&self.core.bicg_s2_pl);
                        p.set_bind_group(0, &bicg.s2_check_bg, &[]);
                        p.dispatch_workgroups(1, 1, 1);
                    }
                }
                self.core.queue.submit(Some(enc.finish()));
                self.core.device.poll(wgpu::Maintain::Wait);
                kernel_ms += t_k.elapsed().as_secs_f64() * 1000.0;
                it_queued += batch;

                let t_sync = Instant::now();
                let mut enc_sc =
                    self.core
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ok-bicg-sc-rb"),
                        });
                enc_sc.copy_buffer_to_buffer(
                    &self.scalars_buf,
                    0,
                    &self.scalars_staging,
                    0,
                    (SCALAR_SLOTS * 4) as u64,
                );
                self.core.queue.submit(Some(enc_sc.finish()));
                read_staging_f32(&self.core.device, &self.scalars_staging, &mut host_scalars)?;
                scalar_sync_ms += t_sync.elapsed().as_secs_f64() * 1000.0;
                if host_scalars[6] != 0.0 {
                    break;
                }
            }
            inner_total += host_scalars[8].round() as usize;

            let t_rb = Instant::now();
            let mut enc_cp =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ok-bicg-x-rb"),
                    });
            enc_cp.copy_buffer_to_buffer(&self.x_buf, 0, &self.x_staging, 0, self.row_bytes);
            self.core.queue.submit(Some(enc_cp.finish()));
            read_staging_f32(&self.core.device, &self.x_staging, &mut self.d_f32)?;
            readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;

            let t_c = Instant::now();
            let prev_rel = rel_res;
            for i in 0..n {
                let di = f64::from(self.d_f32[i]);
                if di.is_finite() {
                    x[i] += r_scale * di;
                }
            }
            csr_f64.matvec_serial(x, &mut self.ax_f64);
            for i in 0..n {
                self.r_f64[i] = b[i] - self.ax_f64[i];
            }
            r_norm = norm2(&self.r_f64);
            rel_res = r_norm / b_norm;
            cpu_f64_ms += t_c.elapsed().as_secs_f64() * 1000.0;

            if !rel_res.is_finite() || rel_res >= prev_rel * 0.999 {
                break;
            }
        }

        Ok(ResidentSolveReport {
            backend_used: format!(
                "GPU ({}, {}) — resident Jacobi-BiCGSTAB (f32 VRAM + f64 refinement)",
                self.core.info.name, self.core.info.backend
            ),
            used_gpu: true,
            outer_iters: outer_done,
            inner_iters_total: inner_total,
            final_rel_res_f64: rel_res,
            converged: rel_res <= cfg.rel_tol,
            matrix_upload_ms: self.matrix_upload_ms,
            rhs_upload_ms,
            kernel_ms,
            scalar_sync_ms,
            readback_ms,
            cpu_f64_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            estimated_vram_bytes: self.estimated_vram_bytes,
        })
    }
}

/// Attempt GPU mixed-precision iterative refinement, falling back transparently to CPU `f64`
/// damped Jacobi if no GPU adapter is available or device creation fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_mixed_or_cpu_fallback(
    csr_f64: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_outer: usize,
    inner_sweeps: usize,
    omega: f32,
) -> MixedPrecisionSolveReport {
    if let Ok(ctx) = GpuContext::try_init() {
        if let Ok(rep) =
            ctx.solve_mixed_precision_ir(csr_f64, b, x, rel_tol, max_outer, inner_sweeps, omega)
        {
            return rep;
        }
    }

    // CPU f64 fallback
    let t0 = Instant::now();
    let n = csr_f64.n;
    let mut ax = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let b_norm = norm2(b).max(1e-30);
    let om = f64::from(omega);
    let mut rel_res = 1.0_f64;
    let mut total_sweeps = 0_usize;
    let mut outer_done = 0_usize;
    for outer in 1..=max_outer {
        csr_f64.matvec_serial(x, &mut ax);
        let mut r2 = 0.0_f64;
        for i in 0..n {
            let r = b[i] - ax[i];
            r2 += r * r;
        }
        rel_res = r2.sqrt() / b_norm;
        if rel_res <= rel_tol {
            break;
        }
        outer_done = outer;
        for _ in 0..inner_sweeps {
            csr_f64.matvec_serial(x, &mut ax);
            for i in 0..n {
                x_next[i] = x[i] + om * csr_f64.inv_diag[i] * (b[i] - ax[i]);
            }
            x.copy_from_slice(&x_next);
            total_sweeps += 1;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    MixedPrecisionSolveReport {
        backend_used: "cpu-f64-fallback".to_owned(),
        outer_iters: outer_done,
        inner_sweeps_total: total_sweeps,
        final_rel_res_f64: rel_res,
        converged: rel_res <= rel_tol,
        upload_ms: 0.0,
        kernel_ms: 0.0,
        readback_ms: 0.0,
        cpu_f64_ms: ms,
        total_ms: ms,
    }
}

/// Attempt GPU-resident `Jacobi-PCG` (`f32` VRAM + `f64` refinement), falling back cleanly to
/// CPU `f64` Jacobi-PCG if no GPU adapter is present or VRAM exceeds the safe budget.
pub fn solve_pcg_resident_or_cpu_fallback(
    csr_f64: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    cfg: ResidentSolveConfig,
) -> ResidentSolveReport {
    let reason = match GpuContext::try_init() {
        Ok(ctx) => match ctx.create_resident(csr_f64, cfg.vram_budget_bytes, false) {
            Ok(mut res) => match res.solve_pcg_resident(csr_f64, b, x, cfg) {
                Ok(rep) => return rep,
                Err(e) => e,
            },
            Err(e) => e,
        },
        Err(e) => e,
    };

    // Safe CPU f64 Jacobi-PCG fallback
    let t0 = Instant::now();
    let n = csr_f64.n;
    let b_norm = norm2(b).max(1e-30);
    let mut r = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];
    csr_f64.matvec_serial(x, &mut ap);
    for i in 0..n {
        r[i] = b[i] - ap[i];
        z[i] = csr_f64.inv_diag[i] * r[i];
        p[i] = z[i];
    }
    let mut rz = dot(&r, &z);
    let mut rel_res = norm2(&r) / b_norm;
    let mut iters = 0_usize;
    let max_it = cfg.max_inner_iters.saturating_mul(cfg.max_outer.max(1));
    for it in 1..=max_it {
        if rel_res <= cfg.rel_tol {
            break;
        }
        iters = it;
        csr_f64.matvec_serial(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-300 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = csr_f64.inv_diag[i] * r[i];
        }
        rel_res = norm2(&r) / b_norm;
        let rz_new = dot(&r, &z);
        if rz.abs() < 1e-300 {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    ResidentSolveReport {
        backend_used: format!("CPU (f64) — fallback ({reason})"),
        used_gpu: false,
        outer_iters: 1,
        inner_iters_total: iters,
        final_rel_res_f64: rel_res,
        converged: rel_res <= cfg.rel_tol,
        matrix_upload_ms: 0.0,
        rhs_upload_ms: 0.0,
        kernel_ms: 0.0,
        scalar_sync_ms: 0.0,
        readback_ms: 0.0,
        cpu_f64_ms: ms,
        total_ms: ms,
        estimated_vram_bytes: 0,
    }
}

/// Persistent VRAM storage for a CSR matrix and reusable scratch vectors (Phase 6A API).
pub struct GpuCsrMatrix {
    n: usize,
    row_bytes: u64,
    x_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer,
    rhs_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    spmv_bg: wgpu::BindGroup,
    jacobi_bg_ab: wgpu::BindGroup,
    jacobi_bg_ba: wgpu::BindGroup,
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_init_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (data.len() as u64).max(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buf, 0, data);
    }
    buf
}

fn read_staging_f32(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    dst: &mut [f32],
) -> Result<(), String> {
    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    let res = rx
        .recv()
        .map_err(|e| format!("GPU readback channel error: {e}"))?;
    res.map_err(|e| format!("GPU buffer map failed: {e}"))?;
    {
        let data = slice.get_mapped_range();
        let vals: &[f32] = bytemuck::cast_slice(&data);
        dst.copy_from_slice(&vals[..dst.len()]);
    }
    staging.unmap();
    Ok(())
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let m = values.len() / 2;
    if values.len() % 2 == 1 {
        values[m]
    } else {
        0.5 * (values[m - 1] + values[m])
    }
}
