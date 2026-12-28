"""Deterministic pure-stdlib brand asset generator for OK (ok-cfd).

Renders the Clean-Room "Vortex & Streamlines" OK emblem via analytic signed distance
fields (SDF) at 512x512 with antialiased edges, box-downsamples to multi-size icons,
and outputs:
  - assets/ok-cfd-icon-256.png
  - assets/ok-cfd-icon-64.png
  - assets/ok-cfd-icon-64.rgba   (raw 64x64x4 RGBA for infallible eframe include_bytes!)
  - assets/ok-cfd-icon.ico       (multi-size PNG-in-ICO: 16,24,32,48,64,128,256)

Zero third-party dependencies (stdlib only: math, struct, zlib, pathlib).
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c0: tuple[float, float, float], c1: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = clamp(t)
    return (lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t), lerp(c0[2], c1[2], t))


def alpha_over(
    dst: tuple[float, float, float, float],
    src_rgb: tuple[float, float, float],
    src_a: float,
) -> tuple[float, float, float, float]:
    sa = clamp(src_a)
    if sa <= 0.0:
        return dst
    dr, dg, db, da = dst
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-12:
        return (0.0, 0.0, 0.0, 0.0)
    out_r = (src_rgb[0] * sa + dr * da * (1.0 - sa)) / out_a
    out_g = (src_rgb[1] * sa + dg * da * (1.0 - sa)) / out_a
    out_b = (src_rgb[2] * sa + db * da * (1.0 - sa)) / out_a
    return (out_r, out_g, out_b, out_a)


def sd_rounded_box(px: float, py: float, cx: float, cy: float, hx: float, hy: float, r: float) -> float:
    qx = abs(px - cx) - (hx - r)
    qy = abs(py - cy) - (hy - r)
    ox = max(qx, 0.0)
    oy = max(qy, 0.0)
    return math.hypot(ox, oy) + min(max(qx, qy), 0.0) - r


def sd_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    denom = abx * abx + aby * aby
    t = clamp((apx * abx + apy * aby) / denom) if denom > 0.0 else 0.0
    dx = apx - abx * t
    dy = apy - aby * t
    return math.hypot(dx, dy), t


def sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 40,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def sd_polyline(px: float, py: float, pts: list[tuple[float, float]]) -> tuple[float, float]:
    best_d = 1e9
    best_t = 0.0
    n_seg = len(pts) - 1
    for i in range(n_seg):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        d, local_t = sd_segment(px, py, ax, ay, bx, by)
        if d < best_d:
            best_d = d
            best_t = (i + local_t) / n_seg
    return best_d, best_t


def make_arc_points(
    cx: float,
    cy: float,
    radius: float,
    start_deg: float,
    end_deg: float,
    steps: int = 72,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        ang = math.radians(lerp(start_deg, end_deg, i / steps))
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return pts


def render_master(size: int = 512) -> bytearray:
    """Render 512x512 RGBA emblem matching assets/ok-cfd-icon.svg."""
    scale = 512.0 / size

    # Colors (0..1)
    bg0 = (0x0B / 255.0, 0x12 / 255.0, 0x20 / 255.0)
    bg1 = (0x13 / 255.0, 0x23 / 255.0, 0x42 / 255.0)
    cyan = (0x22 / 255.0, 0xD3 / 255.0, 0xEE / 255.0)
    cyan_soft = (0x67 / 255.0, 0xE8 / 255.0, 0xF9 / 255.0)
    cyan_deep = (0x06 / 255.0, 0xB6 / 255.0, 0xD4 / 255.0)
    blue = (0x3B / 255.0, 0x82 / 255.0, 0xF6 / 255.0)
    amber = (0xF5 / 255.0, 0x9E / 255.0, 0x0B / 255.0)
    red = (0xEF / 255.0, 0x44 / 255.0, 0x44 / 255.0)
    stem_col = (0xE2 / 255.0, 0xE8 / 255.0, 0xF0 / 255.0)

    # Precomputed curves in SVG 512x512 space
    # Vortex "O" centered at (164, 256), r=86, bold stroke=44, tight 18-deg flow slit (reads unmistakably as O!)
    o_cx, o_cy = 162.0, 256.0
    o_inner_pts = make_arc_points(o_cx, o_cy, 49.0, 12.0, -245.0, steps=56)

    # Right "K" arms branching from stem center, drawn BEFORE the crisp vertical stem so zero bulb overlap
    k_upper_pts = sample_cubic((320.0, 250.0), (350.0, 242.0), (378.0, 212.0), (424.0, 166.0), steps=36)
    k_lower_pts = sample_cubic((320.0, 262.0), (350.0, 270.0), (378.0, 300.0), (424.0, 346.0), steps=36)

    buf = bytearray(size * size * 4)
    idx = 0
    aa = 1.25 * scale

    for y in range(size):
        py = (y + 0.5) * scale
        for x in range(size):
            px = (x + 0.5) * scale
            col = (0.0, 0.0, 0.0, 0.0)

            # 1. Rounded square background (x,y in 16..496, rx=112)
            d_bg = sd_rounded_box(px, py, 256.0, 256.0, 240.0, 240.0, 112.0)
            if d_bg < aa:
                cov = clamp(0.5 - d_bg / aa)
                t_diag = (px + py) / 1024.0
                base = lerp_rgb(bg0, bg1, t_diag)
                # Subtle radial cyan glow from top-left
                gd = math.hypot((px - 175.0) / 360.0, (py - 155.0) / 360.0)
                glow = max(0.0, 1.0 - gd) ** 2 * 0.16
                base = lerp_rgb(base, cyan, glow)
                col = alpha_over(col, base, cov)

                # Border ring centered at 19..493, stroke 6
                d_border = abs(sd_rounded_box(px, py, 256.0, 256.0, 237.0, 237.0, 109.0)) - 3.0
                if d_border < aa:
                    bcov = clamp(0.5 - d_border / aa) * 0.22 * cov
                    col = alpha_over(col, cyan, bcov)

            # 2. Inner faint swirl arc + bold vortex "O" ring with sleek tight diagonal slit
            if abs(px - o_cx) < 145.0 and abs(py - o_cy) < 145.0:
                di, _ = sd_polyline(px, py, o_inner_pts)
                d_in = di - 4.5
                if d_in < aa:
                    col = alpha_over(col, cyan_soft, clamp(0.5 - d_in / aa) * 0.34)

                # Analytic closed ring (r=86, half_w=22) minus a tight 12-deg slit around -10 deg
                rad = math.hypot(px - o_cx, py - o_cy)
                ang = math.degrees(math.atan2(py - o_cy, px - o_cx))  # -180..180
                d_ring = abs(rad - 86.0) - 22.0
                # Sleek angular slit centered at -2 deg, width ~12 deg -> unmistakably "O"
                slit_half = 6.0
                slit_diff = abs((ang - (-2.0) + 180.0) % 360.0 - 180.0)
                d_slit = rad * math.radians(slit_half - slit_diff)
                d_o = max(d_ring, d_slit)
                if d_o < aa:
                    grad_t = clamp((px - 76.0) / 180.0 * 0.45 + (py - 168.0) / 180.0 * 0.55)
                    col = alpha_over(col, lerp_rgb(cyan, blue, grad_t), clamp(0.5 - d_o / aa))

            # 3. "K" streamline arms FIRST, crisp vertical stem ON TOP (clean junction!)
            if 275.0 <= px <= 462.0 and 125.0 <= py <= 387.0:
                # Upper streamline arm (warm amber -> red, stroke=42 -> half=21)
                du, tu = sd_polyline(px, py, k_upper_pts)
                d_up = du - 21.0
                if d_up < aa:
                    col = alpha_over(col, lerp_rgb(amber, red, tu), clamp(0.5 - d_up / aa))

                # Lower streamline arm (cyan -> deep cyan, stroke=42 -> half=21)
                dl, tl = sd_polyline(px, py, k_lower_pts)
                d_lo = dl - 21.0
                if d_lo < aa:
                    col = alpha_over(col, lerp_rgb(cyan, cyan_deep, tl), clamp(0.5 - d_lo / aa))

                # Crisp vertical stem drawn on top (314, 164) -> (314, 348), stroke=44 -> half=22
                ds, _ = sd_segment(px, py, 314.0, 164.0, 314.0, 348.0)
                d_stem = ds - 22.0
                if d_stem < aa:
                    col = alpha_over(col, stem_col, clamp(0.5 - d_stem / aa))

            buf[idx] = int(clamp(col[0]) * 255.0 + 0.5)
            buf[idx + 1] = int(clamp(col[1]) * 255.0 + 0.5)
            buf[idx + 2] = int(clamp(col[2]) * 255.0 + 0.5)
            buf[idx + 3] = int(clamp(col[3]) * 255.0 + 0.5)
            idx += 4

    return buf


def downsample_premul(src: bytes | bytearray, src_size: int, dst_size: int) -> bytes:
    """High-quality area-averaged downsample in premultiplied RGBA space."""
    if dst_size == src_size:
        return bytes(src)
    out = bytearray(dst_size * dst_size * 4)
    scale = src_size / dst_size
    for dy in range(dst_size):
        sy0 = dy * scale
        sy1 = (dy + 1) * scale
        iy0 = int(math.floor(sy0))
        iy1 = min(src_size, int(math.ceil(sy1)))
        for dx in range(dst_size):
            sx0 = dx * scale
            sx1 = (dx + 1) * scale
            ix0 = int(math.floor(sx0))
            ix1 = min(src_size, int(math.ceil(sx1)))
            ar = ag = ab = aa = wsum = 0.0
            for sy in range(iy0, iy1):
                wy = min(sy + 1.0, sy1) - max(sy, sy0)
                row_off = sy * src_size * 4
                for sx in range(ix0, ix1):
                    wx = min(sx + 1.0, sx1) - max(sx, sx0)
                    w = wx * wy
                    p = row_off + sx * 4
                    a = src[p + 3] / 255.0
                    ar += (src[p] / 255.0) * a * w
                    ag += (src[p + 1] / 255.0) * a * w
                    ab += (src[p + 2] / 255.0) * a * w
                    aa += a * w
                    wsum += w
            o = (dy * dst_size + dx) * 4
            if aa > 1e-12:
                out[o] = int(clamp(ar / aa) * 255.0 + 0.5)
                out[o + 1] = int(clamp(ag / aa) * 255.0 + 0.5)
                out[o + 2] = int(clamp(ab / aa) * 255.0 + 0.5)
                out[o + 3] = int(clamp(aa / wsum) * 255.0 + 0.5)
    return bytes(out)


def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(rgba: bytes, width: int, height: int) -> bytes:
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


def build_ico(entries: list[tuple[int, bytes]]) -> bytes:
    """Build valid multi-size PNG-in-ICO binary."""
    count = len(entries)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    directory = bytearray()
    payload = bytearray()
    for sz, png_bytes in entries:
        dim = 0 if sz >= 256 else sz
        directory.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_bytes), offset))
        payload.extend(png_bytes)
        offset += len(png_bytes)
    return header + bytes(directory) + bytes(payload)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    master = render_master(512)

    ico_entries: list[tuple[int, bytes]] = []
    for sz in ICO_SIZES:
        rgba = downsample_premul(master, 512, sz)
        png = encode_png(rgba, sz, sz)
        ico_entries.append((sz, png))
        if sz == 256:
            (ASSETS / "ok-cfd-icon-256.png").write_bytes(png)
        elif sz == 64:
            (ASSETS / "ok-cfd-icon-64.png").write_bytes(png)
            (ASSETS / "ok-cfd-icon-64.rgba").write_bytes(rgba)

    ico = build_ico(ico_entries)
    (ASSETS / "ok-cfd-icon.ico").write_bytes(ico)

    # Self-verify generated ICO header and layer dimensions
    reserved, img_type, count = struct.unpack("<HHH", ico[:6])
    assert reserved == 0 and img_type == 1 and count == len(ICO_SIZES)
    dims = []
    for i in range(count):
        w, h, _cc, _res, _planes, bpp, size_b, off = struct.unpack("<BBBBHHII", ico[6 + i * 16 : 22 + i * 16])
        actual_w = 256 if w == 0 else w
        actual_h = 256 if h == 0 else h
        assert ico[off : off + 8] == b"\x89PNG\r\n\x1a\n"
        dims.append((actual_w, actual_h, bpp, size_b))
    print(f"GENERATED OK: ico_bytes={len(ico)} layers={len(dims)} dims={dims}")


if __name__ == "__main__":
    main()
