#!/usr/bin/env python3
"""Paint the entry image: a tired tabby working the 3 a.m. shift at a konbini.

Development-time renderer.  Needs Pillow + numpy (NOT part of the shipped
entry: main.py only copies the committed PNG with the standard library).

    python3 tools/render.py

Writes entry.png (1024x1024) and preview_300.png next to the repo root.

Technique notes
---------------
* Everything is painted at 2048x2048 and downsampled with LANCZOS, so every
  edge gets real antialiasing instead of the hard stair-steps that make
  procedural art look like clip art.
* Shapes are built as soft float masks; volume comes from blurring a mask back
  into itself (a cheap ambient-occlusion / form-shadow term) and from linear
  light ramps, not from flat fills.
* Night palette is split: cool cyan from the beverage coolers and the rainy
  window, warm amber from the counter lamp and the till.  The cat sits on the
  seam so it gets a cool rim and a warm face.
* The background is painted sharp and then defocused, so the character stays
  the only high-frequency thing in the frame and survives thumbnailing.
"""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 2048                 # supersampled working resolution
OUT = 1024               # delivered resolution
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNG = np.random.default_rng(20261222)


# --------------------------------------------------------------------------
# tiny raster toolkit
# --------------------------------------------------------------------------

def C(h):
    """'#rrggbb' -> float32 rgb in 0..1."""
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def _L():
    return Image.new("L", (S, S), 0)


def m2a(im):
    return np.asarray(im, np.float32) / 255.0


def _box1(a, r, axis):
    """One box pass of width 2r+1 along an axis, via cumulative sums."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    cs = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float32)
    zs = list(cs.shape)
    zs[axis] = 1
    cs = np.concatenate([np.zeros(zs, np.float32), cs], axis=axis)
    n = a.shape[axis]
    hi = [slice(None)] * a.ndim
    lo = [slice(None)] * a.ndim
    hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    lo[axis] = slice(0, n)
    return (cs[tuple(hi)] - cs[tuple(lo)]) * (1.0 / (2 * r + 1))


def blurf(a, r):
    """Gaussian-equivalent blur of a float array (2-D or H*W*C).

    Three box passes approximate a Gaussian closely enough for shading work,
    and cost the same no matter how wide the radius is -- which matters here
    because the glow passes use radii of 200+ pixels.
    """
    if r <= 0:
        return np.asarray(a, np.float32)
    br = max(1, int(round(r - 0.5)))
    a = np.ascontiguousarray(a, np.float32)
    for _ in range(3):
        a = _box1(a, br, 0)
        a = _box1(a, br, 1)
    return a


def mask(fn, blur=1.0):
    """Rasterise a draw callback into a soft 0..1 mask."""
    im = _L()
    fn(ImageDraw.Draw(im))
    a = m2a(im)
    return blurf(a, blur) if blur else a


def m_ellipse(cx, cy, rx, ry, blur=1.0):
    return mask(lambda d: d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255), blur)


def m_rect(x0, y0, x1, y1, blur=1.0, radius=0):
    if radius:
        return mask(lambda d: d.rounded_rectangle([x0, y0, x1, y1], radius, fill=255), blur)
    return mask(lambda d: d.rectangle([x0, y0, x1, y1], fill=255), blur)


def m_poly(pts, blur=1.0):
    return mask(lambda d: d.polygon(pts, fill=255), blur)


def put(canvas, m, color):
    """Alpha-composite a flat or per-pixel colour through mask m."""
    a = m if m.ndim == 3 else m[..., None]
    return canvas * (1.0 - a) + color * a


def glow(canvas, m, color, strength, radius):
    g = blurf(m, radius) * strength
    return canvas + g[..., None] * color


def form(m, r):
    """Form-shadow term: 1 deep inside the shape, falling off at the rim."""
    return blurf(m, r)


_lin = np.linspace(0.0, 1.0, S, dtype=np.float32)
GX = np.broadcast_to(_lin, (S, S))              # 0 at left, 1 at right
GY = np.broadcast_to(_lin[:, None], (S, S))     # 0 at top, 1 at bottom


def ramp(x0, x1, y0, y1):
    """Linear 0..1 gradient running from (x0,y0) to (x1,y1) in pixels."""
    dx, dy = (x1 - x0) / S, (y1 - y0) / S
    n = dx * dx + dy * dy
    if n == 0:
        return np.zeros((S, S), np.float32)
    t = ((GX - x0 / S) * dx + (GY - y0 / S) * dy) / n
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def mix(c0, c1, t):
    t = t[..., None] if (hasattr(t, "ndim") and t.ndim == 2) else t
    return c0 * (1.0 - t) + c1 * t


def noise(scale, blur):
    """Smooth value noise in 0..1."""
    n = max(2, int(S / scale))
    small = (RNG.random((n, n)) * 255.0).astype(np.uint8)
    im = Image.fromarray(small, "L").resize((S, S), Image.BICUBIC)
    return blurf(m2a(im), blur)


def taper(pts, widths, blur=1.2, steps=90):
    """Tapered smooth stroke: a chain of circles along an interpolated path."""
    im = _L()
    d = ImageDraw.Draw(im)
    pts = [(float(x), float(y)) for x, y in pts]
    n = len(pts) - 1
    for i in range(steps + 1):
        u = i / steps * n
        k = min(int(u), n - 1)
        f = u - k
        # Catmull-Rom-ish smoothing between the two neighbouring segments
        p0 = pts[max(k - 1, 0)]
        p1, p2 = pts[k], pts[k + 1]
        p3 = pts[min(k + 2, n)]
        f2, f3 = f * f, f * f * f
        x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * f +
                   (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * f2 +
                   (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * f3)
        y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * f +
                   (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * f2 +
                   (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * f3)
        wu = i / steps * (len(widths) - 1)
        wk = min(int(wu), len(widths) - 2)
        wf = wu - wk
        w = widths[wk] * (1 - wf) + widths[wk + 1] * wf
        d.ellipse([x - w, y - w, x + w, y + w], fill=255)
    return blurf(m2a(im), blur)


# --------------------------------------------------------------------------
# a minimal stroke font, so the nametag reads instead of smearing
# --------------------------------------------------------------------------

def _arc(a0, a1, n=20):
    return [(0.5 + 0.5 * math.cos(math.radians(a)), 0.5 + 0.5 * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


GLYPHS = {
    "A": [[(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)], [(0.17, 0.6), (0.83, 0.6)]],
    "C": [_arc(52, 308)],
    "E": [[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)], [(0.0, 0.5), (0.74, 0.5)]],
    "H": [[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (1.0, 1.0)], [(0.0, 0.52), (1.0, 0.52)]],
    "I": [[(0.5, 0.0), (0.5, 1.0)], [(0.14, 0.0), (0.86, 0.0)], [(0.14, 1.0), (0.86, 1.0)]],
    "K": [[(0.0, 0.0), (0.0, 1.0)], [(0.95, 0.0), (0.05, 0.55)], [(0.3, 0.42), (1.0, 1.0)]],
    "M": [[(0.0, 1.0), (0.07, 0.0), (0.5, 0.62), (0.93, 0.0), (1.0, 1.0)]],
    "N": [[(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 0.0)]],
    "O": [_arc(0, 360, 28)],
    "P": [[(0.0, 1.0), (0.0, 0.0), (0.62, 0.0)], _arc(-78, 78, 12)],
    "R": [[(0.0, 1.0), (0.0, 0.0), (0.62, 0.0)], _arc(-78, 78, 12), [(0.34, 0.52), (1.0, 1.0)]],
    "S": [_arc(40, 250, 16), [(0.02, 0.5), (0.5, 0.5)]],
    "T": [[(0.0, 0.0), (1.0, 0.0)], [(0.5, 0.0), (0.5, 1.0)]],
    "Y": [[(0.0, 0.0), (0.5, 0.5)], [(1.0, 0.0), (0.5, 0.5)], [(0.5, 0.5), (0.5, 1.0)]],
}


def stroke_text(d, text, x, y, h, w, lw, fill, tracking=0.34):
    """Draw text with the stroke font.  (x, y) is the top-left of the first glyph."""
    cx = x
    for ch in text.upper():
        if ch == " ":
            cx += w * 0.7
            continue
        for poly in GLYPHS.get(ch, []):
            pts = [(cx + px * w, y + py * h) for px, py in poly]
            if len(pts) > 1:
                d.line(pts, fill=fill, width=lw, joint="curve")
        cx += w * (1.0 + tracking)
    return cx


def text_mask(text, x, y, h, w, lw, blur=0.8, tracking=0.34):
    return mask(lambda d: stroke_text(d, text, x, y, h, w, lw, 255, tracking), blur)


# --------------------------------------------------------------------------
# palette
# --------------------------------------------------------------------------

NIGHT_HI = C("#2b3b52")
NIGHT_LO = C("#121a28")
COOL = C("#8fd8ea")
COOL_HOT = C("#dffaff")
FLUO = C("#eaf6ef")
WARM = C("#ffc27a")
WARM_HOT = C("#fff0cf")

FUR = C("#d79b5f")
FUR_LIT = C("#f6cd92")
FUR_DK = C("#8d5a34")
FUR_DEEP = C("#5d3a23")
STRIPE = C("#a96a3a")
CREAM = C("#f7e6c8")
CREAM_DK = C("#cfb28c")
APRON = C("#1d4f5f")
APRON_LIT = C("#2e7085")
APRON_DK = C("#10323e")
TAG = C("#f3e7cd")
INK = C("#23323a")
NOSE = C("#c87f72")


# --------------------------------------------------------------------------
# background: the store, painted sharp then defocused
# --------------------------------------------------------------------------

def paint_background():
    bg = np.empty((S, S, 3), np.float32)
    bg[:] = mix(NIGHT_HI, NIGHT_LO, np.clip(GY * 1.25, 0, 1))

    # --- ceiling plane + fluorescent troughs -------------------------------
    ceil = m_rect(0, 0, S, 430, blur=2)
    bg = put(bg, ceil, mix(C("#1b2636"), C("#2d3b4d"), ramp(0, 0, 0, 430)))
    for x0, x1 in ((150, 880), (1120, 1900)):
        panel = m_rect(x0, 92, x1, 176, blur=3, radius=26)
        bg = put(bg, panel * 0.96, FLUO * 1.12)
        bg = glow(bg, panel, FLUO, 0.55, 90)
        bg = glow(bg, panel, FLUO, 0.30, 220)
        # light spill cone on the back wall
        cone = m_poly([(x0 - 60, 176), (x1 + 60, 176), (x1 + 240, 640), (x0 - 240, 640)], blur=90)
        bg = glow(bg, cone * 0.5, FLUO, 0.12, 140)

    # --- back wall tiles ---------------------------------------------------
    wall = m_rect(0, 420, S, 1420, blur=2)
    bg = put(bg, wall, mix(C("#32404f"), C("#1a2330"), ramp(0, 420, 0, 1420)))
    for gy in range(430, 1420, 120):
        bg = put(bg, m_rect(0, gy, S, gy + 3, blur=2) * 0.25, C("#44525f"))

    # --- rainy front window, left ------------------------------------------
    glass = m_rect(28, 330, 392, 1340, blur=1.5)
    night = mix(C("#0a1424"), C("#060c16"), ramp(0, 330, 0, 1340))
    bg = put(bg, glass, night)
    # distant street lamp + a wet pavement smear
    lamp = m_ellipse(130, 620, 34, 34, blur=8)
    bg = put(bg, lamp * glass, C("#ffd79a"))
    bg = glow(bg, lamp * glass, WARM, 0.85, 110)
    bg = glow(bg, m_ellipse(130, 1180, 90, 26, blur=24) * glass, WARM, 0.32, 70)
    sign = m_rect(248, 700, 352, 744, blur=6, radius=14)
    bg = put(bg, sign * glass, C("#ff8fb0"))
    bg = glow(bg, sign * glass, C("#ff6f9c"), 0.6, 95)
    # far building edge
    bg = put(bg, m_poly([(28, 980), (170, 980), (170, 1340), (28, 1340)], blur=10) * glass * 0.5,
             C("#101b2c"))
    # rain streaks
    rain = _L()
    rd = ImageDraw.Draw(rain)
    for _ in range(260):
        x = RNG.uniform(20, 400)
        y = RNG.uniform(320, 1340)
        ln = RNG.uniform(40, 130)
        rd.line([(x, y), (x - ln * 0.26, y + ln)], fill=int(RNG.uniform(70, 170)), width=3)
    bg = put(bg, blurf(m2a(rain), 2.0) * glass * 0.55, C("#b9d8ef"))
    # window frame
    frame = (m_rect(0, 300, 420, 1360, blur=1.5) - m_rect(28, 330, 392, 1340, blur=1.5))
    bg = put(bg, np.clip(frame, 0, 1), C("#222c38"))
    bg = put(bg, m_rect(196, 330, 212, 1340, blur=1.5), C("#222c38"))
    bg = put(bg, m_rect(28, 326, 392, 340, blur=2) * 0.7, C("#3a4652"))

    # --- beverage coolers, centre-left -------------------------------------
    cab = m_rect(406, 430, 1258, 1360, blur=1.5)
    bg = put(bg, cab, C("#1d2731"))
    for i, (x0, x1) in enumerate(((426, 824), (840, 1238))):
        inner = m_rect(x0, 462, x1, 1336, blur=1.5)
        bg = put(bg, inner, mix(C("#123040"), C("#0d2430"), ramp(0, 462, 0, 1336)))
        for j in range(4):
            sy = 540 + j * 198
            # lit shelf lip
            lip = m_rect(x0 + 10, sy, x1 - 10, sy + 14, blur=2)
            bg = put(bg, lip, COOL_HOT)
            bg = glow(bg, lip, COOL, 0.75, 46)
            bg = glow(bg, lip, COOL, 0.28, 150)
            # bottles standing on the shelf below the lip
            cols = (C("#7fe3c6"), C("#9ed9ff"), C("#ffd98a"), C("#ff9aa8"), C("#c6b6ff"))
            bw = (x1 - x0 - 40) / 7.0
            for k in range(7):
                bx = x0 + 22 + k * bw
                col = cols[(i * 13 + j * 7 + k) % len(cols)]
                body = m_rect(bx + 4, sy + 24, bx + bw - 6, sy + 168, blur=1.5, radius=14)
                bg = put(bg, body * 0.92, col * 0.75)
                bg = put(bg, m_rect(bx + 10, sy + 30, bx + 22, sy + 160, blur=3) * 0.5, col * 1.25)
                neck = m_rect(bx + bw * 0.34, sy + 8, bx + bw * 0.62, sy + 30, blur=1.5, radius=6)
                bg = put(bg, neck * 0.8, col * 0.55)
        # glass sheen + door edge
        bg = put(bg, m_poly([(x0 + 40, 462), (x0 + 150, 462), (x1 - 60, 1336), (x1 - 170, 1336)],
                            blur=26) * 0.10, COOL_HOT)
        bg = put(bg, m_rect(x0 - 8, 462, x0 + 6, 1336, blur=1.5) * 0.8, C("#2d3a45"))
        bg = put(bg, m_rect(x1 - 6, 462, x1 + 8, 1336, blur=1.5) * 0.8, C("#2d3a45"))
        bg = put(bg, m_rect(x1 - 44, 640, x1 - 28, 1120, blur=2, radius=8) * 0.85, C("#8c9aa6"))

    # --- snack / instant-noodle shelving, right ----------------------------
    bg = put(bg, m_rect(1258, 470, S, 1360, blur=1.5), C("#2a2b33"))
    for j in range(4):
        sy = 540 + j * 200
        bg = put(bg, m_rect(1270, sy + 172, S, sy + 196, blur=1.5), C("#3d3e48"))
        bg = glow(bg, m_rect(1270, sy + 172, S, sy + 180, blur=2), WARM, 0.14, 50)
        cols = (C("#e8584c"), C("#f2a53c"), C("#efe0c0"), C("#d8453f"), C("#7fb2e8"), C("#f0c34a"))
        n = 7
        cw = (S - 1282) / n
        for k in range(n):
            bx = 1282 + k * cw
            col = cols[(j * 5 + k) % len(cols)]
            cup = m_poly([(bx + 10, sy + 44), (bx + cw - 14, sy + 44),
                          (bx + cw - 24, sy + 170), (bx + 20, sy + 170)], blur=1.5)
            bg = put(bg, cup * 0.95, col * 0.72)
            bg = put(bg, m_rect(bx + 14, sy + 76, bx + cw - 18, sy + 120, blur=2) * 0.8,
                     C("#f4ead6") * 0.8)
            bg = put(bg, m_rect(bx + 6, sy + 34, bx + cw - 10, sy + 50, blur=1.5) * 0.9,
                     col * 1.05)
            bg = put(bg, m_rect(bx + 16, sy + 50, bx + 26, sy + 166, blur=4) * 0.35, col * 1.5)

    # --- wall clock, reading 3:00 ------------------------------------------
    ccx, ccy, cr = 1716, 318, 96
    bg = put(bg, m_ellipse(ccx, ccy + 10, cr + 14, cr + 14, blur=14) * 0.4, C("#0d141d"))
    bg = put(bg, m_ellipse(ccx, ccy, cr, cr, blur=1.5), C("#2c3540"))
    bg = put(bg, m_ellipse(ccx, ccy, cr - 14, cr - 14, blur=1.5), C("#e9e4d6"))
    tick = _L()
    td = ImageDraw.Draw(tick)
    for a in range(0, 360, 30):
        r0, r1 = cr - 30, cr - 18
        td.line([(ccx + r0 * math.cos(math.radians(a)), ccy + r0 * math.sin(math.radians(a))),
                 (ccx + r1 * math.cos(math.radians(a)), ccy + r1 * math.sin(math.radians(a)))],
                fill=255, width=6)
    bg = put(bg, blurf(m2a(tick), 1.0) * 0.7, C("#6c7280"))
    hands = _L()
    hd = ImageDraw.Draw(hands)
    hd.line([(ccx, ccy), (ccx, ccy - cr + 34)], fill=255, width=10)          # minute -> 12
    hd.line([(ccx, ccy), (ccx + cr - 46, ccy)], fill=255, width=12)          # hour   -> 3
    bg = put(bg, blurf(m2a(hands), 1.0), C("#1e2630"))
    bg = put(bg, m_ellipse(ccx, ccy, 9, 9, blur=1.0), C("#1e2630"))

    # defocus: the store is scenery, the cat is the subject
    bg = blurf(bg, 5.0)
    bg = bg * (0.93 + 0.07 * np.clip(1.4 - GY * 1.1, 0, 1)[..., None])
    return bg


# --------------------------------------------------------------------------
# the cat
# --------------------------------------------------------------------------

HX, HY = 980.0, 700.0        # head centre
HRX, HRY = 240.0, 218.0


def fur_shade(m, light_dir=(-1.0, 0.6), occ=46):
    """Shade a fur mask: warm key from the till, cool rim from the coolers."""
    f = form(m, occ)
    lit = ramp(HX + 420, HX - 420, HY + 520, HY - 300)   # warm from lower-right
    col = mix(FUR_DK, FUR, np.clip(f * 1.6, 0, 1))
    col = mix(col, FUR_LIT, np.clip((lit - 0.30) * 1.15, 0, 1) * np.clip(f * 1.35, 0, 1) * 0.82)
    col = mix(col, FUR_DEEP, np.clip(1.0 - f * 2.1, 0, 1) * 0.60)
    return col


def paint_cat(canvas):
    # ---- contact shadow on the backdrop -----------------------------------
    body_block = np.clip(m_ellipse(HX, 1290, 330, 430, blur=18) +
                         m_ellipse(HX, HY, HRX + 20, HRY + 20, blur=18), 0, 1)
    canvas = put(canvas, blurf(body_block, 55) * 0.42, C("#0b1119"))

    # ---- tail, curling up against the cooler glow -------------------------
    tail = taper([(760, 1320), (640, 1210), (566, 1066), (640, 972), (712, 1004)],
                 [46, 40, 32, 24, 14], blur=1.4)
    canvas = put(canvas, tail, fur_shade(tail, occ=26))
    for i in range(4):
        ty = 1240 - i * 70
        band = m_ellipse(660 - i * 24, ty, 44, 20, blur=7) * tail
        canvas = put(canvas, band * 0.55, STRIPE * 0.78)
    canvas = glow(canvas, tail, COOL, 0.10, 22)

    # ---- torso -------------------------------------------------------------
    torso = np.clip(m_ellipse(HX, 1300, 322, 420, blur=1.4) +
                    m_ellipse(HX, 1150, 252, 300, blur=1.4), 0, 1)
    canvas = put(canvas, torso, fur_shade(torso, occ=70))

    # chest ruff above the apron
    ruff = m_ellipse(HX, 1000, 190, 120, blur=1.4) * torso
    canvas = put(canvas, ruff * 0.9, mix(CREAM_DK, CREAM, form(ruff, 36)))
    tufts = _L()
    tf = ImageDraw.Draw(tufts)
    for i in range(16):
        a = -math.pi * 0.5 + (i / 15.0 - 0.5) * 2.1
        r0 = 118
        x0 = HX + math.cos(a) * 180
        y0 = 1000 + math.sin(a) * r0
        tf.line([(x0, y0), (x0 + math.cos(a) * 34, y0 + math.sin(a) * 30)],
                fill=180, width=9)
    canvas = put(canvas, blurf(m2a(tufts), 2.5) * ruff * 0.5, CREAM)

    # ---- apron -------------------------------------------------------------
    bib = mask(lambda d: d.rounded_rectangle([812, 1004, 1152, 1420], 46, fill=255), 1.4) * torso
    acol = mix(APRON_DK, APRON, np.clip(form(bib, 46) * 1.6, 0, 1))
    acol = mix(acol, APRON_LIT, np.clip((ramp(1180, 820, 1400, 1000) - 0.3) * 1.2, 0, 1) * 0.5)
    canvas = put(canvas, bib, acol)
    # folds
    for fx, fw in ((880, 16), (1010, 12), (1104, 14)):
        fold = m_rect(fx, 1040, fx + fw, 1420, blur=9) * bib
        canvas = put(canvas, fold * 0.35, APRON_DK)
    canvas = put(canvas, m_rect(812, 1004, 1152, 1026, blur=4) * bib * 0.6, APRON_LIT)
    # shoulder straps
    for sx, ex in ((846, 764), (1118, 1196)):
        strap = taper([(sx, 1020), ((sx + ex) / 2, 950), (ex, 902)], [26, 22, 18], blur=1.4)
        canvas = put(canvas, strap * torso, APRON * 0.9)
    # nametag
    tag = mask(lambda d: d.rounded_rectangle([874, 1120, 1104, 1196], 14, fill=255), 1.2)
    canvas = put(canvas, blurf(tag, 10) * 0.35, C("#07141a"))
    canvas = put(canvas, tag, mix(TAG * 0.86, TAG, form(tag, 8)))
    canvas = put(canvas, mask(lambda d: d.rounded_rectangle([874, 1120, 1104, 1196], 14,
                                                            outline=255, width=5), 1.0) * 0.5, INK)
    canvas = put(canvas, text_mask("MOCHI", 898, 1140, 36, 25, 6, blur=0.7, tracking=0.44), INK)

    # ---- head --------------------------------------------------------------
    ears = _L()
    ed = ImageDraw.Draw(ears)
    ed.polygon([(800, 580), (752, 404), (946, 504)], fill=255)        # left, drooping
    ed.polygon([(1160, 580), (1208, 404), (1014, 504)], fill=255)     # right
    ears_m = blurf(m2a(ears), 1.6)
    head = np.clip(m_ellipse(HX, HY, HRX, HRY, blur=1.4) +
                   m_ellipse(846, 792, 118, 96, blur=1.4) +
                   m_ellipse(1114, 792, 118, 96, blur=1.4), 0, 1)
    headfull = np.clip(head + ears_m, 0, 1)
    canvas = put(canvas, headfull, fur_shade(headfull, occ=52))

    # inner ears
    for pts in ([(812, 566), (772, 442), (912, 514)], [(1148, 566), (1188, 442), (1048, 514)]):
        ie = m_poly(pts, blur=5)
        canvas = put(canvas, ie * 0.85, mix(C("#7b4435"), NOSE, form(ie, 16)))

    # tabby forehead stripes
    stripes = _L()
    sd = ImageDraw.Draw(stripes)
    for dx, h in ((-82, 150), (0, 176), (82, 150)):
        sd.polygon([(HX + dx - 20, 500), (HX + dx + 20, 500),
                    (HX + dx + 12, 500 + h), (HX + dx - 12, 500 + h)], fill=255)
    sd.polygon([(HX - 180, 560), (HX - 130, 548), (HX - 118, 626), (HX - 168, 638)], fill=255)
    sd.polygon([(HX + 180, 560), (HX + 130, 548), (HX + 118, 626), (HX + 168, 638)], fill=255)
    canvas = put(canvas, blurf(m2a(stripes), 9) * head * 0.55, STRIPE * 0.8)

    # cheek stripes
    cs = _L()
    cd = ImageDraw.Draw(cs)
    for sgn in (-1, 1):
        for i in range(3):
            y = 690 + i * 56
            cd.line([(HX + sgn * (168 + i * 6), y), (HX + sgn * (238 - i * 10), y - 14)],
                    fill=255, width=16)
    canvas = put(canvas, blurf(m2a(cs), 7) * head * 0.42, STRIPE * 0.78)

    # ---- muzzle ------------------------------------------------------------
    muz = np.clip(m_ellipse(HX - 52, 846, 74, 56, blur=1.4) +
                  m_ellipse(HX + 52, 846, 74, 56, blur=1.4), 0, 1) * head
    canvas = put(canvas, muz * 0.95, mix(CREAM_DK, CREAM, form(muz, 22)))
    nose = m_poly([(HX - 30, 786), (HX + 30, 786), (HX, 822)], blur=2.2)
    canvas = put(canvas, nose, mix(C("#8e4f46"), NOSE, form(nose, 8)))
    mouth = _L()
    md = ImageDraw.Draw(mouth)
    md.line([(HX, 822), (HX, 846)], fill=255, width=8)
    md.arc([HX - 66, 818, HX + 2, 884], 300, 20, fill=255, width=9)
    md.arc([HX - 2, 818, HX + 66, 884], 160, 240, fill=255, width=9)
    canvas = put(canvas, blurf(m2a(mouth), 1.4) * 0.85, C("#6a3f2c"))

    # whiskers
    wh = _L()
    wd = ImageDraw.Draw(wh)
    for sgn in (-1, 1):
        for i, (dy, drop) in enumerate(((-12, 34), (10, 52), (32, 74))):
            wd.line([(HX + sgn * 104, 836 + dy),
                     (HX + sgn * 230, 824 + dy + drop * 0.3),
                     (HX + sgn * 340, 836 + dy + drop)], fill=190, width=5, joint="curve")
    canvas = put(canvas, blurf(m2a(wh), 1.6) * 0.55, C("#f3e6d2"))

    # ---- eyes: the whole joke ---------------------------------------------
    for sgn in (-1, 1):
        ex = HX + sgn * 120
        ey = 690.0
        socket = m_ellipse(ex, ey + 6, 96, 74, blur=12)
        canvas = put(canvas, socket * head * 0.32, FUR_DEEP)

        eye = m_ellipse(ex, ey, 76, 56, blur=1.2)
        canvas = put(canvas, eye, mix(C("#4a2d1c"), C("#6b4526"), form(eye, 14)))
        iris = m_ellipse(ex, ey + 2, 52, 52, blur=1.2) * eye
        icol = mix(C("#9a7418"), C("#ffd24a"), np.clip(form(iris, 16) * 1.6, 0, 1))
        icol = mix(icol, C("#c4ea62"), np.clip(ramp(ex + 52, ex - 52, ey + 52, ey - 52), 0, 1) * 0.40)
        canvas = put(canvas, iris, icol)
        canvas = glow(canvas, iris, C("#ffcf4a"), 0.14, 20)
        canvas = put(canvas, m_ellipse(ex, ey + 4, 25, 30, blur=1.4) * eye, C("#120d08"))
        # catchlights -- the fluorescent tubes reflected
        canvas = put(canvas, m_ellipse(ex - 20, ey - 18, 16, 14, blur=1.2) * eye * 0.98, C("#ffffff"))
        canvas = put(canvas, m_ellipse(ex + 24, ey + 22, 9, 7, blur=1.2) * eye * 0.65, COOL_HOT)

        # heavy upper lid -- the deadpan, lifted just enough to show the amber
        lid = m_ellipse(ex, ey - 68, 92, 58, blur=1.6)
        lidcol = fur_shade(np.clip(lid, 0, 1), occ=30) * 0.9
        canvas = put(canvas, lid * eye_clip(eye), lidcol)
        crease = mask(lambda d, ex=ex, ey=ey: d.arc([ex - 92, ey - 122, ex + 92, ey - 6],
                                                    8, 172, fill=255, width=9), 2.0)
        canvas = put(canvas, crease * 0.45, FUR_DEEP)
        # under-eye bag
        bag = mask(lambda d, ex=ex, ey=ey: d.arc([ex - 78, ey + 4, ex + 78, ey + 104],
                                                 195, 345, fill=255, width=10), 3.0)
        canvas = put(canvas, bag * head * 0.40, C("#6d4a52"))
        canvas = put(canvas, mask(lambda d, ex=ex, ey=ey: d.arc([ex - 72, ey + 18, ex + 72, ey + 112],
                                                                200, 340, fill=255, width=7),
                                  3.0) * head * 0.22, CREAM)
        # flat brow
        brow = mask(lambda d, ex=ex, sgn=sgn: d.line(
            [(ex - sgn * 86, 572), (ex + sgn * 72, 586)], fill=255, width=14), 5.0)
        canvas = put(canvas, brow * head * 0.3, FUR_DEEP)
    return canvas


def eye_clip(eye):
    """Lids only paint inside the eye opening plus a hair of lash above it."""
    return np.clip(blurf(eye, 6) * 1.6, 0, 1)


# --------------------------------------------------------------------------
# counter, till, props, paws
# --------------------------------------------------------------------------

def paint_counter(canvas):
    top = m_rect(0, 1330, S, 1582, blur=1.4)
    base = mix(C("#4a4038"), C("#8b7664"), ramp(0, 1330, 0, 1582))
    base = mix(base, COOL * 0.8, np.clip((1.0 - ramp(200, 980, 0, 0)) * 0.5, 0, 1))
    base = mix(base, WARM, np.clip(ramp(1180, 1800, 0, 0) * 0.45, 0, 1))
    canvas = put(canvas, top, base)
    # grain in the laminate
    canvas = put(canvas, top * 0.12, (noise(26, 2.0)[..., None] * C("#d8c4a8")))
    # specular sheen running along the surface
    canvas = put(canvas, m_rect(0, 1352, S, 1404, blur=26) * 0.18, WARM_HOT)
    # bullnose front edge
    canvas = put(canvas, m_rect(0, 1562, S, 1600, blur=2), C("#9d8674"))
    canvas = put(canvas, m_rect(0, 1562, S, 1576, blur=2) * 0.8, WARM_HOT * 0.9)
    # front panel
    front = m_rect(0, 1596, S, S, blur=1.4)
    canvas = put(canvas, front, mix(C("#2a2630"), C("#17141c"), ramp(0, 1596, 0, S)))
    # lit impulse-buy case
    case = m_rect(250, 1672, 1010, 1902, blur=1.6, radius=10)
    canvas = put(canvas, case, C("#120f16"))
    for j in range(2):
        sy = 1700 + j * 108
        canvas = put(canvas, m_rect(266, sy + 74, 994, sy + 84, blur=2), WARM_HOT * 0.9)
        canvas = glow(canvas, m_rect(266, sy + 74, 994, sy + 84, blur=2), WARM, 0.30, 40)
        cols = (C("#e0566a"), C("#f0b650"), C("#7fc3a8"), C("#e9e2cf"), C("#b98fd0"))
        for k in range(9):
            bx = 274 + k * 80
            bar = m_rect(bx, sy + 16, bx + 62, sy + 72, blur=2, radius=6)
            canvas = put(canvas, bar * 0.8, cols[(j * 4 + k) % len(cols)] * 0.8)
    canvas = put(canvas, mask(lambda d: d.rounded_rectangle([250, 1672, 1010, 1902], 10,
                                                            outline=255, width=6), 1.4) * 0.6,
                 C("#3c3744"))
    canvas = glow(canvas, case, WARM, 0.10, 120)
    return canvas


def paint_props(canvas):
    # ---- barcode scanner plate, centre-right ------------------------------
    plate = m_poly([(1152, 1390), (1420, 1390), (1452, 1500), (1120, 1500)], blur=1.6)
    canvas = put(canvas, plate, C("#20242c"))
    win = m_poly([(1172, 1404), (1402, 1404), (1428, 1486), (1146, 1486)], blur=1.6)
    canvas = put(canvas, win, C("#39121a"))
    for i in range(5):
        ly = 1416 + i * 15
        canvas = put(canvas, m_rect(1176 + i * 3, ly, 1398 - i * 3, ly + 5, blur=1.6) * 0.9,
                     C("#ff4a52"))
    canvas = glow(canvas, win, C("#ff3b46"), 0.55, 46)
    canvas = glow(canvas, win, C("#ff5a4a"), 0.22, 150)

    # ---- the till ----------------------------------------------------------
    body = mask(lambda d: d.polygon([(1512, 1232), (1900, 1232), (1946, 1486), (1480, 1486)],
                                    fill=255), 1.6)
    canvas = put(canvas, body, mix(C("#39414c"), C("#20262e"), ramp(0, 1232, 0, 1486)))
    canvas = put(canvas, m_rect(1480, 1232, 1946, 1248, blur=3) * body * 0.7, C("#5c6672"))
    # keypad
    for r in range(3):
        for c in range(4):
            k = m_rect(1546 + c * 72, 1300 + r * 50, 1546 + c * 72 + 54, 1300 + r * 50 + 36,
                       blur=1.6, radius=8)
            canvas = put(canvas, k * body * 0.9, C("#59636f"))
            canvas = put(canvas, m_rect(1546 + c * 72, 1300 + r * 50, 1546 + c * 72 + 54,
                                        1300 + r * 50 + 14, blur=2) * body * 0.5, C("#7d8794"))
    # screen on a post, tilted toward the cat
    scr = m_poly([(1560, 1012), (1904, 1044), (1890, 1232), (1548, 1210)], blur=1.6)
    canvas = put(canvas, scr, C("#161c22"))
    inner = m_poly([(1584, 1036), (1880, 1066), (1868, 1208), (1572, 1186)], blur=1.6)
    canvas = put(canvas, inner, mix(C("#1d6a63"), C("#36b39a"), ramp(0, 1036, 0, 1208)))
    for i in range(5):
        canvas = put(canvas, m_rect(1606, 1070 + i * 26, 1606 + int(180 - i * 22),
                                    1070 + i * 26 + 10, blur=1.6) * inner * 0.85, C("#d8fff2"))
    canvas = put(canvas, m_rect(1760, 1150, 1856, 1186, blur=1.6) * inner * 0.9, C("#eafff8"))
    canvas = glow(canvas, inner, C("#4fe3c4"), 0.26, 60)
    canvas = glow(canvas, inner, C("#4fe3c4"), 0.10, 200)
    canvas = put(canvas, m_rect(1690, 1210, 1740, 1240, blur=2) * 0.8, C("#2a313a"))
    # receipt curling out
    rec = taper([(1600, 1240), (1572, 1320), (1540, 1392), (1498, 1430)],
                [26, 24, 21, 16], blur=1.4)
    canvas = put(canvas, rec, mix(C("#cfc8b8"), C("#f6f1e4"), form(rec, 12)))

    # ---- coffee, still steaming -------------------------------------------
    # a pale paper cup with a kraft-brown sleeve reads as "coffee" at a glance
    cup = m_poly([(566, 1300), (716, 1300), (700, 1512), (582, 1512)], blur=1.6)
    cbody = mix(C("#d9ccba"), C("#fbf4e6"), np.clip(form(cup, 18) * 1.5, 0, 1))
    cbody = mix(cbody, WARM_HOT, np.clip(ramp(730, 560, 0, 0), 0, 1) * 0.30)
    canvas = put(canvas, cup, cbody)
    # soft core shadow on the left of the cup for roundness
    canvas = put(canvas, m_rect(566, 1300, 606, 1512, blur=16) * cup * 0.30, C("#9c8a72"))
    # kraft sleeve
    sleeve = m_poly([(572, 1372), (710, 1372), (702, 1456), (580, 1456)], blur=1.6)
    scol = mix(C("#9a6a3c"), C("#c79256"), np.clip(form(sleeve, 12) * 1.4, 0, 1))
    canvas = put(canvas, sleeve * cup, scol)
    canvas = put(canvas, m_rect(572, 1372, 710, 1382, blur=2) * sleeve * 0.6, C("#e6c08a"))
    # domed lid
    lid = mask(lambda d: d.rounded_rectangle([550, 1270, 732, 1314], 18, fill=255), 1.6)
    canvas = put(canvas, lid, mix(C("#5a4a3e"), C("#9a8676"), np.clip(form(lid, 10) * 1.5, 0, 1)))
    canvas = put(canvas, m_rect(550, 1270, 732, 1284, blur=2) * lid * 0.75, C("#c3b2a2"))
    canvas = put(canvas, m_ellipse(641, 1292, 20, 8, blur=3) * lid * 0.7, C("#3b2f26"))
    # contact shadow on the counter
    canvas = put(canvas, blurf(m_ellipse(641, 1520, 96, 22, blur=6), 14) * 0.34, C("#241c18"))

    # ---- one snack waiting to be scanned (onigiri) ------------------------
    oni = m_poly([(968, 1402), (1072, 1402), (1096, 1540), (944, 1540)], blur=1.6)
    canvas = put(canvas, oni, mix(C("#cfc4ad"), C("#f8f3e6"), np.clip(form(oni, 16) * 1.5, 0, 1)))
    nori = m_rect(952, 1468, 1092, 1540, blur=1.6)
    canvas = put(canvas, nori * oni, mix(C("#1b2a26"), C("#31453c"), form(nori * oni, 10)))
    canvas = put(canvas, m_rect(994, 1476, 1012, 1540, blur=1.6) * oni * 0.7, C("#d8453f"))
    canvas = put(canvas, blurf(m_ellipse(1018, 1548, 86, 18, blur=6), 12) * 0.3, C("#241c18"))
    return canvas


def paint_paws(canvas):
    # right forearm: paw planted flat on the scanner glass
    arm_r = taper([(1180, 1230), (1252, 1330), (1292, 1402)], [86, 72, 58], blur=1.4)
    canvas = put(canvas, arm_r, fur_shade(arm_r, occ=34))
    paw_r = np.clip(m_ellipse(1296, 1420, 104, 58, blur=1.4) +
                    m_ellipse(1240, 1412, 56, 44, blur=1.4), 0, 1)
    pcol = fur_shade(paw_r, occ=26)
    pcol = mix(pcol, C("#ff6a5c"), np.clip(ramp(1420, 1240, 1480, 1380), 0, 1) * 0.28)
    canvas = put(canvas, paw_r, pcol)
    toes = _L()
    tdz = ImageDraw.Draw(toes)
    for i in range(3):
        tdz.line([(1252 + i * 46, 1398), (1248 + i * 46, 1458)], fill=255, width=7)
    canvas = put(canvas, blurf(m2a(toes), 2.2) * paw_r * 0.45, FUR_DK)
    canvas = glow(canvas, paw_r, C("#ff4a44"), 0.10, 40)

    # left forearm resting beside the coffee
    arm_l = taper([(790, 1240), (742, 1336), (742, 1404)], [84, 70, 58], blur=1.4)
    canvas = put(canvas, arm_l, fur_shade(arm_l, occ=34))
    paw_l = np.clip(m_ellipse(748, 1424, 100, 56, blur=1.4) +
                    m_ellipse(806, 1414, 54, 42, blur=1.4), 0, 1)
    canvas = put(canvas, paw_l, fur_shade(paw_l, occ=26))
    toes2 = _L()
    td2 = ImageDraw.Draw(toes2)
    for i in range(3):
        td2.line([(702 + i * 44, 1402), (700 + i * 44, 1460)], fill=255, width=7)
    canvas = put(canvas, blurf(m2a(toes2), 2.2) * paw_l * 0.45, FUR_DK)

    # soft contact shadows where the paws meet the laminate
    for cx in (1300, 756):
        canvas = put(canvas, blurf(m_ellipse(cx, 1470, 118, 26, blur=8), 16) * 0.28, C("#1a1118"))
    return canvas


def paint_steam(canvas):
    st = _L()
    sd = ImageDraw.Draw(st)
    for i in range(3):
        x0 = 602 + i * 36
        pts = [(x0, 1268)]
        x, y = x0, 1268
        for k in range(9):
            x += math.sin(k * 0.9 + i * 1.7) * 26
            y -= 36
            pts.append((x, y))
        sd.line(pts, fill=int(150 - i * 22), width=17, joint="curve")
    s = blurf(m2a(st), 14)
    fade = np.clip((GY * S - 950) / 310.0, 0, 1)
    canvas = put(canvas, s * fade * 0.85, C("#fff3e0"))
    return canvas


# --------------------------------------------------------------------------
# grade
# --------------------------------------------------------------------------

def finish(canvas):
    # light wrap: cool spill from the cooler bank, warm spill from the till
    canvas = glow(canvas, m_rect(406, 430, 1258, 1360, blur=20) * 0.25, COOL, 0.05, 260)

    # bloom
    lum = canvas.max(-1)
    bright = np.clip((lum - 0.70) / 0.30, 0, 1)[..., None] * canvas
    canvas = 1.0 - (1.0 - np.clip(canvas, 0, 1)) * (1.0 - np.clip(blurf(bright, 30) * 0.42, 0, 1))
    canvas = 1.0 - (1.0 - canvas) * (1.0 - np.clip(blurf(bright, 9) * 0.26, 0, 1))

    # vignette
    r = np.sqrt((GX - 0.5) ** 2 + (GY - 0.52) ** 2)
    canvas = canvas * (1.0 - np.clip((r - 0.34) / 0.52, 0, 1)[..., None] * 0.46)

    # split tone: cool shadows, warm highlights
    l = canvas.mean(-1, keepdims=True)
    canvas = canvas + (1.0 - l) * np.array([-0.012, 0.004, 0.036], np.float32) * 0.9
    canvas = canvas + l * np.array([0.030, 0.010, -0.018], np.float32) * 0.7

    # painterly tooth + a whisper of grain (kept low so the PNG stays < 1 MiB)
    canvas = canvas * (0.975 + 0.045 * noise(11, 1.6)[..., None])
    canvas = canvas + (RNG.random((S, S, 1)).astype(np.float32) - 0.5) * 0.009

    # gentle filmic contrast
    canvas = np.clip(canvas, 0, 1)
    canvas = canvas * canvas * (3.0 - 2.0 * canvas) * 0.34 + canvas * 0.66
    canvas = np.clip(canvas, 0, 1)

    im = Image.fromarray((canvas * 255.0 + 0.5).astype(np.uint8), "RGB")
    im = im.resize((OUT, OUT), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=62, threshold=2))
    return im


def main():
    canvas = paint_background()
    canvas = paint_cat(canvas)
    canvas = paint_counter(canvas)
    canvas = paint_props(canvas)
    canvas = paint_paws(canvas)
    canvas = paint_steam(canvas)
    im = finish(canvas)

    out = os.path.join(ROOT, "entry.png")
    im.save(out, "PNG", optimize=True)
    im.resize((300, 300), Image.LANCZOS).save(os.path.join(ROOT, "preview_300.png"), "PNG")
    print("entry.png", im.size, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
