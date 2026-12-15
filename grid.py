"""Robust lattice fit and bubble scoring for UF Form LR1.

Every bubble on the form sits on one lattice of form units: column k and
timing-stripe row i. This module finds that lattice in the canonical warp
and maps every (k, i) to a pixel position:

  1. Find the four black fiducial squares on row 0 (k = 2, 3, 21, 23) by
     their spacing pattern. They fix the column origin, the column pitch
     and the row numbering, so a missed or extra timing stripe can never
     shift the rows.
  2. Find the black timing stripes down the left margin and number each one
     from the fiducial row, not by counting from the top.
  3. Fit an affine (k, i) -> (x, y) model to fiducials + stripes.
  4. Refine it to a full homography using the hundreds of printed red bubble
     outlines, which also absorbs keystone/perspective, uneven scaling and
     any offset between the black and red print.
  5. Check the fit: the outlines must land on printed-bubble positions.
     A bad fit is reported as an error instead of producing a wrong read.

Bubble darkness is measured on the red channel (where the red print is
bright and pencil is dark), against the local paper level, and normalised
per sheet between the typical empty bubble and the typical filled one, so
scores mean the same thing on dark, light, faded or noisy scans.

Everything here is pure numpy/OpenCV and runs offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

# ---------------------------------------------------------------- the form

FID_KS = (2.0, 3.0, 21.0, 23.0)
# Timing stripes sit left of column 1, at this (fractional) column index.
STRIPE_K = -1.086
N_STRIPES = 47
NOMINAL_PITCH = 37.5          # canonical px between lattice nodes (approx.)

LETTER_ROWS = range(4, 31)    # blank row + A..Z
DIGIT_ROWS = range(34, 44)    # 0..9
ANSWER_ROWS = (list(range(4, 14)) + list(range(15, 25))
               + list(range(26, 36)) + list(range(37, 47)))


def _printed_cells() -> frozenset:
    cells = set()
    for k in range(1, 15):
        cells.update((k, i) for i in LETTER_ROWS)
    for k in list(range(1, 10)) + [11, 12, 13, 14]:
        cells.update((k, i) for i in DIGIT_ROWS)
    for k in list(range(17, 22)) + list(range(24, 29)):
        cells.update((k, i) for i in ANSWER_ROWS)
    cells.update((k, 2) for k in range(24, 29))           # test form code
    cells.update((k, i) for k in range(5, 15) for i in (45, 46))  # special
    return frozenset(cells)


PRINTED_CELLS = _printed_cells()


# ---------------------------------------------------------------- helpers

def normalize_paper(img: np.ndarray) -> np.ndarray:
    """White-balance a scan so the paper is white in every channel.

    Divides each channel by its bright-paper level (a high percentile), so a
    yellowed sheet, a colour cast or an underexposed scan all look like
    clean white paper. The red print stays red and pencil stays gray.
    """
    if img.ndim != 3:
        return img
    small = img[::4, ::4].reshape(-1, 3).astype(np.float32)
    # Paper is the brightest large population; the 95th percentile of
    # each channel ignores specks and the darker scanner background.
    ref = np.percentile(small, 95, axis=0)
    gain = np.clip(250.0 / np.maximum(ref, 1.0), 0.8, 3.0)
    out = img.astype(np.float32) * gain.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def black_mask(img: np.ndarray) -> np.ndarray:
    """Mask of black print (stripes, fiducials, pencil): dark AND without
    colour. Red print is excluded however dark it is scanned, because it
    is strongly coloured. The darkness threshold adapts to the scan."""
    if img.ndim != 3:
        g = cv2.GaussianBlur(img, (0, 0), 1.0)
        paper, ink = np.percentile(g, 90), np.percentile(g, 0.5)
        return (g < ink + 0.5 * (paper - ink)).astype(np.uint8) * 255
    f = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.int16)
    bright = f.max(axis=2)
    chroma = bright - f.min(axis=2)
    paper = float(np.percentile(bright, 90))
    ink = float(np.percentile(bright, 0.5))
    t = float(np.clip(ink + 0.5 * (paper - ink), 60, 170))
    return ((bright < t) & (chroma < 60)).astype(np.uint8) * 255


def _components(mask: np.ndarray):
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(stats[j], cents[j]) for j in range(1, n)]


# ---------------------------------------------------------------- fiducials

def find_fiducials(warped: np.ndarray) -> np.ndarray | None:
    """The four row-0 fiducial centres, left to right, or None.

    Candidates are solid dark blobs near the top; the four fiducials are
    the quadruple whose gaps match the printed pattern 1 : 18 : 2 pitches.
    Two adjacent squares that blur into one blob are split.
    """
    H, W = warped.shape[:2]
    band = warped[: int(H * 0.16)]
    mask = black_mask(band)
    cands: list[tuple[float, float]] = []
    for st, c in _components(mask):
        x, y, w, h, area = (int(v) for v in st)
        if not (8 <= h <= 50 and 10 <= w <= 110 and area >= 120):
            continue
        if area < 0.55 * w * h:            # not solid (text, outlines)
            continue
        if x < 0.08 * W:                   # timing-stripe column
            continue
        if w > 1.9 * h and w > 45:         # two squares merged together
            cands += [(c[0] - w / 4, c[1]), (c[0] + w / 4, c[1])]
        else:
            cands.append((float(c[0]), float(c[1])))
    if len(cands) < 4:
        return None
    cands.sort(key=lambda p: p[0])
    best, best_err = None, 0.12
    pts = np.array(cands, dtype=np.float64)
    for combo in combinations(range(len(pts)), 4):
        q = pts[list(combo)]
        if np.ptp(q[:, 1]) > 0.05 * W:
            continue
        d1, d2, d3 = np.diff(q[:, 0])
        p = (d1 + d2 / 18.0 + d3 / 2.0) / 3.0
        if not (0.6 * NOMINAL_PITCH < p < 1.6 * NOMINAL_PITCH):
            continue
        err = max(abs(d1 / p - 1), abs(d2 / 18 / p - 1), abs(d3 / 2 / p - 1))
        err += 0.002 * float(np.mean(q[:, 1])) / p   # prefer the top row
        if err < best_err:
            best, best_err = q, err
    return None if best is None else best.astype(np.float32)


# ---------------------------------------------------------------- stripes

def find_stripes(warped: np.ndarray, fids: np.ndarray | None = None
                 ) -> np.ndarray:
    """(x, y) centres of the timing stripes in the left margin.

    With the fiducials known, the stripe column is predicted from them
    (column STRIPE_K, following the sheet's tilt), so neither red print
    nor pencil elsewhere can be mistaken for it. Without them (used when
    deciding which way up the sheet is), the column is the one with the
    most dark/light transitions in the left fifth of the page.
    """
    H, W = warped.shape[:2]
    left = int(W * 0.25)
    mask = black_mask(warped[:, :left])
    if fids is not None:
        ks = np.array(FID_KS)
        cp, cx0 = np.polyfit(ks, fids[:, 0].astype(np.float64), 1)
        my, qy = np.polyfit(ks, fids[:, 1].astype(np.float64), 1)
        pitch = float(cp)
        x_top = cx0 + cp * STRIPE_K
        y_top = qy + my * STRIPE_K

        def predicted_x(y):
            # Columns run perpendicular to the fiducial row.
            return x_top - (my / cp) * (y - y_top)
    else:
        trans = np.abs(np.diff((mask > 0).astype(np.int8), axis=0)).sum(0)
        if trans.max() < 20:
            return np.zeros((0, 2), np.float32)
        px = float(np.argmax(trans))
        pitch = NOMINAL_PITCH

        def predicted_x(y):
            return px
    out = []
    for st, c in _components(mask):
        x, y, w, h, area = (int(v) for v in st)
        if not (0.12 * pitch <= h <= 0.75 * pitch
                and 0.3 * pitch <= w <= 1.6 * pitch and w > h
                and area >= 0.45 * w * h):
            continue
        if abs(c[0] - predicted_x(c[1])) > 0.8 * pitch:
            continue
        out.append((float(c[0]), float(c[1])))
    out.sort(key=lambda p: p[1])
    return np.array(out, dtype=np.float32).reshape(-1, 2)


# ---------------------------------------------------------------- lattice

@dataclass
class Lattice:
    """Map from lattice (k, i) to canonical pixel (x, y)."""
    H: np.ndarray                       # 3x3 homography
    pitch: float                        # mean node spacing (px)
    n_stripes: int = 0
    n_outlines: int = 0                 # bubble outlines used in the fit
    rms: float = 0.0                    # outline fit residual (px)
    stats: dict = field(default_factory=dict)

    def xy(self, k, i) -> np.ndarray:
        k = np.asarray(k, dtype=np.float64)
        i = np.asarray(i, dtype=np.float64)
        pts = np.stack([np.broadcast_to(k, np.broadcast(k, i).shape),
                        np.broadcast_to(i, np.broadcast(k, i).shape)], -1)
        flat = pts.reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(flat, self.H).reshape(pts.shape)
        return out

    def ki(self, xy: np.ndarray) -> np.ndarray:
        Hi = np.linalg.inv(self.H)
        flat = np.asarray(xy, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(flat, Hi).reshape(-1, 2)


def _affine_to_h(A: np.ndarray) -> np.ndarray:
    return np.vstack([A, [0.0, 0.0, 1.0]])


def _number_stripes(ys: np.ndarray, y0: float, sp0: float) -> np.ndarray:
    """Row index of each stripe (sorted by y), or -1 if it is not one.

    Stripe 0 is the one on the fiducial row (y0). From there the stripes
    are numbered one after another in both directions, each step measured
    against the LOCAL spacing, so the gradual change of spacing under
    perspective never accumulates into a wrong row. Up to three missed
    stripes in a row are bridged; specks between stripes are skipped.
    """
    n = len(ys)
    idx = np.full(n, -1, dtype=int)
    if n == 0:
        return idx
    j0 = int(np.argmin(np.abs(ys - y0)))
    f0 = (ys[j0] - y0) / sp0
    i0 = int(round(f0))
    if abs(f0 - i0) > 0.35 or not (0 <= i0 < N_STRIPES):
        return idx
    idx[j0] = i0
    for step in (1, -1):
        prev, sp, j = j0, sp0, j0 + step
        while 0 <= j < n:
            d = (ys[j] - ys[prev]) * step
            m = d / sp
            r = int(round(m))
            if 1 <= r <= 4 and abs(m - r) < 0.3:
                idx[j] = idx[prev] + step * r
                sp = 0.7 * sp + 0.3 * (d / r)
                prev = j
            j += step
    idx[(idx < 0) | (idx >= N_STRIPES)] = -1
    return idx


def _initial_lattice(fids: np.ndarray, stripes: np.ndarray):
    """First lattice from the fiducials and the numbered stripes.

    Rows come from the stripes themselves (a smooth curve through the
    numbered stripe positions, so spacing may vary down the page);
    columns from the fiducial row, following the stripe column's tilt.
    Returns (H, stripe_index, pitch) or None.
    """
    ks = np.array(FID_KS)
    cp, cx0 = np.polyfit(ks, fids[:, 0].astype(np.float64), 1)
    my, qy = np.polyfit(ks, fids[:, 1].astype(np.float64), 1)
    if len(stripes) < 8:
        return None
    ys = stripes[:, 1].astype(np.float64)
    d = np.diff(ys)
    d = d[(d > 0.6 * cp) & (d < 1.5 * cp)]
    if len(d) < 4:
        return None
    sp0 = float(np.median(d))
    idx = _number_stripes(ys, qy + my * STRIPE_K, sp0)
    ok = idx >= 0
    if ok.sum() < 8:
        return None
    ii = idx[ok].astype(np.float64)
    sx, sy = stripes[ok, 0].astype(np.float64), ys[ok]
    deg = 2 if np.ptp(ii) > 20 else 1
    ycoef = np.polyfit(ii, sy, deg)
    xcoef = np.polyfit(ii, sx, 1)
    slope = my / cp                       # dy/dx along a row

    def model(k, i):
        k = np.asarray(k, np.float64)
        i = np.asarray(i, np.float64)
        xs_i = np.polyval(xcoef, i)
        x = cx0 + cp * k + (xs_i - np.polyval(xcoef, 0.0))
        y = np.polyval(ycoef, i) + slope * (x - xs_i)
        return np.stack([x, y], -1)

    cells = np.array(sorted(PRINTED_CELLS), np.float64)
    dst = model(cells[:, 0], cells[:, 1])
    H, _ = cv2.findHomography(cells, dst, 0)
    if H is None:
        return None
    pitch = float((cp + sp0) / 2)
    return H, idx, pitch


def detect_outlines(warped: np.ndarray, pitch: float) -> np.ndarray:
    """Centres of printed red bubble outlines.

    Correlates a ring the size of a bubble outline with a smoothed
    "redness" image (red minus the brighter of green/blue) and keeps the
    local maxima. Noise, JPEG blocks and faint print barely move a
    correlation over the whole ring, where a thresholded mask would
    break apart. Uniform pink shading cancels out (zero-mean kernel).
    """
    f = cv2.GaussianBlur(warped, (0, 0), 1.2).astype(np.float32)
    red = f[:, :, 2] - np.maximum(f[:, :, 0], f[:, :, 1])
    r0 = 0.325 * pitch
    half = int(np.ceil(r0 + 3))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(xx, yy)
    ring = np.exp(-0.5 * ((rr - r0) / max(1.0, 0.05 * pitch)) ** 2)
    ring = (ring - ring.mean()).astype(np.float32)
    ring /= np.abs(ring).sum()
    resp = cv2.filter2D(red, cv2.CV_32F, ring)
    nms = max(5, int(0.55 * pitch)) | 1
    peak = resp >= cv2.dilate(resp, np.ones((nms, nms), np.uint8))
    ys, xs = np.where(peak & (resp > 0))
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    vals = resp[ys, xs]
    # A sheet shows ~800 empty printed outlines; their typical strength
    # sets the bar. Printed letters, numbers and noise respond at well
    # under half of it.
    top = np.sort(vals)[::-1][:800]
    keep = vals > 0.55 * float(np.median(top))
    return np.stack([xs[keep], ys[keep]], 1).astype(np.float32)


def _match_outlines(lat: Lattice, centers: np.ndarray, tol: float):
    """Pair outline centres with printed lattice nodes."""
    if len(centers) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0, 0
    ki = lat.ki(centers)
    node = np.round(ki)
    near = np.all(np.abs(ki - node) < 0.3, axis=1)
    printed = np.array([(int(a), int(b)) in PRINTED_CELLS for a, b in node])
    pred = lat.xy(node[:, 0], node[:, 1]).reshape(-1, 2)
    dist = np.linalg.norm(pred - centers, axis=1)
    good = near & printed & (dist < tol)
    return node[good], centers[good], int(near.sum()), int(good.sum())


# Lattice nodes where the form prints NO bubble, though bubbles sit right
# next to them: the write-in boxes, the A-E header rows of the answer
# blocks and the gap rows between blocks. A grid off by a row or column,
# or drifting across the page, lands real bubble outlines on these.
BLANK_CELLS = frozenset(
    [(k, i) for k in range(1, 15) for i in (3, 31, 32, 33)]
    + [(k, i) for k in list(range(17, 22)) + list(range(24, 29))
       for i in (3, 14, 25, 36)])


def _coverage(lat: Lattice, centers: np.ndarray) -> tuple[float, float]:
    """Fraction of printed nodes, and of known-blank nodes, that have a
    bubble outline centred on them."""
    if len(centers) == 0:
        return 0.0, 0.0
    ki = lat.ki(centers)
    node = np.round(ki).astype(int)
    on = np.all(np.abs(ki - node) < 0.15, axis=1)
    hit = {tuple(n) for n in node[on]}
    printed = len(hit & PRINTED_CELLS) / len(PRINTED_CELLS)
    blank = len(hit & BLANK_CELLS) / len(BLANK_CELLS)
    return printed, blank


def _agrees_with_marks(lat: Lattice, fids: np.ndarray, stripes: np.ndarray,
                       idx: np.ndarray) -> bool:
    """The lattice must pass through the black marks: the fiducials on
    row 0 and every numbered timing stripe on its own row."""
    pf = lat.xy(np.array(FID_KS), np.zeros(4)).reshape(-1, 2)
    if np.max(np.linalg.norm(pf - fids, axis=1)) > 0.35 * lat.pitch:
        return False
    ok = idx >= 0
    pred = lat.xy(np.full(int(ok.sum()), STRIPE_K), idx[ok]).reshape(-1, 2)
    dy = np.abs(pred[:, 1] - stripes[ok, 1])
    return float(np.mean(dy > 0.3 * lat.pitch)) <= 0.1


def _blocks_covered(nodes: np.ndarray, min_per_block: int = 15) -> int:
    """How many of the sheet's four bubble blocks (name, ID/section, left
    answers, right answers) have at least `min_per_block` matched nodes."""
    k, i = nodes[:, 0], nodes[:, 1]
    blocks = [(k <= 14) & (i <= 30), (k <= 14) & (i >= 34),
              (k >= 17) & (k <= 21), (k >= 24)]
    return sum(int(b.sum()) >= min_per_block for b in blocks)


def _max_deviation(a: Lattice, b: Lattice) -> float:
    """Largest distance between two lattices over the printed bubbles."""
    cells = np.array(sorted(PRINTED_CELLS), np.float64)
    pa = a.xy(cells[:, 0], cells[:, 1]).reshape(-1, 2)
    pb = b.xy(cells[:, 0], cells[:, 1]).reshape(-1, 2)
    return float(np.max(np.linalg.norm(pa - pb, axis=1)))


def pencil_off_grid(warped: np.ndarray, lat: Lattice) -> tuple[int, int]:
    """Solid dark marks the size of a filled bubble, and how many of them
    are NOT centred on a printed bubble. Pencil fills must sit on the grid;
    if many do not, the grid is wrong."""
    mask = black_mask(warped)
    r = 0.33 * lat.pitch
    disk = np.pi * r * r
    pts = []
    for st, c in _components(mask):
        x, y, w, h, area = (int(v) for v in st)
        if (0.35 * disk <= area <= 1.8 * disk and 0.6 * r <= w <= 3 * r
                and 0.6 * r <= h <= 3 * r and 0.6 < w / h < 1.6
                and area >= 0.5 * w * h):
            pts.append(c)
    if not pts:
        return 0, 0
    ki = lat.ki(np.array(pts, np.float32))
    node = np.round(ki).astype(int)
    on = np.all(np.abs(ki - node) < 0.25, axis=1) & np.array(
        [tuple(n) in PRINTED_CELLS for n in node])
    # Only marks inside the bubble area count (not the timing stripes or
    # fiducials, which are black too).
    inside = (ki[:, 0] > 0.5) & (ki[:, 1] > 1.5)
    return int(inside.sum()), int((inside & ~on).sum())


def fit_lattice(warped: np.ndarray) -> Lattice | str:
    """Fit the lattice, or return an error message."""
    fids = find_fiducials(warped)
    if fids is None:
        return "fiducial squares not found"
    stripes = find_stripes(warped, fids)
    init = _initial_lattice(fids, stripes)
    if init is None:
        return f"timing stripes not found ({len(stripes)} candidates)"
    H0, idx, pitch = init
    n_str = int((idx >= 0).sum())
    lat0 = Lattice(H0, pitch, n_stripes=n_str)
    if not _agrees_with_marks(lat0, fids, stripes, idx):
        return "timing stripes and fiducials do not agree"

    # Refine on the printed bubble outlines (perspective, scale, any
    # offset between the black and the red print).
    centers = detect_outlines(warped, pitch)
    stats = {"outlines": int(len(centers)), "stripes": n_str}
    lat = lat0
    for tol in (0.35 * pitch, 0.2 * pitch, 0.12 * pitch):
        src, dst, n_near, n_good = _match_outlines(lat, centers, tol)
        # Only refine on outlines spread over the whole sheet; a fit on
        # one corner would extrapolate badly everywhere else.
        if n_good < 150 or _blocks_covered(src) < 4:
            break
        Hm, _ = cv2.findHomography(src.astype(np.float64),
                                   dst.astype(np.float64), cv2.RANSAC,
                                   0.08 * pitch)
        if Hm is None:
            break
        cand = Lattice(Hm, pitch, n_stripes=n_str)
        # The refined grid must still pass through the black marks, and
        # may not wander off wildly from the first one (a loose bound:
        # under perspective the first grid can be ~0.7 pitch off in a
        # far corner, which is what the refinement is for).
        if (not _agrees_with_marks(cand, fids, stripes, idx)
                or _max_deviation(cand, lat0) > 1.0 * pitch):
            break
        lat = cand
    src, dst, n_near, n_good = _match_outlines(lat, centers, 0.15 * pitch)
    if n_good:
        pred = lat.xy(src[:, 0], src[:, 1]).reshape(-1, 2)
        lat.rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, 1))))
    lat.n_outlines = n_good
    cov_printed, cov_blank = _coverage(lat, centers)
    stats.update(near_nodes=n_near, matched=n_good,
                 refined=lat is not lat0,
                 cov_printed=round(cov_printed, 3),
                 cov_blank=round(cov_blank, 3))
    lat.stats = stats
    # Without the outlines to confirm it, the grid rests on the black
    # marks alone; only trust that when nearly all stripes were found.
    if lat is lat0 and n_str < 40:
        return (f"could not verify the bubble grid ({n_good} outlines, "
                f"{n_str} timing stripes)")
    n_marks, n_off = pencil_off_grid(warped, lat)
    stats.update(pencil_marks=n_marks, pencil_off_grid=n_off)
    if n_marks >= 8 and n_off > 0.1 * n_marks:
        return (f"pencil marks do not sit on the bubble grid ({n_off} of "
                f"{n_marks} off it)")
    return lat


# ---------------------------------------------------------------- scoring

def darkness_map(warped: np.ndarray) -> np.ndarray:
    """How much darker than the surrounding paper each pixel is, on the
    red channel (red print ≈ paper, pencil ≈ dark)."""
    r = warped[:, :, 2] if warped.ndim == 3 else warped
    r = cv2.GaussianBlur(r, (0, 0), 1.0).astype(np.float32)
    bg = cv2.dilate(r, np.ones((41, 41), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 8.0)
    return np.clip(bg - r, 0, 255)


def raw_darkness(dark: np.ndarray, lat: Lattice, cells) -> np.ndarray:
    """Mean darkness inside each bubble (a disk well inside the outline)."""
    cells = list(cells)
    pts = lat.xy([c[0] for c in cells], [c[1] for c in cells]).reshape(-1, 2)
    r = max(3, int(round(0.22 * lat.pitch)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    Hh, Ww = dark.shape
    out = np.zeros(len(cells), np.float32)
    for j, (x, y) in enumerate(pts):
        xi, yi = int(round(x)), int(round(y))
        if xi - r < 0 or yi - r < 0 or xi + r >= Ww or yi + r >= Hh:
            continue
        out[j] = dark[yi - r:yi + r + 1, xi - r:xi + r + 1][disk].mean()
    return out


def bubble_scores(warped: np.ndarray, lat: Lattice) -> dict:
    """Score in ~[0, 1] for every printed bubble: 0 = like an empty bubble
    on this sheet, 1 = like a typical filled one.

    Also returns, under "_levels", a dict with the sheet's raw levels and:
      visible  score above which a bubble is darker than this sheet's
               empty bubbles can be by chance (print, noise, JPEG): some
               mark is there, even if too faint to call a fill.
      n_clear  how many bubbles are clearly filled. Very few means the
               pencil is too faint to read (or the sheet is blank).
      separation  how far a typical fill stands out from empty bubbles,
               in units of their noise. Clean scans: 25-60. Below ~15 a
               single bubble can no longer be read with confidence.
    """
    dark = darkness_map(warped)
    cells = sorted(PRINTED_CELLS)
    b = raw_darkness(dark, lat, cells)
    empty = float(np.median(b))
    marked = b[b > empty + 30]
    full = float(np.median(marked)) if len(marked) >= 5 else empty + 120
    full = max(full, empty + 40)
    # Spread of the empty bubbles (most of the ~1000 printed bubbles are
    # empty, so the median absolute deviation measures them). Clean
    # scans: sigma 1-4, empties at most ~16 above the median.
    sigma = 1.4826 * float(np.median(np.abs(b - empty)))
    visible = max(20.0, 6.0 * sigma) / (full - empty)
    s = np.clip((b - empty) / (full - empty), 0, 1.5)
    scores = {c: float(v) for c, v in zip(cells, s)}
    scores["_levels"] = {"empty": empty, "full": full, "sigma": sigma,
                         "visible": visible, "n_clear": int(len(marked)),
                         "separation": (full - empty) / max(sigma, 1e-6)}
    return scores


def orientation_score(warped: np.ndarray) -> int:
    """How upright a canonical warp looks: fiducials found on top, plus
    timing stripes on the left. Used to choose between 0 and 180 degrees."""
    s = 0
    if find_fiducials(warped) is not None:
        s += 30
    stripes = find_stripes(warped)
    if len(stripes) >= 2:
        d = np.diff(stripes[:, 1])
        med = np.median(d)
        s += int(np.sum(np.abs(d - med) < 0.2 * med))
    return s
