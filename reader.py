"""OMR reader: load template, score each bubble, decode fields."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from utils import (warp_omr, render_page, find_form_quad,
                   detect_timing_marks, map_stripes_to_canonical,
                   filter_stripes, EXPECTED_STRIPES)
from build_template import detect_bubbles, fit_grid, REGIONS

HERE = Path(__file__).resolve().parent
TEMPLATE_PATH = HERE / "template.json"

# Pixel intensity below this counts as "dark" (a pencil mark) on the green
# channel, where red form ink is suppressed but pencil marks (gray) remain.
DARK_THRESH = 150

# Absolute fill threshold: a bubble whose dark-pixel fraction is >= this
# counts as "definitely filled" regardless of context. Empty bubbles score
# ~0.25 (just the printed letter); a clean filled bubble scores ~0.95.
FILL_THRESH = 0.55

# Per-kind decoding thresholds. "letters" (LAST_NAME / FI / MI) have many
# unfilled columns and so need stricter rules to avoid false-positive
# letters. "digits" (UF_ID / SECTION) typically have ALL columns filled,
# often lightly, so we can be more permissive about light pencil marks.
# Each tuple is (margin_thresh, above_median_thresh).
KIND_THRESHOLDS = {
    "letters":    (0.18, 0.20),
    "digits":     (0.12, 0.13),
    "answers":    (0.18, 0.20),
    "single_row": (0.18, 0.20),
    "codes":      (0.18, 0.20),
}

# Patch radius in pixels (canonical 1200x1800). Bubble inner radius is ~9.
PATCH_R = 9

# Grid reader: a decision is listed under "review" when a bubble read as
# filled scores below REVIEW_FILLED, when any other bubble in the same row
# or column scores above REVIEW_BLANK (or is visibly darker than this
# sheet's empty bubbles ever are by chance), or when several are filled.
# Scores are normalised per sheet (0 = this sheet's empty bubble, 1 = its
# typical filled one); clean scans give fills >= 0.85 and blanks <= 0.05.
REVIEW_FILLED = 0.6
REVIEW_BLANK = 0.2
# Fewer clearly filled bubbles than this on a whole sheet: the pencil is
# too light (or it is blank, or filled in pen), so the sheet as a whole
# is listed for review.
MIN_CLEAR_MARKS = 5
# Fills must stand out from the empty bubbles by at least this many times
# the sheet's noise; below it (blurred, noisy, tiny, low-contrast scans)
# the sheet as a whole is listed for review. Realistic scans: >= 26.
MIN_SEPARATION = 15.0


def load_template(path: str | Path = TEMPLATE_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def score_bubble(green: np.ndarray, x: float, y: float, r: int = PATCH_R) -> float:
    """Fraction of dark pixels in a square patch centered at (x, y)."""
    h, w = green.shape
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1, y1 = min(w, int(x) + r + 1), min(h, int(y) + r + 1)
    patch = green[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return float((patch < DARK_THRESH).mean())


def score_grid(green: np.ndarray, region: dict) -> np.ndarray:
    """Return rows×cols score matrix for a region's bubble grid."""
    xs = region["xs"]
    ys = region["ys"]
    if xs is None or ys is None:
        return np.zeros((region["rows"], region["cols"]))
    out = np.zeros((len(ys), len(xs)))
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            out[r, c] = score_bubble(green, x, y)
    return out


def _winner(scores: np.ndarray, labels, kind: str = "letters"):
    """Pick the winning bubble in a 1-D score array.

    Returns:
        - None: no bubble is plausibly filled
        - label (str): single clear winner
        - list: multiple bubbles tied/ambiguous

    A bubble wins if any of these are true:
      1. Score ≥ FILL_THRESH (definitely filled)
      2. Score leads runner-up by ≥ margin AND score ≥ 0.35
         (true fill whose absolute score was suppressed by misalignment)
      3. Score is ≥ above_median above the median of all scores in
         the group AND score ≥ 0.35 (rescues light pencil marks)
      4. Z-score fallback: if scores are tightly clustered (low std),
         a small absolute lead can still be a real fill. Used for very
         faint scans (faint scans) where everything is dim — the FILLED
         bubble still stands out 2+ std above the column's mean even
         though absolute differences are small.

    Margin and above_median thresholds depend on `kind` — see
    KIND_THRESHOLDS at top of file."""
    n = len(scores)
    if n == 0:
        return None
    margin_thresh, above_median_thresh = KIND_THRESHOLDS.get(
        kind, KIND_THRESHOLDS["letters"])
    sorted_idx = np.argsort(-scores)
    top_score = float(scores[sorted_idx[0]])
    second_score = float(scores[sorted_idx[1]]) if n > 1 else 0.0
    median_score = float(np.median(scores))

    if top_score >= FILL_THRESH:
        # If the top score is clearly the winner (leads runner-up by a
        # solid margin), prefer it even when other bubbles also cross
        # FILL_THRESH. CLAHE-amplified scans can lift printed-letter
        # strokes inside empty bubbles to 0.55-0.65, but a true filled
        # bubble usually scores > 0.85 — the gap is the discriminator.
        if top_score - second_score >= 0.25:
            return labels[int(sorted_idx[0])]
        filled = [int(i) for i in range(n) if scores[i] >= FILL_THRESH]
        if len(filled) == 1:
            return labels[filled[0]]
        return [labels[i] for i in filled]

    if top_score >= 0.35:
        if top_score - second_score >= margin_thresh:
            return labels[int(sorted_idx[0])]
        if top_score - median_score >= above_median_thresh:
            return labels[int(sorted_idx[0])]

    # Z-score fallback for faint scans: top must be ≥ 0.40 AND at least
    # 2.0 σ above the OTHERS' mean (excluding the top itself, so a single
    # fill doesn't inflate σ). Restricted to digit/answer kinds — letter
    # columns often have legitimately ALL low scores (no fill at all)
    # which a z-score would falsely promote to a winner.
    if kind in ("digits", "answers") and top_score >= 0.40:
        others = np.delete(scores, sorted_idx[0])
        o_mean = float(np.mean(others))
        o_std = float(np.std(others))
        if o_std > 0.01 and (top_score - o_mean) / o_std >= 2.0:
            return labels[int(sorted_idx[0])]
    return None


def decode_answers(scores: np.ndarray, row_labels, col_labels) -> dict:
    """One choice per row. Returns {row_label: col_label or None}."""
    return {rlabel: _winner(scores[r], col_labels, kind="answers")
            for r, rlabel in enumerate(row_labels)}


def decode_column_winner(scores: np.ndarray, row_labels, col_labels,
                         kind: str = "letters"):
    """One filled row per column. Used for LAST_NAME, UF_ID, SECTION, FI, MI.
    Skips any blank-labeled (" ") leading rows (legacy writing-row support).
    """
    r0 = 0
    while r0 < len(row_labels) and not row_labels[r0].strip():
        r0 += 1
    out = []
    for c in range(scores.shape[1]):
        col = scores[r0:, c]
        winner = _winner(col, row_labels[r0:], kind=kind)
        out.append(winner if isinstance(winner, str) else None)
    return out


def decode_single_row(scores: np.ndarray, row_labels, col_labels,
                      kind: str = "single_row"):
    """Single row of choice bubbles: pick the one filled."""
    if scores.shape[0] == 0:
        return None
    return _winner(scores[0], col_labels, kind=kind)


def decode_codes(scores: np.ndarray, row_labels, col_labels):
    """Each row decoded as a single-row choice. Returns list."""
    return [decode_single_row(scores[i:i+1], [row_labels[i]], col_labels)
            for i in range(scores.shape[0])]


def green_channel(warped: np.ndarray) -> np.ndarray:
    """Pencil-mark intensity map. The form's red ink (bubble outlines and
    printed digit/letter labels) reflects strongly in the RED channel,
    keeping it bright (~200-250). White paper is bright too (~250).
    Pencil graphite, by contrast, absorbs all wavelengths and shows as
    LOW intensity in every channel — including red. So using the red
    channel as the scoring image isolates pencil marks from both white
    paper AND printed red-ink labels.

    Combined with CLAHE for local contrast stretching, faint pencil on
    very faint scans (raw 40-intensity drop) becomes a clear score
    above FILL_THRESH while empty bubbles (printed letters in red ink)
    stay below threshold.

    The legacy name `green_channel` is kept for backward compatibility
    with annotate_omr.py and others; the implementation uses red.
    """
    r = warped[:, :, 2]  # BGR → red is index 2
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8))
    return clahe.apply(r)


def refit_template(warped: np.ndarray, template: dict,
                   stripe_canon_ys: list[float] | None = None) -> dict:
    """Re-fit each region against this specific scan, mirroring
    build_template's logic so per-scan template generation matches what
    calibration would produce.

    Y-position priority:
      1. Stripe-anchored if stripe_canon_ys covers the region's stripes.
      2. Shared-Y from a sibling region with more bubble centers.
      3. Per-region bubble grid fit.
    X positions always come from per-region bubble clustering."""
    from build_template import SHARED_Y_GROUPS, snap_ys_to_stripes
    centers = detect_bubbles(warped)
    raw = {}
    for name, region in template["regions"].items():
        x0, y0, x1, y1 = region["bbox"]
        m = ((centers[:, 0] >= x0) & (centers[:, 0] <= x1) &
             (centers[:, 1] >= y0) & (centers[:, 1] <= y1))
        sub = centers[m]
        xs, ys_fit = fit_grid(sub, region["rows"], region["cols"])

        ys = None
        if (stripe_canon_ys is not None and ys_fit is not None
                and len(ys_fit) == region["rows"]):
            ys = snap_ys_to_stripes(ys_fit, stripe_canon_ys)

        raw[name] = {"region": region, "xs": xs, "ys_fit": ys_fit,
                     "ys": ys, "n_centers": len(sub)}

    # Shared-Y donation
    for _g, members in SHARED_Y_GROUPS.items():
        members = [m for m in members if m in raw]
        if not members:
            continue
        donor = max(members, key=lambda n: raw[n]["n_centers"])
        donor_ys = raw[donor]["ys"] or raw[donor]["ys_fit"]
        donor_rows = raw[donor]["region"]["rows"]
        if donor_ys is None or len(donor_ys) != donor_rows:
            continue
        for n in members:
            if raw[n]["ys"] is not None:
                continue
            if raw[n]["region"]["rows"] == donor_rows:
                raw[n]["ys"] = donor_ys

    fitted = {"canonical": template["canonical"], "regions": {}}
    for name, info in raw.items():
        region = info["region"]
        new_region = dict(region)
        if info["xs"] is not None and len(info["xs"]) == region["cols"]:
            new_region["xs"] = info["xs"]
        ys = info["ys"] or info["ys_fit"]
        if ys is not None and len(ys) == region["rows"]:
            new_region["ys"] = ys
        fitted["regions"][name] = new_region
    return fitted


def read_omr(warped: np.ndarray, template: dict, refit: bool = False) -> dict:
    if refit:
        template = refit_template(warped, template)
    green = green_channel(warped)
    out: dict[str, Any] = {}
    for name, region in template["regions"].items():
        scores = score_grid(green, region)
        kind = region["kind"]
        rl, cl = region["row_labels"], region["col_labels"]
        if kind == "answers":
            out[name] = decode_answers(scores, rl, cl)
        elif kind in ("letters", "digits"):
            cols = decode_column_winner(scores, rl, cl, kind=kind)
            out[name] = "".join(c if c else "_" for c in cols).rstrip("_") or None
        elif kind == "single_row":
            out[name] = decode_single_row(scores, rl, cl)
        elif kind == "codes":
            out[name] = decode_codes(scores, rl, cl)
    # Flatten all answer sub-blocks into a single dict {"1": "A", "2": "C", ...}
    # Keys are strings so the in-memory shape matches the JSON shape (JSON
    # doesn't support int keys; using strings everywhere keeps round-tripping
    # and downstream code consistent).
    answers = {}
    for k in list(out.keys()):
        if k.startswith("answers_q"):
            for q, choice in out.pop(k).items():
                answers[int(q)] = choice
    out["answers"] = {str(q): answers[q] for q in sorted(answers)}
    return out


def annotate(warped: np.ndarray, template: dict, decoded: dict) -> np.ndarray:
    """Render filled bubbles on a copy of the warped image."""
    vis = warped.copy()
    green = green_channel(warped)
    for name, region in template["regions"].items():
        if region["xs"] is None:
            continue
        for r, y in enumerate(region["ys"]):
            for c, x in enumerate(region["xs"]):
                s = score_bubble(green, x, y)
                color = (0, 255, 0) if s >= FILL_THRESH else (180, 180, 180)
                cv2.circle(vis, (int(x), int(y)), 9, color, 1 if s < FILL_THRESH else 2)
    return vis


# ---------- Grid-based reader (fiducial-anchored, uniform pitch) ----------
#
# UF Form LR1 column layout (form-unit indices, 1-indexed from leftmost):
#   k = 1..12   LAST_NAME
#   k = 13      FI
#   k = 14      MI
#   k = 17..21  left answer block A..E (Q1-40)
#   k = 24..28  right answer block / TEST_FORM_CODE A..E (Q41-80)
#
# Stripe row layout (i = stripe index, 0-based):
#   i = 2          TEST_FORM_CODE single row
#   i = 4..30      LAST_NAME / FI / MI: 27 rows = WRITE row + A..Z (1+26)
#   i = 4..13      Q1-Q10
#   i = 15..24     Q11-Q20
#   i = 26..35     Q21-Q30
#   i = 37..46     Q31-Q40
#   (right answers Q41-50/51-60/61-70/71-80 mirror the left rows at
#    cols 24..28)
#   i = 34..43     UF_ID (8 cols at k=1..8; k=9 is a spare column) and
#                   SECTION (4 cols at k=11..14, in its own box)

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = list("0123456789")

# Region layout: (col_ks, row_is, row_labels, kind)
# col_ks = list of form-unit column indices
# row_is = list of stripe indices for each row of the region
GRID_LAYOUT = {
    "test_form_code":  (list(range(24, 29)), [2],          [""],            "single_row"),
    "last_name":       (list(range(1, 13)),  list(range(4, 31)), [" "] + ALPHABET, "letters"),
    "first_initial":   ([13],                list(range(4, 31)), [" "] + ALPHABET, "letters"),
    "middle_initial":  ([14],                list(range(4, 31)), [" "] + ALPHABET, "letters"),
    "answers_q01_10":  (list(range(17, 22)), list(range(4, 14)),  [str(q) for q in range(1, 11)],  "answers"),
    "answers_q11_20":  (list(range(17, 22)), list(range(15, 25)), [str(q) for q in range(11, 21)], "answers"),
    "answers_q21_30":  (list(range(17, 22)), list(range(26, 36)), [str(q) for q in range(21, 31)], "answers"),
    "answers_q31_40":  (list(range(17, 22)), list(range(37, 47)), [str(q) for q in range(31, 41)], "answers"),
    "answers_q41_50":  (list(range(24, 29)), list(range(4, 14)),  [str(q) for q in range(41, 51)], "answers"),
    "answers_q51_60":  (list(range(24, 29)), list(range(15, 25)), [str(q) for q in range(51, 61)], "answers"),
    "answers_q61_70":  (list(range(24, 29)), list(range(26, 36)), [str(q) for q in range(61, 71)], "answers"),
    "answers_q71_80":  (list(range(24, 29)), list(range(37, 47)), [str(q) for q in range(71, 81)], "answers"),
    # UF_ID and SECTION digit rows: digits 0-9 top-to-bottom, spanning
    # stripe i=34..43. The earlier i=35..44 range was off by one and
    # missed the digit-0 row (e.g., an example UFID col = 0 was at
    # i=34, outside the range, leaving an underscore).
    "uf_id":           (list(range(1, 9)),   list(range(34, 44)), DIGITS, "digits"),
    # SECTION's own box holds 4 columns at k=11..14 (measured on the
    # printed form). k=9 is the spare 9th column of the UF ID box.
    "section":         ([11, 12, 13, 14],    list(range(34, 44)), DIGITS, "digits"),
}

# Column labels per region (only for letter/digit regions where output
# is read as one symbol per column).
GRID_COL_LABELS = {
    "test_form_code":  ["A", "B", "C", "D", "E"],
    "last_name":       [str(c) for c in range(1, 13)],
    "first_initial":   ["FI"],
    "middle_initial":  ["MI"],
    "answers_q01_10":  ["A", "B", "C", "D", "E"],
    "answers_q11_20":  ["A", "B", "C", "D", "E"],
    "answers_q21_30":  ["A", "B", "C", "D", "E"],
    "answers_q31_40":  ["A", "B", "C", "D", "E"],
    "answers_q41_50":  ["A", "B", "C", "D", "E"],
    "answers_q51_60":  ["A", "B", "C", "D", "E"],
    "answers_q61_70":  ["A", "B", "C", "D", "E"],
    "answers_q71_80":  ["A", "B", "C", "D", "E"],
    "uf_id":           [str(c) for c in range(1, 9)],
    "section":         ["1", "2", "3", "4"],
}


def read_omr_grid(warped: np.ndarray, details: bool = False) -> dict:
    """Decode all OMR fields from a canonical warp.

    The bubble lattice is fitted by `grid.fit_lattice` (fiducials + timing
    stripes, refined on the printed bubble outlines) and every bubble is
    scored by `grid.bubble_scores` on a per-sheet normalised scale.

    Returns a flat dict with keys: last_name, first_initial,
    middle_initial, uf_id, section, test_form_code, answers (dict
    {"1": "A", ...}) and review (list of the marks a person should check:
    faint, smudged or double marks, e.g. ["Q12", "uf_id digit 3"]).
    Missing fields are None. On failure returns {"error": message}. With `details=True` the dict also carries the
    fitted lattice (`_lattice`) and the decoded cells (`_filled`) for
    drawing diagnostics; callers must pop them before serialising.
    """
    from grid import fit_lattice, bubble_scores
    lat = fit_lattice(warped)
    if isinstance(lat, str):
        return {"error": lat}
    scores = bubble_scores(warped, lat)

    out: dict[str, Any] = {}
    filled: list[tuple[int, int]] = []
    levels = scores["_levels"]
    review: list[str] = []
    unclear: list[tuple[int, int]] = []
    if levels["n_clear"] < MIN_CLEAR_MARKS:
        review.append("sheet: no clear pencil marks")
    elif levels["separation"] < MIN_SEPARATION:
        review.append("sheet: scan too poor to read reliably")
    stray = min(REVIEW_BLANK, levels["visible"])

    def check(label, group_scores, chosen, cells):
        """Flag a decision a person should look at."""
        chosen = set(chosen)
        doubt = (len(chosen) > 1
                 or any(group_scores[j] < REVIEW_FILLED for j in chosen)
                 or any(group_scores[j] > stray
                        for j in range(len(group_scores)) if j not in chosen))
        if doubt:
            review.append(label)
            unclear.extend(cells[j] for j in range(len(group_scores))
                           if j in chosen or group_scores[j] > stray)

    for name, (col_ks, row_is, row_labels, kind) in GRID_LAYOUT.items():
        col_labels = GRID_COL_LABELS[name]
        sc = np.array([[scores.get((k, i), 0.0) for k in col_ks]
                       for i in row_is])

        if kind == "answers":
            dec = decode_answers(sc, row_labels, col_labels)
            out[name] = dec
            for r, rl in enumerate(row_labels):
                v = dec[rl]
                picks = [col_labels.index(c)
                         for c in ([v] if isinstance(v, str) else (v or []))]
                filled.extend((col_ks[c], row_is[r]) for c in picks)
                check(f"Q{rl}", sc[r], picks,
                      [(k, row_is[r]) for k in col_ks])
        elif kind in ("letters", "digits"):
            cols = decode_column_winner(sc, row_labels, col_labels,
                                          kind=kind)
            out[name] = ("".join(c if c else "_" for c in cols).rstrip("_")
                          or None)
            r0 = 0
            while r0 < len(row_labels) and not row_labels[r0].strip():
                r0 += 1
            for c, v in enumerate(cols):
                picks = [row_labels.index(v) - r0] if v else []
                if v:
                    filled.append((col_ks[c], row_is[row_labels.index(v)]))
                what = ("letter" if kind == "letters" else "digit")
                label = (name if len(col_ks) == 1
                         else f"{name} {what} {c + 1}")
                check(label, sc[r0:, c], picks,
                      [(col_ks[c], i) for i in row_is[r0:]])
        elif kind == "single_row":
            v = decode_single_row(sc, row_labels, col_labels)
            out[name] = v
            picks = [col_labels.index(c)
                     for c in ([v] if isinstance(v, str) else (v or []))]
            filled.extend((col_ks[c], row_is[0]) for c in picks)
            check(name, sc[0], picks, [(k, row_is[0]) for k in col_ks])

    # Flatten answers
    answers: dict[int, Any] = {}
    for k in list(out.keys()):
        if k.startswith("answers_q"):
            for q, choice in out.pop(k).items():
                answers[int(q)] = choice
    out["answers"] = {str(q): answers[q] for q in sorted(answers)}
    out["review"] = review
    if details:
        out["_lattice"] = lat
        out["_filled"] = filled
        out["_unclear"] = unclear
    return out


def read_page_image(img: np.ndarray, details: bool = False) -> dict:
    """Read one page image (BGR, ~300 dpi) that holds the answer sheet.

    White-balances it, finds and straightens the sheet (any rotation) and
    decodes it. Returns the read_omr_grid dict; with `details=True` it also
    carries `_img`, `_warped`, `_M` and `_rotation` plus the lattice keys.
    """
    from grid import normalize_paper
    img = normalize_paper(img)
    warped, M, rotation = warp_omr(img, return_matrix=True, robust=True)
    if warped is None:
        return {"error": "answer sheet not found on the page"}
    out = read_omr_grid(warped, details=details)
    if details:
        out.update(_img=img, _warped=warped, _M=M, _rotation=rotation)
    return out


def process_pdf_grid(pdf_path: str, dpi: int = 300,
                     keep_images: bool = False) -> dict:
    """Grid-based pipeline: find OMR page, warp, decode via grid.

    If `keep_images=True`, the result also carries the rendered page and
    warp under private keys (`_img`, `_warped`, `_M`, `_rotation`,
    `_lattice`, `_filled`, `_unclear`) so a caller can draw diagnostics
    without re-rendering. Callers must pop them before serializing.
    """
    from utils import find_omr_pages
    candidates = find_omr_pages(pdf_path)
    if not candidates:
        return {"file": pdf_path, "error": "no OMR page detected"}
    best = None
    for page_idx, score in candidates:
        decoded = read_page_image(render_page(pdf_path, page_idx, dpi=dpi),
                                  details=True)
        if "_warped" not in decoded:
            continue
        img = decoded.pop("_img")
        warped = decoded.pop("_warped")
        M = decoded.pop("_M")
        rotation = decoded.pop("_rotation")
        cand = (page_idx, score, decoded, img, warped, M, rotation)
        if "error" not in decoded and (decoded.get("last_name")
                                       or decoded.get("uf_id")):
            best = cand
            break
        if best is None or ("error" in best[2] and "error" not in decoded):
            best = cand
    if best is None:
        return {"file": pdf_path, "error": "no readable OMR page"}
    page_idx, score, decoded, img, warped, M, rotation = best
    lattice = decoded.pop("_lattice", None)
    filled = decoded.pop("_filled", [])
    unclear = decoded.pop("_unclear", [])
    out = {
        "file": pdf_path,
        "omr_page": page_idx,
        "red_score": round(score, 4),
        **decoded,
    }
    if keep_images:
        out.update(_img=img, _warped=warped, _M=M, _rotation=rotation,
                   _lattice=lattice, _filled=filled, _unclear=unclear)
    return out


def process_pdf(pdf_path: str, template: dict, dpi: int = 300,
                annotate_to: str | None = None) -> dict:
    """Find the OMR page in pdf_path, read it, return decoded result."""
    from utils import find_omr_pages
    candidates = find_omr_pages(pdf_path)
    if not candidates:
        return {"file": pdf_path, "error": "no OMR page detected"}
    # Front side has UF_ID; if multiple red pages, pick the one whose warp
    # successfully reads a UF_ID + LAST_NAME (front, not back).
    best = None
    for page_idx, score in candidates:
        img = render_page(pdf_path, page_idx, dpi=dpi)
        warped = warp_omr(img)
        if warped is None:
            continue
        # Detect this scan's own timing-mark stripes and re-anchor row Ys.
        # Only use stripes when we get roughly the expected count at
        # uniform spacing — otherwise the noise from over- or under-
        # detection would corrupt the row positions.
        quad = find_form_quad(img)
        form_top_y = None
        if quad is not None:
            from utils import order_quad
            ordered = order_quad(quad)
            form_top_y = float(min(ordered[0][1], ordered[1][1]))
        stripes_raw = (detect_timing_marks(img, form_top_y=form_top_y)
                       if quad is not None else [])
        # detect_timing_marks now returns exactly EXPECTED_STRIPES positions
        # (or empty if the fit failed), so no further filtering is needed.
        stripe_canon = (map_stripes_to_canonical(stripes_raw, quad)
                        if quad is not None and len(stripes_raw) == EXPECTED_STRIPES
                        else None)
        per_scan_tpl = refit_template(warped, template, stripe_canon)
        decoded = read_omr(warped, per_scan_tpl, refit=False)
        if decoded.get("last_name") or decoded.get("uf_id"):
            best = (page_idx, score, warped, decoded, per_scan_tpl)
            break
        if best is None:
            best = (page_idx, score, warped, decoded, per_scan_tpl)
    if best is None:
        return {"file": pdf_path, "error": "no readable OMR page"}
    page_idx, score, warped, decoded, used_tpl = best
    if annotate_to:
        cv2.imwrite(annotate_to, annotate(warped, used_tpl, decoded))
    return {
        "file": pdf_path,
        "omr_page": page_idx,
        "red_score": round(score, 4),
        **decoded,
    }
