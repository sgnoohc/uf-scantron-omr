"""Synthetic UF Form LR1-style answer sheets and a scan simulator.

Everything here is generated from random numbers: no real scan, no student
data. The tests use it to check that the reader decodes a sheet exactly,
however the "scan" was made: skewed, upside down, scaled, offset on the
page, dark/light, noisy, blurred, JPEG-compressed, low-DPI, with dark or
faded red ink, and so on.

Geometry is expressed in canonical units (cu): the coordinate system of the
1200x1800 canonical warp. The bubble lattice was measured on a real LR1:

    column k  →  x = COL_X0 + k * COL_PITCH
    stripe i  →  y = ROW_Y0 + i * ROW_PITCH

and the printed fields sit on that lattice as follows

    k = 1..12  LAST NAME       i = 4 (blank row), 5..30 = A..Z
    k = 13/14  FI / MI         same rows as LAST NAME
    k = 1..8   UF ID           i = 34..43 = digits 0..9 (k = 9 is a spare column)
    k = 11..14 SECTION         i = 34..43 = digits 0..9
    k = 17..21 Q1-Q40  A..E    i = 4..13, 15..24, 26..35, 37..46
    k = 24..28 Q41-Q80 A..E    same rows; TEST FORM CODE A..E on i = 2
    k = 5..14  SPECIAL CODES   i = 45, 46

Timing stripes run down the left margin (one per i = 0..46) and four black
fiducial squares sit on row i = 0 at k = 2, 3, 21, 23.

Run as a script to write example PDFs for a visual check:

    python3 tests/synth.py /tmp/omr-synth --n 4
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

# ---------------------------------------------------------------- geometry

COL_X0, COL_PITCH = 100.5, 37.76
ROW_Y0, ROW_PITCH = 25.0, 37.0
N_STRIPES = 47

# Pixels per canonical unit for a real-size sheet scanned at 300 dpi.
NATURAL_PX_PER_CU_300DPI = 1.32

# Paper outline in canonical units (x0, y0, x1, y1).
PAPER = (10.0, -25.0, 1240.0, 1905.0)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
CHOICES = "ABCDE"

NAME_COLS = list(range(1, 13))
FI_COL, MI_COL = 13, 14
LETTER_ROW0 = 5               # row of "A"; row 4 is the blank row
UFID_COLS = list(range(1, 9))
UFID_SPARE_COL = 9
SECTION_COLS = [11, 12, 13, 14]
DIGIT_ROW0 = 34               # row of "0"
FORM_CODE_ROW, FORM_CODE_COL0 = 2, 24
SPECIAL_ROWS, SPECIAL_COLS = (45, 46), list(range(5, 15))
ANSWER_BLOCK_ROWS = (4, 15, 26, 37)


def col_x(k: float) -> float:
    return COL_X0 + COL_PITCH * k


def row_y(i: float) -> float:
    return ROW_Y0 + ROW_PITCH * i


def answer_cell(q: int, choice: int) -> tuple[int, int]:
    """(k, i) of answer bubble `choice` (0 = A) for question q (1..80)."""
    block, within = divmod(q - 1, 10)
    k0 = 17 if block < 4 else 24
    return k0 + choice, ANSWER_BLOCK_ROWS[block % 4] + within


# ---------------------------------------------------------------- records

@dataclass
class Record:
    """What a student bubbled. `answers` maps "1".."80" to a letter, a
    list of letters (multiple marks) or None (blank)."""
    last_name: str | None
    first_initial: str | None
    middle_initial: str | None
    uf_id: str | None
    section: str | None
    test_form_code: str | None
    answers: dict = field(default_factory=dict)

    def expected(self) -> dict:
        """The reader's output for this record."""
        return dataclasses.asdict(self)


def random_record(rng: np.random.Generator, blank_rate: float = 0.2,
                  with_section: bool = True,
                  multi_marks: int = 0) -> Record:
    n = int(rng.integers(2, 13))
    name = "".join(rng.choice(list(LETTERS), n))
    answers: dict = {}
    for q in range(1, 81):
        answers[str(q)] = (None if rng.random() < blank_rate
                           else str(rng.choice(list(CHOICES))))
    for q in rng.choice(np.arange(1, 81), multi_marks, replace=False):
        pair = sorted(rng.choice(list(CHOICES), 2, replace=False))
        answers[str(int(q))] = [str(c) for c in pair]
    return Record(
        last_name=name,
        first_initial=str(rng.choice(list(LETTERS))),
        middle_initial=(str(rng.choice(list(LETTERS)))
                        if rng.random() < 0.6 else None),
        uf_id="".join(rng.choice(list(DIGITS), 8)),
        section=("".join(rng.choice(list(DIGITS), 4))
                 if with_section else None),
        test_form_code=(str(rng.choice(list(CHOICES)))
                        if rng.random() < 0.7 else None),
        answers=answers,
    )


def filled_cells(rec: Record) -> list[tuple[int, int]]:
    cells: list[tuple[int, int]] = []
    for j, ch in enumerate(rec.last_name or ""):
        cells.append((NAME_COLS[j], LETTER_ROW0 + LETTERS.index(ch)))
    if rec.first_initial:
        cells.append((FI_COL, LETTER_ROW0 + LETTERS.index(rec.first_initial)))
    if rec.middle_initial:
        cells.append((MI_COL, LETTER_ROW0 + LETTERS.index(rec.middle_initial)))
    for j, d in enumerate(rec.uf_id or ""):
        cells.append((UFID_COLS[j], DIGIT_ROW0 + int(d)))
    for j, d in enumerate(rec.section or ""):
        cells.append((SECTION_COLS[j], DIGIT_ROW0 + int(d)))
    if rec.test_form_code:
        cells.append((FORM_CODE_COL0 + CHOICES.index(rec.test_form_code),
                      FORM_CODE_ROW))
    for q, v in rec.answers.items():
        for c in ([v] if isinstance(v, str) else (v or [])):
            cells.append(answer_cell(int(q), CHOICES.index(c)))
    return cells


# ---------------------------------------------------------------- rendering

@dataclass
class Ink:
    red: tuple = (70, 60, 215)          # BGR of the printed red ink
    shade: tuple = (222, 222, 250)      # pink column shading
    paper: tuple = (252, 252, 252)
    black: tuple = (25, 25, 25)         # stripes / fiducials
    pencil: int = 55                    # gray level of a pencil fill
    pencil_cover: float = 1.0           # radius factor of the fill (<1 = partial)
    erasures: int = 0                   # faint smudges left in empty bubbles
    red_pen: bool = False               # grader's red-pen ticks and a score


class _Canvas:
    def __init__(self, s: float, ink: Ink):
        self.s = s
        x0, y0, x1, y1 = PAPER
        self.w = int(round((x1 - x0) * s))
        self.h = int(round((y1 - y0) * s))
        self.img = np.full((self.h, self.w, 3), ink.paper, np.uint8)

    def p(self, x: float, y: float) -> tuple[int, int]:
        return (int(round((x - PAPER[0]) * self.s)),
                int(round((y - PAPER[1]) * self.s)))

    def rect(self, x0, y0, x1, y1, color, thick=-1):
        t = thick if thick < 0 else max(1, int(round(thick * self.s)))
        cv2.rectangle(self.img, self.p(x0, y0), self.p(x1, y1), color, t,
                      cv2.LINE_AA)

    def line(self, x0, y0, x1, y1, color, thick=2.0):
        cv2.line(self.img, self.p(x0, y0), self.p(x1, y1), color,
                 max(1, int(round(thick * self.s))), cv2.LINE_AA)

    def circle(self, x, y, r, color, thick=-1):
        t = thick if thick < 0 else max(1, int(round(thick * self.s)))
        sh = 4  # sub-pixel precision
        cx = int(round((x - PAPER[0]) * self.s * (1 << sh)))
        cy = int(round((y - PAPER[1]) * self.s * (1 << sh)))
        cv2.circle(self.img, (cx, cy), int(round(r * self.s * (1 << sh))),
                   color, t, cv2.LINE_AA, sh)

    def text(self, s, x, y, height, color, thick=1.0, center=False,
             right=False):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = height * self.s / 22.0
        t = max(1, int(round(thick * self.s)))
        (tw, th), _ = cv2.getTextSize(s, font, scale, t)
        px, py = self.p(x, y)
        if center:
            px, py = px - tw // 2, py + th // 2
        elif right:
            px -= tw
        cv2.putText(self.img, s, (px, py), font, scale, color, t, cv2.LINE_AA)


def render_sheet(rec: Record, px_per_cu: float, ink: Ink | None = None,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw a filled LR1-style sheet (BGR, paper only) at `px_per_cu`."""
    ink = ink or Ink()
    rng = rng or np.random.default_rng(0)
    c = _Canvas(px_per_cu, ink)
    red = ink.red
    half = COL_PITCH / 2 - 0.5

    # Timing stripes and fiducials.
    for i in range(N_STRIPES):
        y = row_y(i)
        c.rect(42, y - 7, 77, y + 7, ink.black)
    for k in (2, 3, 21, 23):
        c.rect(col_x(k) - 16, row_y(0) - 11, col_x(k) + 16, row_y(0) + 11,
               ink.black)

    # Header: title text, red bar.
    c.text("OMR TEST SHEET", 300, 37, 22, red, 2.0)
    c.text("Form T1", 700, 37, 22, red, 2.0)
    c.rect(100, 50, 1182, 73, red)

    # LAST NAME / FI / MI block.
    for k in range(1, 15, 2):
        c.rect(col_x(k) - half, row_y(4) - 18, col_x(k) + half,
               row_y(30) + 18, ink.shade)
    c.rect(115, 80, 648, row_y(30) + 20, red, 2)
    c.text("LAST NAME", 125, 108, 18, red, 1.5)
    c.text("FI", col_x(13) - 9, 108, 16, red, 1.5)
    c.text("MI", col_x(14) - 11, 108, 16, red, 1.5)
    for k in range(1, 15):
        c.rect(col_x(k) - half, row_y(3) - 17, col_x(k) + half,
               row_y(3) + 17, red, 1.5)
    c.line(col_x(12.5), 80, col_x(12.5), row_y(30) + 20, red, 2.5)

    # UF ID and SECTION blocks.
    for k in (1, 3, 5, 7, 9, 11, 13):
        c.rect(col_x(k) - half, row_y(33) + 18, col_x(k) + half,
               row_y(43) + 18, ink.shade)
    c.rect(115, row_y(32) - 18, col_x(9) + 20, row_y(43) + 20, red, 2)
    c.rect(col_x(11) - 20, row_y(32) - 18, col_x(14) + 20, row_y(43) + 20,
           red, 2)
    c.text("UF ID", col_x(4), row_y(32) + 8, 18, red, 1.5)
    c.text("SECTION", col_x(11) - 10, row_y(32) + 8, 18, red, 1.5)
    for k in list(range(1, 10)) + SECTION_COLS:
        c.rect(col_x(k) - half, row_y(33) - 17, col_x(k) + half,
               row_y(33) + 17, red, 1.5)

    # Answer area: divider, headers, numbers.
    c.line(663, 85, 663, 1780, red, 2.5)
    c.text("TEST FORM CODE:", 690, row_y(2) + 8, 18, red, 1.8)
    for b, r0 in enumerate(ANSWER_BLOCK_ROWS):
        for k0 in (17, 24):
            for j, ch in enumerate(CHOICES):
                c.text(ch, col_x(k0 + j), row_y(r0 - 1), 13, red, 1.5,
                       center=True)
            for w in range(10):
                q = (b * 10 + w + 1) + (40 if k0 == 24 else 0)
                c.text(str(q), col_x(k0) - 17, row_y(r0 + w) + 9, 20,
                       red, 2.2, right=True)

    # Special codes.
    c.rect(115, row_y(45) - 20, 648, row_y(46) + 20, red, 2)
    c.text("SPECIAL", 130, row_y(45) + 8, 16, red, 1.5)
    c.text("CODES", 135, row_y(46) + 8, 16, red, 1.5)

    # Bubbles with their printed glyphs.
    def bubble(k, i, glyph):
        x, y = col_x(k), row_y(i)
        c.circle(x, y, 12.0, red, 1.8)
        if glyph:
            c.text(glyph, x, y, 12, red, 1.4, center=True)

    for k in range(1, 15):
        bubble(k, 4, "")
        for j, ch in enumerate(LETTERS):
            bubble(k, LETTER_ROW0 + j, ch)
    for k in UFID_COLS + [UFID_SPARE_COL] + SECTION_COLS:
        for d in range(10):
            bubble(k, DIGIT_ROW0 + d, DIGITS[d])
    for j, ch in enumerate(CHOICES):
        bubble(FORM_CODE_COL0 + j, FORM_CODE_ROW, ch)
    for q in range(1, 81):
        for j in range(5):
            k, i = answer_cell(q, j)
            bubble(k, i, str(j + 1))
    for i in SPECIAL_ROWS:
        for j, k in enumerate(SPECIAL_COLS):
            bubble(k, i, "1234567890"[j])

    # Eraser residue: a faint gray smudge in some EMPTY bubbles.
    filled = set(filled_cells(rec))
    empties = [(k, i) for q in range(1, 81) for j in range(5)
               for (k, i) in [answer_cell(q, j)] if (k, i) not in filled]
    for idx in rng.choice(len(empties), min(ink.erasures, len(empties)),
                          replace=False):
        k, i = empties[int(idx)]
        g = int(rng.uniform(200, 225))
        c.circle(col_x(k) + rng.normal(0, 1.5), row_y(i) + rng.normal(0, 1.5),
                 11.0, (g, g, g))

    # Pencil marks: a slightly off-centre, slightly irregular dark blob.
    for (k, i) in filled_cells(rec):
        x = col_x(k) + rng.normal(0, 1.0)
        y = row_y(i) + rng.normal(0, 1.0)
        r = 12.5 * ink.pencil_cover * rng.uniform(0.92, 1.05)
        g = int(np.clip(ink.pencil + rng.normal(0, 6), 0, 255))
        c.circle(x, y, r, (g, g, g))

    # A grader's red pen: ticks next to answers and a circled score.
    if ink.red_pen:
        pen = (40, 30, 200)
        for q in rng.choice(np.arange(1, 81), 15, replace=False):
            k, i = answer_cell(int(q), 4)
            x, y = col_x(k) + 22, row_y(i)
            c.line(x, y, x + 6, y + 8, pen, 2.0)
            c.line(x + 6, y + 8, x + 18, y - 10, pen, 2.0)
        c.circle(560, 1210, 40, pen, 2.5)
        c.text("87", 535, 1222, 30, pen, 2.5)
    return c.img


# ---------------------------------------------------------------- scanning

@dataclass
class Scan:
    """How the sheet is put through the "scanner"."""
    dpi: int = 300
    page_in: tuple = (8.5, 11.0)
    sheet_scale: float = 1.0           # printed size vs a real LR1
    angle_deg: float = 0.0             # small skew (counter-clockwise)
    offset_in: tuple | None = None     # sheet top-left on the page; None = centred
    cardinal: int = 0                  # 0/90/180/270: page rotation (counter-clockwise)
    perspective: float = 0.0           # corner jitter, fraction of sheet width
    background: tuple = (255, 255, 255)
    streaky_background: bool = False   # gray scanner-lid streaks
    gamma: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0
    color_gain: tuple = (1.0, 1.0, 1.0)  # BGR multipliers (color cast)
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    jpeg_quality: int | None = None
    pages_before: int = 0
    pages_after: int = 0


def place_on_page(sheet: np.ndarray, scan: Scan,
                  rng: np.random.Generator) -> np.ndarray:
    W = int(round(scan.page_in[0] * scan.dpi))
    H = int(round(scan.page_in[1] * scan.dpi))
    if scan.streaky_background:
        base = np.array(scan.background, np.float32)
        rows = rng.normal(0, 6, (H, 1, 1)).astype(np.float32)
        page = np.clip(base + rows + rng.normal(0, 3, (H, W, 3)), 0, 255)
        for _ in range(3):
            y = int(rng.integers(0, H))
            page[y:y + 2] = rng.integers(120, 255, 3)
        page = page.astype(np.uint8)
    else:
        page = np.full((H, W, 3), scan.background, np.uint8)

    h, w = sheet.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if scan.offset_in is None:
        cx, cy = W / 2, H / 2
    else:
        cx = scan.offset_in[0] * scan.dpi + w / 2
        cy = scan.offset_in[1] * scan.dpi + h / 2
    a = np.deg2rad(scan.angle_deg)
    R = np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    dst = (src - [w / 2, h / 2]) @ R.T + [cx, cy]
    if scan.perspective:
        dst = dst + rng.uniform(-1, 1, dst.shape) * scan.perspective * w
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_AREA,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H),
                               flags=cv2.INTER_LINEAR)
    m = (mask.astype(np.float32) / 255.0)[..., None]
    page = (warped * m + page * (1 - m)).astype(np.uint8)

    if scan.cardinal:
        page = np.ascontiguousarray(np.rot90(page, scan.cardinal // 90))
    return page


def degrade(img: np.ndarray, scan: Scan,
            rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    f *= np.float32(scan.color_gain)
    if scan.gamma != 1.0:
        f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** scan.gamma
    f = (f - 128.0) * scan.contrast + 128.0 + scan.brightness
    if scan.blur_sigma:
        f = cv2.GaussianBlur(f, (0, 0), scan.blur_sigma)
    if scan.noise_sigma:
        f += rng.normal(0, scan.noise_sigma, f.shape).astype(np.float32)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if scan.jpeg_quality:
        ok, buf = cv2.imencode(".jpg", out,
                               [cv2.IMWRITE_JPEG_QUALITY, scan.jpeg_quality])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def text_page(scan: Scan, rng: np.random.Generator) -> np.ndarray:
    """A plain exam page (black text, no red) to put around the sheet."""
    W = int(round(scan.page_in[0] * scan.dpi))
    H = int(round(scan.page_in[1] * scan.dpi))
    page = np.full((H, W, 3), 250, np.uint8)
    s = scan.dpi / 300
    for j in range(25):
        y = int((300 + j * 110) * s)
        words = " ".join("x" * int(rng.integers(2, 9)) for _ in range(9))
        cv2.putText(page, words, (int(250 * s), y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1 * s, (30, 30, 30), max(1, int(2 * s)), cv2.LINE_AA)
    return page


def scan_sheet(rec: Record, scan: Scan | None = None, ink: Ink | None = None,
               seed: int = 0) -> list[np.ndarray]:
    """Render `rec` and return the scanned page images (BGR)."""
    scan = scan or Scan()
    rng = np.random.default_rng(seed)
    s = NATURAL_PX_PER_CU_300DPI * scan.dpi / 300.0 * scan.sheet_scale
    sheet = render_sheet(rec, s, ink, rng)
    pages = [text_page(scan, rng) for _ in range(scan.pages_before)]
    pages.append(place_on_page(sheet, scan, rng))
    pages += [text_page(scan, rng) for _ in range(scan.pages_after)]
    return [degrade(p, scan, rng) for p in pages]


def write_pdf(pages: list[np.ndarray], dpi: int, path: str | Path,
              jpeg_quality: int | None = None) -> Path:
    """Embed page images in a PDF at their physical size."""
    path = Path(path)
    doc = fitz.open()
    for img in pages:
        h, w = img.shape[:2]
        page = doc.new_page(width=w / dpi * 72.0, height=h / dpi * 72.0)
        if jpeg_quality:
            ok, buf = cv2.imencode(".jpg", img,
                                   [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        else:
            ok, buf = cv2.imencode(".png", img)
        page.insert_image(page.rect, stream=buf.tobytes())
    doc.save(str(path))
    doc.close()
    return path


def make_pdf(path: str | Path, rec: Record, scan: Scan | None = None,
             ink: Ink | None = None, seed: int = 0) -> Path:
    scan = scan or Scan()
    pages = scan_sheet(rec, scan, ink, seed)
    return write_pdf(pages, scan.dpi, path, scan.jpeg_quality)


def compare(result: dict, rec: Record) -> list[str]:
    """Human-readable list of fields where `result` differs from `rec`."""
    exp = rec.expected()
    bad = []
    for key in ("last_name", "first_initial", "middle_initial", "uf_id",
                "section", "test_form_code"):
        if result.get(key) != exp[key]:
            bad.append(f"{key}: read {result.get(key)!r}, expected {exp[key]!r}")
    got = result.get("answers") or {}
    for q in map(str, range(1, 81)):
        g, e = got.get(q), exp["answers"].get(q)
        if g != e:
            bad.append(f"Q{q}: read {g!r}, expected {e!r}")
    if "error" in result:
        bad.insert(0, f"error: {result['error']}")
    return bad


def unflagged(result: dict, rec: Record) -> list[str]:
    """Mismatches that the reader did NOT list under "review" — the
    silently wrong reads."""
    review = result.get("review") or []
    if any(r.startswith("sheet") for r in review):
        return []  # the whole sheet is listed for a person to read

    def flagged(msg: str) -> bool:
        field = msg.split(":")[0]
        return any(r == field or r.startswith(field + " ") for r in review)

    return [m for m in compare(result, rec) if not flagged(m)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for j in range(args.n):
        rng = np.random.default_rng(j)
        rec = random_record(rng)
        scan = Scan(angle_deg=float(rng.uniform(-3, 3)),
                    cardinal=int(rng.choice([0, 180])))
        p = make_pdf(args.outdir / f"synth_{j}.pdf", rec, scan, seed=j)
        print(p, rec.last_name, rec.uf_id)


if __name__ == "__main__":
    main()
