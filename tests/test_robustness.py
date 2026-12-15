"""The reader must decode a sheet exactly, however it was scanned.

Each case renders a random synthetic sheet (tests/synth.py), "scans" it
under one condition, writes the PDF to a temporary directory and checks
every decoded field — name, initials, UF ID, section, test form code and
all 80 answers — against what was bubbled.
"""
from __future__ import annotations

import numpy as np
import pytest

import synth
from synth import Ink, Scan
from reader import process_pdf_grid

DARK_INK = Ink(red=(45, 35, 170))        # saturated, dark red print
FADED_INK = Ink(red=(150, 150, 240), shade=(235, 235, 252))
GRAY_LID = dict(background=(185, 185, 190), streaky_background=True)

CASES = {
    "clean": (Scan(), None),
    # Placement on the scanner glass.
    "skew_+2deg": (Scan(angle_deg=2.0), None),
    "skew_-2deg": (Scan(angle_deg=-2.0), None),
    "skew_+4deg": (Scan(angle_deg=4.0), None),
    "skew_-4deg": (Scan(angle_deg=-4.0), None),
    "upside_down": (Scan(cardinal=180), None),
    "upside_down_skewed": (Scan(cardinal=180, angle_deg=1.5), None),
    "rotated_90": (Scan(cardinal=90), None),
    "rotated_270": (Scan(cardinal=270), None),
    "rotated_90_skewed": (Scan(cardinal=90, angle_deg=-2.0), None),
    "perspective": (Scan(perspective=0.008), None),
    "corner_of_glass_gray_lid": (Scan(offset_in=(0.0, 0.0), **GRAY_LID), None),
    "cut_off_at_page_edge": (Scan(offset_in=(-0.05, -0.08)), None),
    "gray_lid_skewed": (Scan(angle_deg=-2.5, **GRAY_LID), None),
    # Size and resolution.
    "reduced_copy_70pct": (Scan(sheet_scale=0.7), None),
    "enlarged_120pct": (Scan(sheet_scale=1.2), None),
    "dpi_200": (Scan(dpi=200), None),
    "dpi_150": (Scan(dpi=150), None),
    "a4_page": (Scan(page_in=(8.27, 11.69)), None),
    # Print and pencil.
    "dark_saturated_ink": (Scan(), DARK_INK),
    "dark_ink_gray_lid_corner": (Scan(offset_in=(0.0, 0.0), **GRAY_LID),
                                 DARK_INK),
    "faded_pink_ink": (Scan(), FADED_INK),
    "light_pencil": (Scan(), Ink(pencil=135)),
    "partial_fills": (Scan(), Ink(pencil_cover=0.75)),
    # Exposure and image quality.
    "dark_scan": (Scan(gamma=1.8), None),
    "washed_out_scan": (Scan(gamma=0.55), None),
    "low_contrast": (Scan(contrast=0.6), None),
    "underexposed": (Scan(brightness=-45), None),
    "yellowed_paper": (Scan(color_gain=(0.80, 0.93, 1.0)), None),
    "noisy": (Scan(noise_sigma=14), None),
    "blurry": (Scan(blur_sigma=1.6), None),
    "jpeg_q30": (Scan(jpeg_quality=30), None),
    "low_dpi_jpeg_noisy": (Scan(dpi=150, jpeg_quality=50, noise_sigma=6),
                           None),
    "black_scanner_lid": (Scan(background=(20, 20, 20)), None),
    "black_lid_upside_down": (Scan(background=(20, 20, 20), cardinal=180,
                                   angle_deg=-1.0), None),
    "skew_+7deg": (Scan(angle_deg=7.0), None),
    "skew_-7deg_rotated_270": (Scan(angle_deg=-7.0, cardinal=270), None),
    "dpi_100": (Scan(dpi=100), None),
    "jpeg_q15": (Scan(jpeg_quality=15), None),
    "erasure_smudges": (Scan(), Ink(erasures=25)),
    "red_pen_grading": (Scan(), Ink(red_pen=True)),
    # Several pages per PDF.
    "sheet_inside_exam": (Scan(pages_before=3, pages_after=2), None),
}


def _read(tmp_path, rec, scan, ink, seed):
    pdf = synth.make_pdf(tmp_path / "scan.pdf", rec, scan, ink, seed=seed)
    return process_pdf_grid(str(pdf))


# Cases where listing a few marks for review is right: eraser smudges
# really are ambiguous to a reader that only sees the scan.
MAY_ASK_FOR_REVIEW = {"erasure_smudges"}


@pytest.mark.parametrize("name", list(CASES))
def test_scan_condition(tmp_path, name):
    scan, ink = CASES[name]
    seed = sum(map(ord, name))
    rec = synth.random_record(np.random.default_rng(seed))
    result = _read(tmp_path, rec, scan, ink, seed)
    assert synth.compare(result, rec) == []
    assert result["omr_page"] == scan.pages_before
    if name not in MAY_ASK_FOR_REVIEW:
        # A sheet the reader got right should not cry wolf either.
        assert result["review"] == []


@pytest.mark.parametrize("cardinal", [0, 90, 180, 270])
@pytest.mark.parametrize("angle", [-10, -5, 0, 5, 10])
def test_any_rotation(tmp_path, cardinal, angle):
    """Sheets fed sideways or upside down, and crooked by up to 10°."""
    seed = 7 * cardinal + angle + 500
    rec = synth.random_record(np.random.default_rng(seed))
    result = _read(tmp_path, rec, Scan(cardinal=cardinal, angle_deg=angle),
                   None, seed)
    assert synth.compare(result, rec) == []
    assert result["review"] == []


def random_scan(rng: np.random.Generator) -> tuple[Scan, Ink]:
    """A plausible bad day at the scanner: several defects at once."""
    scan = Scan(
        dpi=int(rng.choice([150, 200, 300])),
        sheet_scale=float(rng.uniform(0.8, 1.1)),
        angle_deg=float(rng.uniform(-3, 3)),
        cardinal=int(rng.choice([0, 0, 90, 180, 270])),
        perspective=float(rng.uniform(0, 0.005)),
        gamma=float(rng.uniform(0.7, 1.4)),
        contrast=float(rng.uniform(0.75, 1.1)),
        brightness=float(rng.uniform(-20, 15)),
        color_gain=tuple(float(g) for g in rng.uniform(0.88, 1.0, 3)),
        blur_sigma=float(rng.uniform(0, 1.0)),
        noise_sigma=float(rng.uniform(0, 8)),
        jpeg_quality=int(rng.choice([0, 40, 75])) or None,
    )
    if rng.random() < 0.4:
        scan.background = (185, 185, 190)
        scan.streaky_background = True
    gray = float(rng.uniform(0, 1))
    ink = Ink(
        red=(int(45 + 100 * gray), int(35 + 110 * gray), int(170 + 70 * gray)),
        pencil=int(rng.uniform(40, 120)),
        pencil_cover=float(rng.uniform(0.85, 1.0)),
    )
    return scan, ink


@pytest.mark.parametrize("seed", range(12))
def test_random_combined_defects(tmp_path, seed):
    rng = np.random.default_rng(1000 + seed)
    rec = synth.random_record(rng)
    scan, ink = random_scan(rng)
    result = _read(tmp_path, rec, scan, ink, seed)
    assert synth.compare(result, rec) == [], scan


def harsh_scan(rng: np.random.Generator) -> tuple[Scan, Ink]:
    """Worse than any scanner should produce: everything at once, often
    far past what can be read with certainty."""
    scan = Scan(
        dpi=int(rng.choice([100, 150, 200, 300])),
        sheet_scale=float(rng.uniform(0.65, 1.25)),
        angle_deg=float(rng.uniform(-8, 8)),
        cardinal=int(rng.choice([0, 90, 180, 270])),
        perspective=float(rng.uniform(0, 0.012)),
        gamma=float(rng.uniform(0.5, 2.0)),
        contrast=float(rng.uniform(0.55, 1.2)),
        brightness=float(rng.uniform(-50, 25)),
        color_gain=tuple(float(g) for g in rng.uniform(0.75, 1.0, 3)),
        blur_sigma=float(rng.uniform(0, 2.0)),
        noise_sigma=float(rng.uniform(0, 18)),
        jpeg_quality=int(rng.choice([0, 15, 30, 60])) or None,
        background=tuple(int(v) for v in rng.choice(
            [[255, 255, 255], [185, 185, 190], [20, 20, 20]])),
        streaky_background=bool(rng.random() < 0.4),
    )
    gray = float(rng.uniform(0, 1))
    ink = Ink(
        red=(int(40 + 115 * gray), int(30 + 120 * gray),
             int(165 + 80 * gray)),
        pencil=int(rng.uniform(40, 145)),
        pencil_cover=float(rng.uniform(0.7, 1.0)),
        erasures=int(rng.integers(0, 20)),
        red_pen=bool(rng.random() < 0.3),
    )
    return scan, ink


@pytest.mark.parametrize("seed", range(16))
def test_harsh_scan_is_never_silently_wrong(tmp_path, seed):
    """On a terrible scan the reader may fail or be unsure, but it must
    say so: every field it gets wrong must be listed under "review", or
    the sheet must come back with an error. Never a quiet wrong grade."""
    rng = np.random.default_rng(5000 + seed)
    rec = synth.random_record(rng, multi_marks=int(rng.integers(0, 3)))
    scan, ink = harsh_scan(rng)
    result = _read(tmp_path, rec, scan, ink, seed)
    if "error" not in result:
        assert synth.unflagged(result, rec) == [], scan


def test_multiple_marks_are_reported(tmp_path):
    """A question with two bubbles filled comes back as a list, and is
    listed for review."""
    rng = np.random.default_rng(7)
    rec = synth.random_record(rng, multi_marks=4)
    result = _read(tmp_path, rec, Scan(angle_deg=1.0), None, 7)
    assert synth.compare(result, rec) == []
    doubled = {f"Q{q}" for q, v in rec.answers.items()
               if isinstance(v, list)}
    assert len(doubled) == 4
    assert doubled == set(result["review"])


@pytest.mark.parametrize("pencil,cover", [(185, 0.45), (200, 0.35)])
def test_too_faint_pencil_is_flagged(tmp_path, pencil, cover):
    """Pencil so light it can barely be seen: never read as blank answers
    without saying so."""
    rng = np.random.default_rng(13)
    rec = synth.random_record(rng)
    result = _read(tmp_path, rec, Scan(), Ink(pencil=pencil,
                                               pencil_cover=cover), 13)
    assert result["review"]
    assert synth.unflagged(result, rec) == []


def test_no_answer_sheet(tmp_path):
    """A PDF without an answer sheet is reported, not guessed at."""
    page = synth.text_page(Scan(), np.random.default_rng(0))
    pdf = synth.write_pdf([page, page], 300, tmp_path / "essay.pdf")
    result = process_pdf_grid(str(pdf))
    assert "error" in result


def test_blank_sheet_reads_blank(tmp_path):
    """Nothing filled in: every field blank, and the sheet is listed for a
    person to look at (blank, pen, or pencil too light to see)."""
    rec = synth.Record(None, None, None, None, None, None,
                       {str(q): None for q in range(1, 81)})
    result = _read(tmp_path, rec, Scan(), None, 3)
    assert synth.compare(result, rec) == []
    assert result["review"] == ["sheet: no clear pencil marks"]


def test_full_name_and_all_answers(tmp_path):
    rng = np.random.default_rng(11)
    rec = synth.random_record(rng, blank_rate=0.0)
    rec.last_name = "ABCDEFGHIJKL"
    rec.middle_initial = "Z"
    result = _read(tmp_path, rec, Scan(angle_deg=-1.0), DARK_INK, 11)
    assert synth.compare(result, rec) == []


@pytest.mark.xfail(reason="black-and-white scans are not supported: the "
                          "reader tells pencil from the printed form by its "
                          "red colour", strict=False)
def test_grayscale_scan(tmp_path):
    import cv2
    rng = np.random.default_rng(5)
    rec = synth.random_record(rng)
    pages = synth.scan_sheet(rec, Scan(), None, 5)
    gray = [cv2.cvtColor(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY),
                         cv2.COLOR_GRAY2BGR) for p in pages]
    pdf = synth.write_pdf(gray, 300, tmp_path / "bw.pdf")
    assert synth.compare(process_pdf_grid(str(pdf)), rec) == []
