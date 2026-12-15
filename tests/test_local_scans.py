"""Optional checks on real scans that stay on this machine.

Real scans are student records, so they are never committed. To use this
test, put scans in `testdata/` (gitignored) or in the folder named by the
OMR_TESTDATA environment variable, each `<name>.pdf` next to a
`<name>.expected.json` that holds what a person read off the sheet, e.g.

    {"last_name": "DOE", "uf_id": "12345678", "answers": {"1": "A"}}

Only the keys in the JSON are compared ("answers" question by question).
Each sheet is also read again after being turned and skewed in memory, so
one real scan checks the reader against many ways of feeding the sheet.
Skipped when there are no such pairs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from reader import process_pdf_grid, read_page_image
from utils import render_page

ROOT = Path(__file__).resolve().parent.parent
TESTDATA = Path(os.environ.get("OMR_TESTDATA", ROOT / "testdata"))


def _pairs() -> list[tuple[Path, Path]]:
    if not TESTDATA.is_dir():
        return []
    pairs = []
    for exp in sorted(TESTDATA.glob("*.expected.json")):
        pdf = exp.with_name(exp.name[: -len(".expected.json")] + ".pdf")
        if pdf.exists():
            pairs.append((pdf, exp))
    return pairs


PAIRS = _pairs()
pytestmark = pytest.mark.skipif(
    not PAIRS, reason=f"no real scans with .expected.json in {TESTDATA}")


def _mismatches(read: dict, expected: dict) -> list[str]:
    bad = []
    for key, want in expected.items():
        if key == "answers":
            got_all = read.get("answers") or {}
            for q, a in want.items():
                if got_all.get(q) != a:
                    bad.append(f"Q{q}: read {got_all.get(q)!r}, "
                               f"expected {a!r}")
        elif read.get(key) != want:
            bad.append(f"{key}: read {read.get(key)!r}, expected {want!r}")
    return bad


def _ids(pairs):
    # Index only: file names of real scans often hold a student's name.
    return [f"scan{i}" for i in range(len(pairs))]


@pytest.mark.parametrize("pdf,exp", PAIRS, ids=_ids(PAIRS))
def test_real_scan(pdf, exp):
    expected = json.loads(exp.read_text(encoding="utf-8"))
    read = process_pdf_grid(str(pdf))
    assert "error" not in read, read.get("error")
    assert _mismatches(read, expected) == []


def _turn(img: np.ndarray, quarter: int, angle: float,
          scale: float) -> np.ndarray:
    img = np.ascontiguousarray(np.rot90(img, quarter))
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    if angle:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))
    return img


TURNS = [(1, 0, 1), (2, 0, 1), (3, 0, 1), (0, 4, 1), (0, -4, 1),
         (2, 3, 1), (0, 0, 0.6), (1, -2, 0.7)]


@pytest.mark.parametrize("quarter,angle,scale", TURNS)
@pytest.mark.parametrize("pdf,exp", PAIRS, ids=_ids(PAIRS))
def test_real_scan_turned(pdf, exp, quarter, angle, scale):
    expected = json.loads(exp.read_text(encoding="utf-8"))
    page = process_pdf_grid(str(pdf)).get("omr_page", 0)
    img = _turn(render_page(str(pdf), page, dpi=300), quarter, angle, scale)
    read = read_page_image(img)
    assert "error" not in read, read.get("error")
    assert _mismatches(read, expected) == []
