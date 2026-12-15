# OMR — UF Form LR1 scantron reader

Reads scanned exam PDFs that include a [UF Form LR1](https://drc.dso.ufl.edu/)
scantron sheet, finds the OMR page inside each PDF, deskews it, locates every
bubble using the form's printed fiducials and timing stripes (no per-scan
template needed), and decodes every field — last name, FI / MI, UF ID,
section, test form code, all 80 answers — into JSON. A second tool exports
the JSON to a fixed-width SDF file for flexam.

**Everything runs on your own computer.** No scan, name, ID or answer is
ever sent over the network: the code has no network access, and the test
suite checks that (see [Privacy](#privacy)).

## Quick start

### One-shot: directory of raw scanned PDFs → single SDF

The simplest path. Works on raw DRC bulk-scan PDFs (each PDF can be
multi-page, the OMR page is auto-detected by red-pixel density):

```bash
# 1. clone + install (one-time)
git clone https://github.com/sgnoohc/uf-scantron-omr.git
cd uf-scantron-omr
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. PDF directory → flexam-ready SDF (one command)
python3 pdf_to_sdf.py /path/to/scans/ /path/to/out.sdf
```

On **Windows** (PowerShell or Command Prompt; install Python from
python.org first):

```bat
git clone https://github.com/sgnoohc/uf-scantron-omr.git
cd uf-scantron-omr
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python pdf_to_sdf.py C:\path\to\scans C:\path\to\out.sdf
```

That's it. The SDF is sorted by LAST_NAME, fixed-width 116 cols/line,
CRLF terminated, ready for flexam.

Optionally also dump a combined JSON for inspection:

```bash
python3 pdf_to_sdf.py /path/to/scans/ out.sdf --save-json out.json
```

### Step-by-step (for QA / inspection)

If you want to spot-check before committing to the SDF, run the steps
individually:

```bash
# A. extract per-PDF JSON next to each PDF
python3 omr.py /path/to/scans/

# B. render an annotated PDF — every page shows detected fills as green
#    rings (and unclear marks as orange rings) on the original scan, with
#    a sidebar listing all decoded fields
python3 annotate_omr.py /path/to/scans/ /path/to/annotated.pdf

# C. fold the JSONs into the flexam SDF
python3 to_sdf.py /path/to/scans/ /path/to/out.sdf
```

---

## Output format

```json
{
  "file": "exam.pdf",
  "omr_page": 2,
  "red_score": 0.108,
  "last_name": "EXAMPLE",
  "first_initial": "X",
  "middle_initial": null,
  "test_form_code": "A",
  "uf_id": "12345678",
  "section": null,
  "answers": {"1": "C", "2": "D", "3": "B", "4": "C", ..., "80": "B"},
  "review": []
}
```

- Unfilled bubble → `null`.
- Multiple bubbles in one row → list, e.g. `"5": ["A", "C"]`.
- `omr_page` is the 0-indexed page in the source PDF.
- `review` lists the marks a person should look at before grading, e.g.
  `["Q12", "uf_id digit 3"]`: a faint or partly erased fill, a smudge
  next to a fill, or two bubbles filled. `"sheet: no clear pencil marks"`
  means the whole sheet looked blank (pencil too light, pen, or truly
  blank); `"sheet: scan too poor to read reliably"` means the scan is so
  blurred or noisy that no mark on it can be trusted. An empty list means every mark was clear. `pdf_to_sdf.py` prints
  these as `CHECK:` lines and circles them in orange in the check PDFs.

---

## Prerequisites

| | |
|---|---|
| Python | 3.10+ |
| OS | macOS, Linux, Windows (tested on all three for every change) |
| Disk | ~70 MB for Python deps |
| System packages | none — PyMuPDF and `opencv-python-headless` ship their own libs |

Install: `pip install -r requirements.txt` (PyMuPDF, opencv-python-headless, numpy).

Alternatives:
- `make venv && source .venv/bin/activate` — one-shot venv setup
- `make install` — user-site `pip install --user`
- `make docker && make run DIR=/path/to/scans` — fully isolated container,
  run with no network access at all (`--network none`)

---

## CLI reference

### `pdf_to_sdf.py` — one-shot end-to-end pipeline

```
python3 pdf_to_sdf.py <input_dir> <output.sdf>
                      [--layout sdf_layout.json]
                      [--sort last_name|uf_id|file|none]
                      [--save-json PATH]
                      [--annot-dir DIR | --no-annotate]
                      [--ext .pdf] [--dpi 300]
```

| flag | default | meaning |
|---|---|---|
| `<input_dir>` | required | directory of scanned PDFs (or single PDF) |
| `<output.sdf>` | required | path to write the combined SDF |
| `--layout` | `./sdf_layout.json` | column layout for the SDF |
| `--sort` | `last_name` | record ordering |
| `--save-json` | unset | also dump combined JSON to this path |
| `--annot-dir` | `<sdf_stem>_annotated/` | where to write one `<scan>.annot.pdf` diagnostic per scan (the bubble grid that was read, green rings on filled bubbles, orange rings on marks to check, decoded-field sidebar) |
| `--no-annotate` | off | skip the diagnostic PDFs |
| `--ext` | `.pdf` | file extension to scan for |
| `--dpi` | `300` | rasterization DPI |

Records that fail OMR detection are reported as `[SKIP]` and left out of
the SDF (so the SDF only contains usable rows). Sheets with unclear marks
are written to the SDF as read, and listed with a `CHECK:` line naming
the questions or fields to look at.

### `omr.py` — extract OMR data to JSON

```
python3 omr.py <input> [--out FILE] [--ext .pdf] [--dpi 300]
                       [--legacy-template] [--template PATH]
                       [--annotate DIR]
```

| flag | default | meaning |
|---|---|---|
| `<input>` | required | PDF file or directory (recursed) |
| `--out FILE` | unset | write one combined JSON; otherwise `<stem>.omr.json` next to each PDF |
| `--ext` | `.pdf` | extension when `<input>` is a directory |
| `--dpi` | `300` | rasterization DPI |
| `--legacy-template` | off | use the old per-scan template-fit reader (default is the fiducial grid reader) |
| `--template PATH` | `./template.json` | only used with `--legacy-template` |
| `--annotate DIR` | unset | save canonical-warp PNGs (legacy reader only) |

### `annotate_omr.py` — visualize the read

```
python3 annotate_omr.py <input> <output.pdf>
                        [--combined | --per-pdf] [--ext .pdf] [--dpi 300]
```

Produces a multi-page PDF where each page shows the original scan with:
- Blue lines through every bubble row (47, one per timing stripe) and
  every bubble column (28): the grid the reader actually used
- Green rings around every bubble identified as filled
- Orange rings around marks listed under `review`
- A right-side sidebar listing the decoded fields (last_name, FI, MI, UFID,
  section, form code, all 80 answers) and the marks to check

Use this to spot-check accuracy. Misreads are visually obvious.

### `to_sdf.py` — JSON → flexam SDF

```
python3 to_sdf.py <json_dir> <out.sdf> [--layout sdf_layout.json]
                                       [--sort last_name|uf_id|file|none]
```

Folds every `*.omr.json` in `<json_dir>` into one fixed-width text file (CRLF
line endings, 116 cols/line). Default layout (edit `sdf_layout.json` to
change):

| cols | content |
|---|---|
| 0-11 | LAST_NAME (left-aligned) |
| 12 | FI |
| 13 | MI |
| 14-21 | UF_ID (right-aligned) |
| 30-34 | answers Q76-Q80 |
| 35-44 | answers Q1-Q10 |
| 46-55 | answers Q11-Q20 |
| 78-87 | answers Q21-Q30 |
| 111-115 | answers Q31-Q35 |

Encoding: A=1, B=2, C=3, D=4, E=5. Blank = space, ambiguous (multiple bubbles
in one row) = `*`.

### `extract_omr.py` — pre-extract OMR pages from each PDF

```
python3 extract_omr.py <input_dir> <output_dir> [--front-only]
                                                [--threshold 0.02] [--ext .pdf]
```

For each input PDF, finds the page(s) above the red-pixel density threshold
and writes a smaller per-student PDF containing just those pages. Useful as
a pre-processing step when the source PDFs are large multi-page scans.

---

## How it works

The reader (`reader.process_pdf_grid`, with the geometry in `grid.py`):

1. **Find the answer sheet.** Every page is rendered at low DPI and
   white-balanced; the page with the most red ink (the form is printed in
   red) is the sheet.
2. **Straighten it.** The red form outline gives its four corners, padded
   on all sides so the timing stripes are never cut off, and the sheet is
   warped to a canonical 1200×1800 image. A sheet fed sideways or upside
   down is turned upright by checking where the black fiducial squares
   and timing stripes are.
3. **Find the black marks.** The 4 fiducial squares on top are found by
   their 1 : 18 : 2 spacing; the 47 timing stripes are followed down the
   left margin from there and numbered one by one, so a missing or extra
   stripe cannot shift the rows. Black is told from red by colour, so dark
   red ink is never mistaken for a stripe.
4. **Fit the bubble grid.** A first grid comes from the stripes (rows) and
   fiducials (columns). It is then refined with a perspective fit to the
   printed red bubble outlines, which corrects tilt, bowing and
   perspective. Each refinement must still pass through the black marks
   and stay close to the first grid. Finally the grid is checked against
   the pencil marks themselves: if many filled-looking marks are not on a
   bubble, the sheet is reported as an error instead of being misread.
5. **Score each bubble** by how much darker it is than the paper around
   it, in the red channel (red ink is almost invisible there, and pencil
   is dark). Scores are scaled to this sheet: 0 is its typical empty
   bubble and 1 its typical filled one. This copes with light or dark
   pencil, faded or dark ink and over- or under-exposed scans.
6. **Decode the fields** (`reader.GRID_LAYOUT`): one answer per question,
   one letter or digit per name, ID and section column, and list for
   `review` every decision a person should look at.

---

## Form layout reference

In stripe-row indices (i = 0 is the topmost timing-stripe row):

| stripe i | content | columns (form-unit k) |
|---|---|---|
| 2 | TEST_FORM_CODE (A B C D E) | 24-28 |
| 4-30 | LAST_NAME / FI / MI (WRITE row + A-Z) | 1-12 / 13 / 14 |
| 4-13 | answers Q1-Q10 | 17-21 (left) |
| 4-13 | answers Q41-Q50 | 24-28 (right) |
| 15-24 | answers Q11-Q20 / Q51-Q60 | 17-21 / 24-28 |
| 26-35 | answers Q21-Q30 / Q61-Q70 | 17-21 / 24-28 |
| 34-43 | UF_ID (digits 0-9 top-to-bottom) | 1-8 |
| 34-43 | SECTION (digits 0-9) | 11-14 (column 9 is an unused spare) |
| 37-46 | answers Q31-Q40 / Q71-Q80 | 17-21 / 24-28 |

This layout is encoded in `reader.GRID_LAYOUT`. Edit it to support different
form variants.

---

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `no OMR page detected` | scantron not the dominant red-ink page | lower threshold in `utils.find_omr_pages` |
| `CHECK: Q12, uf_id digit 3` | faint, erased, smudged or doubled marks | look at the orange rings in the check PDF and fix the SDF row by hand if needed |
| `CHECK: sheet: no clear pencil marks` | sheet is blank, filled in pen, or pencil far too light | read it by hand |
| `CHECK: sheet: scan too poor to read reliably` | very blurry, noisy, low-resolution or low-contrast scan | re-scan (colour, 300 dpi), or read it by hand |
| `fiducial squares not found` / `timing stripes and fiducials do not agree` | top or left edge of the form cut off, or a very poor scan | re-scan with the whole sheet visible |
| `pencil marks do not sit on the bubble grid` | the grid could not be fitted reliably (very poor scan) | re-scan; the reader refuses to guess |
| LAST_NAME has trailing underscores | student wrote a shorter name | not a bug — `_` denotes blank columns |
| LAST_NAME has LEADING underscores | student right-justified the name (e.g. a 6-letter name in cols 7-12) | not a bug |
| UF_ID partial (`12_4567_`) | student left bubbles unfilled in those columns | spot-check via `annotate_omr.py` to confirm |
| Faintly-marked scan reads as None | very light pencil pressure | such marks are listed under `review`; check them in the check PDF |
| Multiple bubbles flagged in a column | student bubbled two answers | `decode_column_winner` returns `None` → underscore in output, and the column is listed under `review` |
| Wrong digit shifted by ±1 | `GRID_LAYOUT` row range off by one | check stripe-row mapping for the affected region |

---

## Repo layout

```
omr/
├── pdf_to_sdf.py         # CLI: PDF dir → single SDF (one-shot pipeline)
├── omr.py                # CLI: PDFs → .omr.json (intermediate step)
├── annotate_omr.py       # CLI: PDFs → annotated debug PDF (QA)
├── to_sdf.py             # CLI: .omr.json dir → fixed-width SDF
├── extract_omr.py        # CLI: pull OMR pages out of multi-page PDFs
├── reader.py             # grid reader (read_omr_grid) + legacy template reader
├── grid.py               # fiducials, timing stripes, bubble-grid fit, bubble scores
├── build_template.py     # legacy template auto-calibration (only needed for --legacy-template)
├── utils.py              # PDF rendering, red-density page pick, deskew, stripe fit
├── sdf_layout.json       # column layout for SDF export
├── template.json         # legacy template (only used by --legacy-template)
├── fiducial_marker.png   # template image for fiducial template-matching fallback
├── tests/                # synthetic-scan test suite (see Testing)
├── .github/workflows/    # runs the tests on Linux, Windows and macOS
├── requirements.txt
├── requirements-dev.txt  # + pytest
├── pytest.ini
├── Makefile              # venv / install / test / docker / run targets
├── Dockerfile
└── README.md
```

---

## Privacy

Scans and their reads are student records (FERPA). This tool:

- **never uses the network.** No module imports anything that can open a
  connection, and nothing calls an online service or AI model.
  `tests/test_local_only.py` checks every source file for that, and runs
  the full command-line pipeline with network access switched off.
  Installing the dependencies (`pip install`) downloads packages; after
  that, the tool runs with the network unplugged.
- **keeps scans out of git.** `.gitignore` covers PDFs, SDFs, JSON reads,
  check PDFs, `data/` and `testdata/`, and the tests fail if any scan or
  read is ever tracked or staged.

The test suite uses only synthetic sheets generated on the fly, so the
automatic test runs on GitHub never see real data.

What the tool cannot control: keep scans and outputs out of folders
synced to the cloud (iCloud Desktop & Documents, OneDrive, Dropbox,
Google Drive), and don't open them with online or AI tools, including AI
coding assistants: anything such a tool reads is sent to its servers.

---

## Testing

```bash
make test            # or: pip install -r requirements-dev.txt && python -m pytest
```

About 130 tests, ~1 minute. `tests/synth.py` draws a synthetic sheet in
the same layout as Form LR1 with random names, IDs and answers. It then
"scans" it with the problems real scans have. The reader must get every
field right:

- **Orientation and geometry:** fed sideways or upside down, skewed up to
  10°, perspective, reduced or enlarged copies, A4 paper, sheets cut off
  at the glass edge, gray or black scanner lids, a sheet inside a
  multi-page exam.
- **Image quality:** 100–300 dpi, heavy JPEG, noise, blur, dark,
  washed-out or low-contrast scans, yellowed paper.
- **Ink and pencil:** dark or faded red ink, light or partial pencil,
  eraser smudges, red-pen grading marks, double marks.
- **Random combinations:** several of the above at once.
- **Harsh scans,** far worse than any scanner should produce: the reader
  may fail on these, but it must never be silently wrong. Every wrong
  field must be listed under `review`, or the sheet must come back as an
  error.
- **Offline and privacy checks:** see Privacy above.

To also check real scans, put them in `testdata/` (gitignored), each
`<name>.pdf` next to a `<name>.expected.json` with what a person read off
the sheet (`{"last_name": "...", "uf_id": "...", "answers": {"1": "A"}}`).
`tests/test_local_scans.py` reads each one, plus turned and skewed copies
made in memory. Set `OMR_TESTDATA` to use another folder.

To look at a synthetic scan:
`python3 tests/synth.py --help`.

---

## Caveats

- **Look at the `review` list before grading.** Marks listed there were
  not clear enough to read with confidence. Flip through the check PDFs
  for a large batch anyway.
- **Colour scans only.** Pencil is told apart from the printed red form
  by colour, so black-and-white scans are not supported.
- **The fiducial grid assumes a 4-fiducial UF Form LR1.** Other scantron
  forms need their own column-anchor strategy.
- **Sheets past saving** (top or left margin cut off, extreme blur or
  noise) are reported as errors rather than guessed at.

---

## License

MIT — see [LICENSE](./LICENSE).
