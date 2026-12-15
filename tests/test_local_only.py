"""The reader must work 100% offline and must never publish student data.

Scans and their reads are student records (FERPA): nothing may be sent
over the network, and none of them may end up in this (public) repo.
"""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import synth

ROOT = Path(__file__).resolve().parent.parent

NETWORK_MODULES = (
    "socket", "ssl", "http", "urllib.request", "urllib3", "requests",
    "httpx", "aiohttp", "websocket", "websockets", "ftplib", "smtplib",
    "poplib", "imaplib", "telnetlib", "xmlrpc", "webbrowser", "paramiko",
    "boto3", "botocore", "google.cloud", "azure", "openai", "anthropic",
)


def _source_files() -> list[Path]:
    return sorted(ROOT.glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module
            for alias in node.names:  # from urllib import request
                yield f"{node.module}.{alias.name}"


@pytest.mark.parametrize("path", _source_files(),
                         ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_network_code(path):
    """No module of ours imports anything that can talk to a network."""
    # conftest.py imports socket only to switch it off during tests.
    allowed = {"socket"} if path.name == "conftest.py" else set()
    found = [m for m in _imports(path)
             if any(m == n or m.startswith(n + ".") for n in NETWORK_MODULES)
             and m.split(".")[0] not in allowed]
    assert found == []


BLOCK_NETWORK = textwrap.dedent('''
    import socket

    class NetworkAccessBlocked(RuntimeError):
        pass

    def _blocked(*args, **kwargs):
        raise NetworkAccessBlocked("network access attempted")

    class _NoSocket(socket.socket):
        def __init__(self, *args, **kwargs):
            _blocked()

    socket.socket = _NoSocket
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked
    socket.gethostbyname = _blocked
    socket._omr_blocked = True
''')


def test_command_line_runs_with_network_switched_off(tmp_path):
    """The real command-line tool, in its own process with sockets switched
    off, turns a folder of scans into an SDF, JSON and check PDFs."""
    scans = tmp_path / "scans"
    scans.mkdir()
    rng = np.random.default_rng(3)
    rec = synth.random_record(rng)
    synth.make_pdf(scans / "student.pdf", rec,
                   synth.Scan(cardinal=180, angle_deg=2.0), None, seed=3)

    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(BLOCK_NETWORK, encoding="utf-8")
    # PYTHONIOENCODING=ascii: output must print on any console (Windows
    # code pages, redirected output), not only on UTF-8 terminals.
    env = dict(os.environ, PYTHONPATH=str(guard), PYTHONIOENCODING="ascii")
    check = subprocess.run(
        [sys.executable, "-c",
         "import socket, sys; sys.exit(0 if socket._omr_blocked else 1)"],
        env=env)
    assert check.returncode == 0, "network guard did not load"

    out = tmp_path / "out"
    run = subprocess.run(
        [sys.executable, str(ROOT / "pdf_to_sdf.py"), str(scans),
         str(out / "results.sdf"), "--save-json", str(out / "results.json")],
        env=env, cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "NetworkAccessBlocked" not in run.stdout + run.stderr

    import json
    [read] = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert synth.compare(read, rec) == []
    assert (out / "results.sdf").read_text(encoding="ascii").strip()
    assert (out / "results_annotated" / "student.annot.pdf").exists()


@pytest.mark.parametrize("tool", ["pdf_to_sdf.py", "omr.py", "to_sdf.py",
                                  "annotate_omr.py", "extract_omr.py"])
def test_command_line_help_prints_on_any_console(tool):
    run = subprocess.run([sys.executable, str(ROOT / tool), "--help"],
                         env=dict(os.environ, PYTHONIOENCODING="ascii"),
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "usage:" in run.stdout


def _git(*args: str) -> list[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                         text=True)
    if out.returncode != 0:
        pytest.skip(out.stderr.strip())
    return [line for line in out.stdout.splitlines() if line]


# The only data files that belong in the repo: the form layout, not reads.
ALLOWED_DATA = {"template.json", "sdf_layout.json", "fiducial_marker.png"}
DATA_SUFFIXES = (".pdf", ".sdf", ".json", ".png", ".jpg", ".jpeg", ".tif",
                 ".tiff", ".csv", ".xlsx")


def test_no_scans_or_results_in_git():
    """No scan, read or grade file is tracked or staged. (`git ls-files`
    also lists staged files, so this catches an accidental `git add`.)"""
    tracked = _git("ls-files")
    bad = [f for f in tracked
           if f.lower().endswith(DATA_SUFFIXES)
           and Path(f).name not in ALLOWED_DATA]
    assert bad == []


@pytest.mark.parametrize("name", [
    "scan.pdf", "exam 1/period 3.pdf", "out.sdf", "results.json",
    "results_flexam.json", "x.omr.json", "results_annotated/a.annot.pdf",
    "testdata/scan.expected.json", "data/roster.csv",
])
def test_scans_and_results_are_gitignored(name):
    """Files the tools read or write are ignored by git, so they cannot be
    committed by accident."""
    ignored = _git("check-ignore", "--no-index", name)
    assert ignored == [name]
