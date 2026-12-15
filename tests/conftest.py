"""Shared test setup.

Every test runs with the network blocked: any attempt to open a socket,
resolve a host name or connect raises. Scans hold student records (FERPA),
so the reader must work entirely offline; a test that reaches for the
network fails loudly instead of quietly sending data somewhere.
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (ROOT, TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class NetworkAccessBlocked(RuntimeError):
    pass


def _blocked(*_args, **_kwargs):
    raise NetworkAccessBlocked(
        "network access attempted during a test; the OMR pipeline must run "
        "entirely offline")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block all network access for every test."""
    class _NoSocket(socket.socket):
        def connect(self, *a, **k):
            _blocked()

        def connect_ex(self, *a, **k):
            _blocked()

        def sendto(self, *a, **k):
            _blocked()

    monkeypatch.setattr(socket, "socket", _NoSocket)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(socket, "gethostbyname", _blocked)
    yield
