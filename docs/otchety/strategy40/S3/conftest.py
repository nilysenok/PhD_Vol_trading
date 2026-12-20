"""Resolve mixed against the local verify during S3 tests only."""
from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def local_audit_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
