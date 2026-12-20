"""Scoped import paths also when pytest is run directly inside this folder."""
from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def s3_second_paths(monkeypatch):
    folder = Path(__file__).parent
    monkeypatch.syspath_prepend(str(folder.parent))
    monkeypatch.syspath_prepend(str(folder))
