"""Resolve late imports inside the fifth S3 series when all suites run together."""
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def s3_fifth_paths(monkeypatch):
    folder = Path(__file__).resolve().parent
    for path in (folder.parent, folder.parent/'series02', folder.parent/'series03',
                 folder.parent/'series04', folder):
        monkeypatch.syspath_prepend(str(path))
