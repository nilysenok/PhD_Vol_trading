"""Resolve late imports inside the sixth S3 series when all suites run together."""
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def s3_sixth_paths(monkeypatch):
    folder = Path(__file__).resolve().parent
    for path in (folder.parent, folder.parent/'series02', folder.parent/'series03',
                 folder.parent/'series04', folder.parent/'series05', folder):
        monkeypatch.syspath_prepend(str(path))
