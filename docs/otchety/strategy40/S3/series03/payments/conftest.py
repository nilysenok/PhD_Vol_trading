from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def s3_adjustment_paths(monkeypatch):
    folder = Path(__file__).parent
    for p in (folder.parents[1],folder.parents[1]/'series02',folder.parent,folder):
        monkeypatch.syspath_prepend(str(p))
