from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def s3_third_paths(monkeypatch):
    folder = Path(__file__).parent
    for p in (folder.parent,folder.parent/'series02',folder):
        monkeypatch.syspath_prepend(str(p))
