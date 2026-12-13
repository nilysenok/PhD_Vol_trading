"""RED2: путь относительно корня проекта не выводится через resolve() файла данных (данные-ссылка на каталог вне корня)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.t2tab import src as t2src
from models_v2.gl3v.tab3 import load as t3load
from models_v2.gl3v.tab3 import spec as t3spec


def _tree(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root).mkdir()
    (outside / "T2").mkdir(parents=True)
    (outside / "T2" / "m.json").write_text("{}")
    (root / "data").symlink_to(outside)
    return root, root / "data" / "T2" / "m.json"


def test_t2tab_rel_through_data_symlink(tmp_path, monkeypatch):
    root, f = _tree(tmp_path)
    monkeypatch.setattr(t2src, "ROOT", root)
    assert t2src.rel(f) == "data/T2/m.json"


def test_tab3_rel_through_data_symlink(tmp_path, monkeypatch):
    root, f = _tree(tmp_path)
    monkeypatch.setattr(t3spec, "ROOT", root)
    assert t3load.rel(f) == "data/T2/m.json"


def test_rel_outside_root_still_refused(tmp_path, monkeypatch):
    root, _ = _tree(tmp_path)
    monkeypatch.setattr(t2src, "ROOT", root)
    with pytest.raises(ValueError):
        t2src.rel(tmp_path / "elsewhere.json")
