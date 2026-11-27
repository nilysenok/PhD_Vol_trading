"""Воспроизведение T3-F3: C2_DEV.md записан раньше, чем F2_h*_table.json пересобраны (DB h = 5, 1 в таблицах) — `--check` давал РАСХОЖДЕНИЕ."""
from __future__ import annotations

import json

from models_v2.gl3v.t3 import c2report


def test_report_equals_rebuild_from_tables():
    assert c2report.MD.read_text() == c2report.build()


def test_every_table_series_is_in_report():
    txt = c2report.MD.read_text()
    for h in c2report.HS:
        t = json.loads((c2report.DOC / f"F2_h{h}_table.json").read_text())
        for name in t["D1"]:
            assert f"| {name} |" in txt, (h, name)
