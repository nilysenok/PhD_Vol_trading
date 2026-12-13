"""Р5-TAB2: генератор целиком — все десять таблиц на месте, --check ловит подмену новых таблиц и новых источников, пустых ключевых ячеек нет."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from models_v2.gl3v.t2tab import build, src

NEW_PINS = ("DATA/SOSTAV_17.csv", "T4/C4/C4_FULL.md", "T1/S/S_CARD.md")
NEW_ABS = ("docs/otchety/m0/inventar.csv", "moex_volatility/results/final/tables/strategies_v3.csv", "moex_volatility/src/data/intraday_features.py")


def _copy(tmp_path: Path) -> Path:
    d = tmp_path / "CH2"
    shutil.copytree(src.OUT, d)
    return d


def _csv(name: str) -> list:
    with open(src.OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_ten_tables_present_and_status_lines():
    names = {p.name for p in src.OUT.glob("2_*.csv")}
    assert {"2_1_vyborka.csv", "2_1_sostav.csv", "2_2_indeksy.csv", "2_3_global.csv", "2_4_makro.csv", "2_5_bloki.csv", "2_5_modeli.csv",
            "2_6_priznaki.csv", "2_7_rv_stat.csv", "2_8_gbm.csv", "2_9_rnn.csv", "2_10_gibrid.csv"} <= names
    assert all(len(_csv(n)) > 3 for n in names)
    md = (src.OUT / "CH2_TABLES.md").read_text(encoding="utf-8")
    assert sum(f"| {k.replace('_', '.')} | готова |" in md for k in build.STATUS) == sum(v[0] == "готова" for v in build.STATUS.values()) == 8


def test_no_empty_key_cells_in_new_columns():
    for name, cols in (("2_2_indeksy.csv", ("known_at_msk", "m0_verdict", "pit_changed")), ("2_3_global.csv", ("availability_check", "m0_verdict")),
                       ("2_4_makro.csv", ("publication_delay", "m0_verdict")), ("2_5_modeli.csv", ("reason",)),
                       ("2_6_priznaki.csv", ("formula", "source"))):
        for r in _csv(name):
            assert all(r[c] for c in cols), (name, r.get("asset") or r.get("feature") or r.get("series_id"))
    assert all(r["composition"] for r in _csv("2_5_modeli.csv") if r["model"] in ("HAR-J", "HAR-C"))


def test_new_sources_are_pinned_in_snapshot():
    pins = json.loads((src.OUT / build.SNAP).read_text())["pins_hard"]
    assert set(NEW_PINS) <= set(pins) and set(NEW_ABS) <= set(pins)


def test_check_catches_tampered_new_table_and_changed_new_source(tmp_path):
    d = _copy(tmp_path)
    f = d / "2_6_priznaki.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("совпало с features_all", "ПОДМЕНА", 1), encoding="utf-8")
    assert any("2_6_priznaki" in m for m in build.check(d))
    d2 = _copy(tmp_path / "b")
    s = json.loads((d2 / build.SNAP).read_text())
    s["pins_hard"]["docs/otchety/m0/inventar.csv"] = "0" * 64
    (d2 / build.SNAP).write_text(json.dumps(s))
    assert any("inventar" in m for m in build.check(d2))
    d3 = _copy(tmp_path / "c")
    (d3 / "2_1_sostav.csv").write_text((d3 / "2_1_sostav.csv").read_text(encoding="utf-8").replace("GAZP, GMKN, ROSN", "GAZP, GMKN", 1), encoding="utf-8")
    assert any("2_1_sostav" in m for m in build.check(d3))


def test_check_writes_nothing(tmp_path):
    d = _copy(tmp_path)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}
    assert build.check(d) == []
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}
