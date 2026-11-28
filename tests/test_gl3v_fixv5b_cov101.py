"""Р5-FIXV2, толкование (101): до выпуска FIX с HAR-J со скачками строки HAR-J h1, h5 помечены «HAR-RV, заменяется (101)»; роли FIX не меняются."""
import json
from pathlib import Path

from models_v2.gl3v.cov import cells as C, status as S, src

ROOT = Path(__file__).resolve().parents[1]
MARK = "HAR-RV, заменяется (101)"


def _rows():
    return {(r["модель"], int(r["h"])): r for r in S.rows(C.build(), src.ROOT)}


def test_har_j_h1_h5_marked_h22_not():
    rs = _rows()
    assert MARK in rs[("HAR-J", 1)]["основание"] and MARK in rs[("HAR-J", 5)]["основание"]
    assert MARK not in rs[("HAR-J", 22)]["основание"]  # h22: точная HAR-J FINAL со скачками (T1-FULL-FINAL), простой версии нет
    assert all(MARK not in r["основание"] for k, r in rs.items() if k[0] != "HAR-J")


def test_marking_does_not_change_fix_roles():
    m = json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h1.json").read_text(encoding="utf-8"))
    assert any(v["series_id"] == "T1S2.R1" and v["recommended"] for v in m["versions"])  # роли прежние, замену делает следующий выпуск
