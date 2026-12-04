"""Лестница LG5: состав ступеней = карточка = код спецификаций; пороги В2 = `upr8/spec.py`; ворота 0,776; граница 2025; пакет не открывает запрещённое."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from models_v2.gl3v.lest_lg5 import decide, spec as LS

PKG = Path(LS.__file__).parent
U8 = LS.UPR8 / "spec.py"


def _upr8_consts() -> dict:
    out = {}
    for n in ast.parse(U8.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("LIM_PCT", "GATE_WINDOW", "CAND"):
            out[n.targets[0].id] = ast.literal_eval(n.value)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and n.targets[0].elts[0].id == "MIN_TICKERS":
            out["MIN_TICKERS"], out["MIN_YEARS"] = ast.literal_eval(n.value)
    return out


def test_structures_equal_card_table():
    txt = LS.CARD.read_text(encoding="utf-8")
    rows = {m.group(1): m.groups() for m in re.finditer(r"^\| LG5L\.(A\w+) \| (\d+) \((\w+)\) \| (\d+) \| (\d+) \| (\d+) \|", txt, re.M)}
    assert set(rows) == {s.sid for s in LS.STRUCTS} and len(rows) == 9
    for s in LS.STRUCTS:
        _, p, grp, n, leaves, lam = rows[s.sid]
        assert (s.p, s.cols, s.n, s.n_leaves, s.lam) == (int(p), grp, int(n), int(leaves), int(lam)), s.sid


def test_recorded_stages_equal_upr8_spec():
    """A5b = UPR8.LG5.L4, A6 = C1, A7 = GF175: состав из `CAND` и шагов решения, не из названия."""
    cand, steps = _upr8_consts()["CAND"]["LG5"], {s["id"]: s["steps"] for s in json.loads((LS.G.parent.parent / "docs/otchety/gl3v/UPR8/decisions_LG5.json").read_text())["steps"]}
    for s in LS.STRUCTS:
        if not s.rec:
            continue
        chg: dict = {}
        for k in steps[s.rec]:
            chg.update(cand[k][2])
        assert (s.n, s.n_leaves, s.cols) == (chg.get("n", 250), chg.get("leaves", 8), "F15"), s.rec
        assert s.k_id == s.rec


def test_thresholds_are_read_from_upr8_spec_not_copied():
    c = _upr8_consts()
    from models_v2.gl3v.upr8 import spec as U
    assert (U.LIM_PCT, U.MIN_TICKERS, U.MIN_YEARS, U.GATE_WINDOW) == (c["LIM_PCT"], c["MIN_TICKERS"], c["MIN_YEARS"], c["GATE_WINDOW"]) == (1.0, 14, 4, "2020-02…04")
    assert decide.U is U
    body = (PKG / "decide.py").read_text(encoding="utf-8").split("def b2")[1].split("def b1")[0]
    assert not re.search(r"\b(14|4)\b", body.replace("min_t", "").replace("min_y", "")), "числовые пороги В2 в коде таблицы решения"


def test_gate_is_097_of_goal_0800():
    assert LS.goal() == 0.8 and LS.gate() == 0.776


def test_new_ids_fifteen_unique_and_old_k_ids_not_new():
    assert len(LS.NEW_IDS) == len(set(LS.NEW_IDS)) == 15
    assert all(i.startswith("LG5L.") for i in LS.NEW_IDS)
    assert {s.k_id for s in LS.STRUCTS if s.rec} == {"UPR8.LG5.L4", "UPR8.LG5.C1", "UPR8.LG5.GF175"} and not {s.k_id for s in LS.STRUCTS if s.rec} & set(LS.NEW_IDS)


def test_stage_order_is_bottom_up_zero_below_k():
    st = LS.stages()
    assert len(st) == 18 and [v for _, v, _ in st] == ["0", "K"] * 9
    keys = [(LS.BY_SID[sid].p, LS.BY_SID[sid].lam) for sid, _, _ in st]
    assert keys == sorted(keys)
    assert [sid for sid, v, _ in st if v == "K"] == ["A1", "A2", "A3", "A4", "A5", "A5b", "A6", "A6b", "A7"]


def test_dates_after_2025_refused():
    LS.check_date_limit(["2025-12-30"])
    with pytest.raises(SystemExit):
        LS.check_date_limit(["2025-12-30", "2026-01-05"])


def test_package_does_not_touch_forbidden_data_and_does_not_mix_libraries():
    for f in PKG.glob("*.py"):
        src = f.read_text(encoding="utf-8")
        assert not re.search(r"data/fwd|OTL|test_locked|\.env\b", src), f.name
        mods = {n.module or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
        if f.name in ("series.py", "spec.py"):
            assert not any(m.split(".")[0] in ("xgboost", "torch") or m.startswith("models_v2.gl3v.upr8") or m.startswith("models_v2.gl3v.t2s5") for m in mods), f.name


def test_code_sha_covers_all_decision_files_and_closed_modules():
    import hashlib
    h = hashlib.sha256()
    for n in LS.CODE_FILES:
        h.update(f"{n}:".encode() + (PKG / n).read_bytes())
    for n in LS.EXT:
        h.update(f"{n}:".encode() + (LS.G / n).read_bytes())
    assert LS.code_sha() == h.hexdigest()
    assert {"decide.py", "calc.py", "series.py", "regis.py", "spec.py"} == set(LS.CODE_FILES) and {"upr8/spec.py", "stat/core.py", "common/m17.py"} <= set(LS.EXT)
