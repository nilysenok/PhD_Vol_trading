"""LEST HJ5, Ж-349: записанные циклы до коридора равны пересчёту из рядов (`kor.check` — только чтение), числа CIKLY_HJ5.csv — пересчёту М17 из рядов и независимым источникам (прежние выходы В2 и V1, реестр),
регистрация full цикла раньше рядов, ряды цикла — в `KOR/` и без дат после 2025, вывод «в коридоре или нет» по записанным числам. Ничего не считает и не пишет."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import calc, kor, out, spec as S, tab

D = kor.cikly_dir()
CK = out.read_csv(D / "CIKLY_HJ5.csv")
MAN = json.loads((D / "MANIFEST_KOR.json").read_text())
LO, HI = 0.703, 0.740                                           # слова владельца (Ж-349), здесь — независимые литералы
KOR_STEPS = ("P1", "L3")
NAMES = [n for _, n, _, _ in kor.PLAN]


def recomputed(name: str, window: str) -> float:
    st = S.BY_NAME[name]
    p = kor.existing(st)[0] if window == "full" else S.series_path(st, "dev")
    return tab.m17_win(calc.read_series(p), window)


def cikly_problems(df: pd.DataFrame) -> list:
    bad = []
    for _, r in df.iterrows():
        name, full, dev = r["ступень"], recomputed(r["ступень"], "full"), recomputed(r["ступень"], "dev")
        if abs(float(r["М17_full"]) - full) > 1e-6 or abs(float(r["М17_dev"]) - dev) > 1e-6:
            bad.append(f"{name}: М17 расходится с пересчётом из рядов")
        if abs(float(r["запас_к_цели_%"]) - 100 * (0.740 - full) / 0.740) > 1e-4:
            bad.append(f"{name}: запас")
        if (r["в_коридоре"] == "да") != (LO <= full <= HI):
            bad.append(f"{name}: в коридоре")
    return bad


def test_check_rebuilds_cycles_summary_and_registration_from_series():
    assert kor.check() == []


def test_cikly_numbers_equal_recomputation_from_series_and_mutants_are_caught():
    assert list(CK["ступень"]) == NAMES and list(CK["цикл"]) == [f"H5-{i}" for i in range(1, 12)] and cikly_problems(CK) == []
    bumped = CK.copy()
    bumped["М17_full"] = bumped["М17_full"].astype(float)
    bumped.loc[3, "М17_full"] += 1e-3
    assert cikly_problems(bumped)                                # подмена числа ловится
    flipped = CK.copy()
    flipped.loc[0, "в_коридоре"] = "да"
    assert cikly_problems(flipped)                               # подмена вывода «в коридоре» ловится


def test_old_numbers_equal_independent_sources_of_03_12():
    ck = CK.set_index("ступень")
    st = out.read_csv(S.RESULT / "STUPENI.csv").set_index("ступень")
    for n in ("L0a", "DJ", "L0b", "DW", "N2k0", "N2"):                                   # full — справочные колонки прежнего расчёта В2
        assert float(ck.loc[n, "М17_full"]) == pytest.approx(float(st.loc[n, "М17_full"]), abs=1e-6)
    ob = out.read_csv(S.RESULT / "V1" / "OBHOD.csv").set_index("ступень")
    for n in ("L1", "P1k0", "L2"):                                                       # досчёт V1
        assert float(ck.loc[n, "М17_full"]) == pytest.approx(float(ob.loc[n, "М17_full"]), abs=1e-6)
    assert all(ck.loc[n, "статус"].startswith("посчитано 03.12") for n in NAMES if n not in KOR_STEPS) and all(ck.loc[n, "статус"].startswith("считался в цикле коридора") for n in KOR_STEPS)


def test_new_steps_registered_before_series_result_equals_table_and_series_live_in_kor_dir():
    rows = reestr.read(reestr.REESTR)
    after_reg = json.loads((S.OUT / "CODE_CHANGE_KOR.json").read_text())["after_registration"]
    for n in KOR_STEPS:
        st, rid = S.BY_NAME[n], f"LEST.KOR.HJ5.{n}.full"
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == rid and r["scope"] == "full" and r["h"] == "5" and r["cycle"] == "LEST-HJ5-KOR"]
        res = [r for r in rows if r["kind"] == "res" and r["id"] == rid]
        assert len(reg) == 1 and len(res) == 1 and rows.index(reg[0]) < rows.index(res[0]) and reg[0]["code_sha"] == after_reg
        p = kor.kor_path(st)
        assert p.parent.name == "KOR" and not S.series_path(st, "full").exists()
        assert datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") >= reg[0]["time"]
        assert float(res[0]["qlike_dev"]) == pytest.approx(recomputed(n, "full"), abs=1e-9)
        assert float(CK.set_index("ступень").loc[n, "М17_full"]) == pytest.approx(float(res[0]["qlike_dev"]), abs=1e-6)
        assert pd.read_parquet(p)["date"].max() <= pd.Timestamp(S.LAST_DATE)


def test_corridor_verdict_by_recorded_numbers_and_itog_first_line():
    full = {n: recomputed(n, "full") for n in NAMES}
    inside = [n for n in NAMES if LO <= full[n] <= HI]
    first = (D / "ITOG.md").read_text().splitlines()[0]
    assert MAN["stopped_at"] == (inside[0] if inside else None) and list(MAN["corridor"]) == [LO, HI]
    assert first.startswith("Ступень в коридоре") if inside else first.startswith("Пол достигнут вне коридора: запас задан целью, упрощать некуда")
    assert all(v is not None for v in MAN["steps"].values()) or inside             # без остановки посчитаны все 11 ступеней
    assert all(v.startswith("ok") for v in MAN["controls"].values()) and len(MAN["controls"]) == 6


def test_every_step_meets_owner_reestimation_condition_by_code():
    assert list(CK["переоценка_раз_в_лет"]) == [kor.make_rows()[i]["k"] for i in range(11)] and (CK["переоценка_раз_в_лет"] <= 2).all()
    cats = [out.read_csv(D / f"C{n:02d}_{name}" / "SHAG.csv").iloc[0] for n, name, _, _ in kor.PLAN]
    assert all(r["переоценка_не_реже_2_лет"] == "да" for r in cats)


def test_expectations_equal_plan_file_text():
    plan = (S.ROOT / "docs/plany/lestnicy/CIKLY_KORIDOR.md").read_text()
    for (n, name, _, text), (_, r) in zip(kor.PLAN, CK.iterrows()):
        assert f"| H5-{n} | {name} (" in plan and text in plan and r["ожидание_плана"] == text
