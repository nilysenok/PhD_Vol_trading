"""xgbtik, отчёт круга: коридор ±5 % (граница, знак), окна full / dev / 2019 по дате прогноза, строки без цели, М16 без IRAO; мутанты."""
from __future__ import annotations

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import otchet_metrika as M0


def corridor(M):
    t = 0.390
    assert M.in_band(t * 1.05, t) and M.in_band(t * 0.95, t)  # ровно 5 % — в коридоре, обе стороны
    assert not M.in_band(t * 1.0501, t) and not M.in_band(t * 0.9499, t)  # 5,01 % — нет
    assert not M.in_band(t * 0.90, t) and not M.in_band(t * 1.20, t)  # знак: −10 % и +20 % — вне
    assert M.in_band(t, t) and M.in_band(1.1 * 1.049, 1.1)
    assert abs(M.otkl(0.4095, 0.39) - 0.05) < 1e-12 and M.otkl(0.3, 0.39) < 0  # знак отклонения


def test_corridor_boundary_and_sign():
    corridor(M0)


@pytest.mark.parametrize("old,new", [
    ("round(abs(otkl(fact, target)), 12) <= band", "round(abs(otkl(fact, target)), 12) < band"),  # граница не входит
    ("round(abs(otkl(fact, target)), 12) <= band", "round(otkl(fact, target), 12) <= band"),  # односторонний
    ("BAND = 0.05", "BAND = 0.06"),  # другой коридор
    ("return fact / target - 1.0", "return target / fact - 1.0"),  # перепутано отношение
])
def test_corridor_mutants_caught(tmp_path, old, new):
    M = H.mod(H.mutant(tmp_path, "otchet_metrika.py", old, new), "otchet_metrika")
    with pytest.raises(AssertionError):
        corridor(M)


def test_clean_drops_unknown_target_and_late_target():
    rows = O.cell_rows("SBER", 0, 2025, 1.0)  # j2: цель 05.01.2026 — после окна; j3: цель неизвестна
    out = M0.clean(rows, M0.TMAX_FULL)
    assert len(out) == 2 and out["rv"].notna().all() and (out["tdate"] <= M0.TMAX_FULL).all()
    assert len(M0.clean(O.cell_rows("SBER", 0, 2018, 1.0), M0.TMAX_FULL)) == 3  # j3 нет, j2 (цель 2019) есть
    assert len(M0.clean(O.cell_rows("SBER", 0, 2021, 1.0), M0.TMAX_DEV)) == 2  # цель 05.01.2022 — вне dev


def test_clean_mutant_without_tmax_caught(tmp_path):
    M = H.mod(H.mutant(tmp_path, "otchet_metrika.py", " & (rows[\"tdate\"] <= tmax)", ""), "otchet_metrika")
    assert len(M.clean(O.cell_rows("SBER", 0, 2025, 1.0), M.TMAX_FULL)) == 3  # мутант пропускает цель из 2026
    assert len(M0.clean(O.cell_rows("SBER", 0, 2025, 1.0), M0.TMAX_FULL)) == 2


def known(M, root, sc=1.0):
    res = M.evaluate(["T1"], root, log=lambda *_: None)
    for f in M.FORMS:
        for h in (1, 5, 22):
            m = res[("T1", f)][h]
            full, dev, y19 = O.brute(sc, f, "full"), O.brute(sc, f, "dev"), O.brute(sc, f, "2019")
            assert abs(m["full"] - O.m17(full)) < 1e-12, (f, h)
            assert abs(m["dev"] - O.m17(dev)) < 1e-12
            assert abs(m["t19"] - O.m17(y19)) < 1e-12
            assert abs(m["m16_full"] - sum(v for t, v in full.items() if t != "IRAO") / 16) < 1e-12
            assert abs(m["m16_t19"] - sum(v for t, v in y19.items() if t != "IRAO") / 16) < 1e-12
            assert abs(m["tik_full"]["SBER"] - full["SBER"]) < 1e-12 and abs(m["tik_t19"]["LKOH"] - y19["LKOH"]) < 1e-12
    return res


def test_metrics_known_answer(tmp_path):
    O.make_stage(tmp_path, "T1")
    res = known(M0, tmp_path)
    m = res[("T1", "exp")][5]
    assert m["full"] != m["dev"] and m["full"] != m["t19"] and abs(m["d1"] - m["full"]) > 1e-6  # окна различимы; D1 — не М17
    assert abs(m["pool"][2019] - sum(O.ql(O.ratio(k, 2019, j, 1.0)) for k in range(17) for j in range(3)) / 51) < 1e-12


@pytest.mark.parametrize("old,new", [
    ("TEST_YEAR = 2019", "TEST_YEAR = 2018"),  # окно 2019 сдвинуто
    ("YEARS_FULL = tuple(range(2017, 2026))", "YEARS_FULL = tuple(range(2018, 2026))"),  # full без 2017
    ("TMAX_DEV = pd.Timestamp(\"2021-12-31\")", "TMAX_DEV = pd.Timestamp(\"2022-12-31\")"),  # dev захватывает цели 2022
    ("T.drop(index=\"IRAO\").mean()", "T.drop(index=\"LKOH\").mean()"),  # М16 без другой бумаги
    ("ocenka.form_frames(d)", "ocenka.form_frames(rows)"),  # dev считается на строках full
])
def test_metrics_mutants_caught(tmp_path, old, new):
    O.make_stage(tmp_path / "c", "T1")
    M = H.mod(H.mutant(tmp_path, "otchet_metrika.py", old, new), "otchet_metrika")
    with pytest.raises(Exception):
        known(M, tmp_path / "c")


def test_2019_window_by_forecast_date_not_target_date(tmp_path):
    """Строка с датой 30.12.2018 и целью 05.01.2019 в окно 2019 не входит; строка 30.12.2019 с целью 2020 — входит."""
    O.make_stage(tmp_path, "T1")
    m = M0.evaluate(["T1"], tmp_path, log=lambda *_: None)[("T1", "exp")][1]
    with_2018 = sum(O.ql(O.ratio(k, 2018, 2, 1.0)) for k in range(17)) / 17
    only19 = O.m17(O.brute(1.0, "exp", "2019"))
    assert abs(m["t19"] - only19) < 1e-12 and with_2018 > 0
    rows = M0.read_rows("T1", 1, tmp_path)
    assert pd.Timestamp("2018-12-30") in set(rows["date"])  # строка есть в full, но в окне 2019 её нет


def test_incomplete_stage_not_evaluated(tmp_path):
    O.make_stage(tmp_path, "T1", skip=("SBER", 5, 2023))
    with pytest.raises(ValueError):
        M0.evaluate(["T1"], tmp_path, log=lambda *_: None)
