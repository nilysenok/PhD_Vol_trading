"""HARJ-ITOG2: тест 2019 в таблице — отдельный прогон (обучение 2014–2017, цель ≤ 31.12.2017), а не срез общего ряда. Синтетика с известным ответом: закон A действует, если дата цели не в 2018 году, закон B (другие коэффициенты) — если в 2018;
отдельный прогон 2019 обучается на законе A и попадает в факт (QLIKE ≈ 0), общий ряд 2019 (якорь 2019 учится и на парах конца 2017 с целью в 2018) — заметно хуже. Мутант: «тест 2019 в таблице — срез общего ряда»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog2 import i2_metr as M, i2_spec as S, i2_tabl as T
from models_v2.gl3v.harj_pod import pd_dvizhok as E
from tests.s_harj_pod_kit import cell, panel

TABL = "models_v2.gl3v.harj_itog2.i2_tabl"
LAM = 0.625


@pytest.fixture(scope="module")
def runs():
    c = cell(LAM, "J,lag1,lag5", "per", "5.5", "12", "T.Jl15")
    p = panel(LAM, ("jump", "jump_lag1", "jump_lag5"), end="2019-12-31", alt=lambda days, tp: pd.DatetimeIndex(tp).year == 2018)
    Zf = {h: E.forecast(p, c, h, "full")[0] for h in S.HORIZONS}
    Zt = {h: E.run_test(p, c, h)[0] for h in S.HORIZONS}
    return Zt, Zf


def check_table(mod, Zt, Zf) -> None:
    t = mod.t2019(Zt, Zf)
    for h in S.HORIZONS:
        sep = M.m17(Zt[h], years=[S.TEST_YEAR])
        com = M.m17(Zf[h], years=[S.TEST_YEAR])
        assert sep < 1e-3 and sep != pytest.approx(com, rel=1e-3), f"синтетика не различает отдельный прогон и срез общего ряда (h{h}: {sep:.2e} / {com:.2e})"
        if h == 22:  # у h22 в обучении общего ряда 22 пары с целью в 2018 (закон B) на бумагу — заметно хуже; у h1 такая пара одна
            assert com > 5.0 * sep, f"h22: общий ряд {com:.2e} не хуже отдельного прогона {sep:.2e}"
        r = t[(t["h"] == h) & (t["бумага"] == "М17")].iloc[0]
        assert r["QLIKE_2019_отдельный_прогон"] == pytest.approx(sep, rel=1e-9, abs=1e-15)
        assert r["QLIKE_2019_строки_общего_ряда_справочно"] == pytest.approx(com, rel=1e-9)
        assert r["QLIKE_2018_валидация"] == pytest.approx(M.m17(Zt[h], years=[S.VAL_YEAR]), rel=1e-9)
        assert r["отклонение_от_цели_%"] == pytest.approx(100.0 * (sep / S.TEST_GOAL[h] - 1.0), rel=1e-9)
        assert r["разность_с_общим_рядом_%"] == pytest.approx(100.0 * (sep / com - 1.0), rel=1e-9)
        per = t[(t["h"] == h) & (t["бумага"] != "М17")]
        assert len(per) == 17 and per["QLIKE_2019_отдельный_прогон"].mean() == pytest.approx(sep, rel=1e-9, abs=1e-15)


def test_t2019_table_carries_separate_run_number(runs):
    check_table(T, *runs)


def test_separate_run_has_no_pairs_with_target_after_2017(runs):
    Zt, _ = runs
    for h in S.HORIZONS:
        assert set(pd.to_datetime(Zt[h]["date"]).dt.year) == {S.VAL_YEAR, S.TEST_YEAR}
        assert Zt[h]["anchor"].eq("test2019").all()


MUT = {
    "число_общего_ряда_вместо_отдельного": ("(M.per_ticker(Zt[h], years=[S.TEST_YEAR]), M.per_ticker(Zt[h], years=[S.VAL_YEAR])", "(M.per_ticker(Zf[h], years=[S.TEST_YEAR]), M.per_ticker(Zt[h], years=[S.VAL_YEAR])"),
    "ряд_теста_срезом_общего": ("    rows = []\n    for h in S.HORIZONS:\n        sep, val, com", "    rows = []\n    Zt = Zf\n    for h in S.HORIZONS:\n        sep, val, com"),
}


def killed(check, *args) -> bool:
    try:
        check(*args)
    except Exception:  # noqa: BLE001 — любой отказ проверки = мутант пойман
        return True
    return False


@pytest.mark.parametrize("tag", list(MUT))
def test_mutant_t2019_is_slice_of_common_series(runs, tag):
    old, new = MUT[tag]
    assert killed(check_table, load_mutant(TABL, old, new, tag), *runs)


def test_tikery_goda_known_shapes(runs):
    Zt, Zf = runs
    tk = T.tikery(Zf, Zf)
    assert list(tk["бумага"]) == list(S.TICKERS) + ["М17"] and len(tk.columns) == 7
    assert tk.iloc[-1]["h22_full"] == pytest.approx(M.m17(Zf[22]), rel=1e-12) and np.isfinite(tk.iloc[:-1, 1:].to_numpy()).all()
