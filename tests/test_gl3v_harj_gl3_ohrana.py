"""HARJ-GLAVA3: охрана отложенной выборки и якорь 2026. Дата позже 03.02.2026 — отказ (граница включается: 03.02.2026 проходит); якорь 2026 учится на парах с датой ≤ 31.12.2024 и целью ≤ 31.12.2025.
Мутанты: «дата > 03.02.2026 проходит», «якорь 2026 учится на 2025 годе». Синтетика с известным ответом — панель `tests/s_harj_pod_kit` (цель точно равна закону A; пары с датой 2025 года идут по закону B)."""
from __future__ import annotations

import datetime as dt
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_god2026 as G, g3_konst as K, g3_metriki as M, g3_ohrana as O
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_pod import pd_dvizhok as E
from tests.s_harj_pod_kit import cell, panel

LAM = 0.625
CELL = ("J,lag1,lag5", "per", "5.5", "12", "G3.Jl15")


def test_assert_limit_boundary():
    O.assert_limit(pd.Series(pd.to_datetime(["2026-02-03", "2025-05-05", None])), "x")  # граница включается, NaT пропускается
    for bad in ("2026-02-04", "2026-03-02", "2027-01-01"):
        with pytest.raises(O.HeldOutError):
            O.assert_limit(pd.Series(pd.to_datetime(["2026-01-05", bad])), "x")
    with pytest.raises(O.HeldOutError):
        O.assert_limit(pd.DatetimeIndex(["2026-02-04"]), "x")
    with pytest.raises(O.HeldOutError):
        O.assert_limit([pd.Timestamp("2026-02-04")], "x")


def fake_read(rows_dates):
    """Подмена `pd.read_parquet`: возвращает кадр с заданными датами ИГНОРИРУЯ фильтр (панель, у которой фильтр не сработал)."""
    seen = {}

    def read(path, columns=None, filters=None):
        seen["filters"], seen["path"] = filters, path
        n = len(rows_dates)
        d = pd.DataFrame({"date": pd.to_datetime(rows_dates), "ticker": "SBER", "rv": 1e-3, "close": 100.0, **{c: 1e-4 for c in ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]}})
        return d.iloc[:n]

    return read, seen


def test_read_panel_filter_and_second_line_of_defence():
    ok, seen = fake_read(["2026-01-30", "2026-02-02", "2026-02-03"])
    with mock.patch.object(O.pd, "read_parquet", ok):
        p = O.read_panel()
    assert p["date"].max() == pd.Timestamp("2026-02-03")
    assert seen["filters"] == [("date", "<=", dt.date(2026, 2, 3))] and str(seen["path"]).endswith("moex_volatility/data/features/features_all.parquet")
    bad, _ = fake_read(["2026-02-02", "2026-02-04"])
    with mock.patch.object(O.pd, "read_parquet", bad), pytest.raises(O.HeldOutError):
        O.read_panel()
    # мутант «дата > 03.02.2026 проходит»: без проверки строка 04.02.2026 попала бы в панель — тест выше нужен и чувствителен
    with mock.patch.object(O.pd, "read_parquet", bad), mock.patch.object(O, "assert_limit", lambda *a, **k: None):
        assert O.read_panel()["date"].max() == pd.Timestamp("2026-02-04")


def test_forbidden_paths_not_in_inputs():
    names = " ".join(O.input_files()).lower() + " " + str(O.data.FEATURES_DISS).lower()
    assert all(s not in names for s in ("fwd", "otl", "test_locked", ".env"))


@pytest.fixture(scope="module")
def syn26():
    """Синтетика до 03.02.2026: закон A; пары с ДАТОЙ 2025 года — закон B (другие коэффициенты)."""
    c = cell(LAM, *CELL)
    p = panel(LAM, ("jump", "jump_lag1", "jump_lag5"), end="2026-02-03", alt=lambda days, tp: pd.DatetimeIndex(days).year == 2025)
    return c, p


def test_anchor_2026_trains_on_2024_and_earlier(syn26):
    c, p = syn26
    Z, chk = G.forecasts_2026(p, c)
    for h in K.HORIZONS:
        assert chk[h]["max_date"] <= "2024-12-31" and chk[h]["max_tp"] <= "2025-12-31"
        d = Z[h]
        assert len(d) and (d["date"].dt.year == 2026).all() and d["tp"].max() <= K.LIMIT and (d["step"] == 2026).all()
        # известный ответ: обучение законом A (годы ≤ 2024) попадает в цель 2026 года точно; обучение на 2025 (закон B) — нет
        assert M.row_2026(d)["qlike_m17"] < 1e-6, f"h{h}: якорь 2026 не выучил закон A"


def test_anchor_mutant_learns_on_2025_is_caught(syn26):
    c, p = syn26
    real_bounds = E.bounds

    def wrong(cc, d):  # мутант: якорь 2026 берёт пары до 01.01.2026 (учится на 2025 годе)
        lo, hi = real_bounds(cc, d)
        return lo, d

    with mock.patch.object(E, "bounds", wrong), pytest.raises((D.PitError, G.AnchorError)):
        G.forecasts_2026(p, c)
    bad = {"2026-01-01": {"_pit": {"max_date": "2025-06-30", "max_tp": "2025-07-01"}, "AFLT": {"n": 900}}}
    with pytest.raises(G.AnchorError):
        G.check_anchor(bad, 2026)
    bad_tp = {"2026-01-01": {"_pit": {"max_date": "2024-12-30", "max_tp": "2026-01-05"}, "AFLT": {"n": 900}}}
    with pytest.raises(G.AnchorError):
        G.check_anchor(bad_tp, 2026)
    few = {"2026-01-01": {"_pit": {"max_date": "2024-12-30", "max_tp": "2025-01-03"}, "AFLT": {"n": 249}}}
    with pytest.raises(G.AnchorError):
        G.check_anchor(few, 2026)
    assert G.check_anchor({"2026-01-01": {"_pit": {"max_date": "2024-12-30", "max_tp": "2025-01-03"}, "AFLT": {"n": 900}}}, 2026)["n_min"] == 900


def test_anchor_run_refuses_dates_after_limit():
    """Панель дальше 03.02.2026 (как если бы отложенная выборка попала в данные): якорь 2026 отказывает, а не считает."""
    c = cell(LAM, *CELL)
    p = panel(LAM, ("jump", "jump_lag1", "jump_lag5"), end="2026-03-31")
    with pytest.raises(O.HeldOutError):
        G.run_anchor(p, c, 1, 2026)
    assert np.isfinite(float(p["rv"].max()))
