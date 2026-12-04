"""Лист С (X-003): расчёты `xgbfix.spec_calc` на синтетике с известным ответом (ручной расчёт), обрезка 2025, окна, p трёх видов, Холм."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import spec_calc as C, spec_series as SS

E = math.e


def fr(rows):
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def known_frame():
    """Бумага k (17 штук): в 2019 — k + 2 строки: первые k + 1 с r = 1 (потеря 0), последняя r = e (потеря e − 2); в 2020 — 3 строки r = 1."""
    rows = []
    for k in range(17):
        n = k + 2
        for j in range(n):
            rows.append((pd.Timestamp("2019-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0 if j < n - 1 else 1.0 / E))
        for j in range(3):
            rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0))
    return fr(rows)


def test_totals_known_answer_m17_differs_from_d1():
    L = C.own_L([known_frame()])
    t = C.totals(L)
    m17 = (E - 2) / 17 * sum(1.0 / (k + 5) for k in range(17))
    d1 = ((E - 2) / 10 + 0.0) / 2
    assert t["n_rows"] == 170 + 51
    assert t["M17"] == pytest.approx(m17, abs=1e-12) and t["D1"] == pytest.approx(d1, abs=1e-12)
    assert abs(t["M17"] - t["D1"]) > 1e-3, "М17 и D1 — разные величины (№ 160)"


def test_year_table_two_graphs_known_answer():
    y = C.year_table(C.own_L([known_frame()])).set_index("year")
    assert y.loc[2019, "pool"] == pytest.approx((E - 2) / 10, abs=1e-12)  # пул: 17 строк с потерей e − 2 из 170
    assert y.loc[2019, "m17_year"] == pytest.approx((E - 2) / 17 * sum(1.0 / (k + 2) for k in range(17)), abs=1e-12)
    assert y.loc[2020, "pool"] == 0.0 and y.loc[2020, "n_rows"] == 51 and list(y.index) == [2019, 2020]


def test_ticker_table_known_answer():
    t = C.ticker_table(C.own_L([known_frame()]))
    assert t.loc["T03", "n_rows"] == 5 + 3 and t.loc["T03", "q"] == pytest.approx((E - 2) / 8, abs=1e-12)


def test_seeds_average_losses_not_first_seed_not_mean_forecast():
    d = pd.Timestamp("2019-03-01")
    mk = lambda f: fr([(d + pd.Timedelta(days=j), f"T{k:02d}", 1.0, f) for k in range(17) for j in range(2)])  # noqa: E731
    L = C.own_L([mk(1.0), mk(1.0 / E), mk(1.0)])
    assert L["a"].iloc[0] == pytest.approx((E - 2) / 3, abs=1e-12)  # среднее потерь зёрен (№ 221 а)
    assert L["a"].iloc[0] != pytest.approx(0.0, abs=1e-6)  # не первое зерно
    fm = (1 + 1 / E + 1) / 3
    assert abs(L["a"].iloc[0] - (1 / fm - math.log(1 / fm) - 1)) > 1e-4  # не потеря среднего прогноза


def test_rel_pct_known_base_and_sign_words():
    assert C.rel_pct(0.9, 1.0) == pytest.approx(-10.0, abs=1e-12) and C.word(-10.0) == "лучше"  # XGBoost лучше — разница отрицательна
    assert C.rel_pct(1.2, 1.0) == pytest.approx(20.0, abs=1e-12) and C.word(20.0) == "хуже" and C.word(0.0) == "равно"
    assert C.rel_pct(1.0, 0.5) == pytest.approx(100.0, abs=1e-12)  # база — знаменатель (№ 140), не числитель
    assert C.dev_pct(0.3686, 0.390) == pytest.approx(-5.4871794871, abs=1e-8) and C.dev_pct(0.41, 0.4) == pytest.approx(2.5, abs=1e-9)


def test_p_three_kinds_relations():
    assert C.p_rev(0.03) == pytest.approx(0.97, abs=1e-15) and C.p_two(0.03) == pytest.approx(0.06, abs=1e-15) and C.p_two(0.97) == pytest.approx(0.06, abs=1e-15)
    assert C.p_two(0.5) == 1.0


def test_holm_main_known_answer_m6_and_missing_rows():
    p = [0.01, 0.02, 0.03, None, 0.04, None]  # две строки без ряда: считаются p = 1, m остаётся 6 (№ 103)
    h = C.holm_main(p)
    assert [round(x, 12) for x in (h[0], h[1], h[2], h[4])] == [0.06, 0.10, 0.12, 0.12] and h[3] is None and h[5] is None
    assert C.holm_main([0.5] * 6) == [1.0] * 6


def _pair(sw=False):
    """17 бумаг × 40 дней 2019: потеря a строго ниже потери b (r_b дальше от 1, чем r_a)."""
    a, b = [], []
    for k in range(17):
        for j in range(40):
            u = 1.0 + 0.3 * math.sin(j + k)
            d = pd.Timestamp("2019-02-01") + pd.Timedelta(days=j)
            a.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.05 * u)))
            b.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.20 * u)))
    return ([fr(b)], [fr(a)]) if sw else ([fr(a)], [fr(b)])


def test_dm_row_sign_and_p_relations_and_swap():
    r = C.dm_row(C.pair_L(*_pair()), 1, (2019,))
    assert r["rel_pct"] < 0 and r["dm_hln"] > 0 and r["p_one"] < 0.01 and r["p_rev"] == pytest.approx(1 - r["p_one"], abs=1e-15) and r["T"] == 40 and r["n_rows"] == 680
    s = C.dm_row(C.pair_L(*_pair(sw=True)), 1, (2019,))  # роли переставлены: XGBoost хуже
    assert s["rel_pct"] > 0 and s["dm_hln"] < 0 and s["p_one"] > 0.99 and s["p_two"] == pytest.approx(r["p_two"], abs=1e-9)


def test_pair_L_keeps_only_common_rows():
    a, b = _pair()
    L = C.pair_L(a, [b[0].iloc[17:]])  # у базы нет первых 17 строк
    assert len(L) == len(a[0]) - 17


def test_strict_full_by_target_date_not_forecast_date():
    L = pd.DataFrame({"date": pd.to_datetime(["2025-12-29", "2025-12-30", "2025-12-30"]), "tp": pd.to_datetime(["2025-12-31", "2026-01-12", "2026-01-30"]), "a": [1.0, 2.0, 3.0]})
    s = C.strict(L)
    assert list(s["a"]) == [1.0]  # даты прогноза все ≤ 2025, но цели 2026 — исключены


def test_attach_tp_refuses_missing_target_date():
    L = pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]), "ticker": ["A"], "a": [1.0]})
    with pytest.raises(ValueError):
        C.attach_tp(L, pd.DataFrame({"date": pd.to_datetime(["2019-01-03"]), "ticker": ["A"], "tp": pd.to_datetime(["2019-01-04"])}))


def test_windows_declared():
    assert C.WINDOWS["full"] == tuple(range(2017, 2026)) and C.WINDOWS["2022-2025"] == (2022, 2023, 2024, 2025) and C.WINDOWS["2019"] == (2019,) and C.M_HOLM == 6


def test_y_check_known_answer_share_and_max_diff():
    a = fr([("2019-01-02", "A", 1.0, 1.0), ("2019-01-03", "A", 2.0, 1.0)])
    b = fr([("2019-01-02", "A", 1.0, 1.0), ("2019-01-03", "A", 2.5, 1.0)])
    r = C.y_check([a], [b])
    assert r["n_common"] == 2 and r["share_equal"] == 0.5 and r["max_abs"] == 0.5 and r["max_rel"] == pytest.approx(0.2, abs=1e-12)
    assert C.y_check([a], [a])["share_equal"] == 1.0


def _wf_dir(tmp_path: Path) -> Path:
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-02-03", "2026-03-02"]), "ticker": ["A", "A", "A"], "year": [2025, 2026, 2026], "rv_actual": [1.0, 1.0, 1.0], "rv_pred": [1.0, 1.0, 1.0]})
    d.to_parquet(tmp_path / "xgboost_h1_annual.parquet")
    return tmp_path


def test_cut_obrezka_printed_series_has_no_rows_after_2025(tmp_path, monkeypatch):
    monkeypatch.setattr(SS.ms, "WF", _wf_dir(tmp_path))
    f = SS.printed("xgboost", 1)[0]
    assert len(f) == 1 and f["date"].max() <= pd.Timestamp("2025-12-31") and (f["date"].dt.year <= 2025).all()


def test_cut_obrezka_core_clip_drops_2026_even_if_loaded():
    f = fr([("2025-12-30", "A", 1.0, 1.0), ("2026-01-05", "A", 1.0, 1.0), ("2016-12-30", "A", 1.0, 1.0)])
    assert len(C.own_L([f])) == 1  # строки 2016 и 2026 отброшены при входе в расчёт
    assert np.isfinite(C.core.clip_frames([f])[0]["rv"]).all() and C.core.clip_frames([f])[0]["date"].dt.year.between(2017, 2025).all()
