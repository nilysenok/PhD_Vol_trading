"""HARJ-GLAVA3 (правка 04.12): таблица 3.8 на ОБЩИХ ключах семи моделей, столбцы таблицы 3.2 (оригинал, предыдущая версия, вклад года), число замен 2026.
Известный ответ на синтетике; мутанты: «3.8 на собственных ключах вместо общих», «вклад года не суммируется в итог», «замены 2026 не считаются»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_konst as K, g3_metriki as M, g3_obshie as OB, g3_ohrana as O, g3_tablicy as T, g3_vklad as VK
from tests.test_gl3v_harj_gl3_metriki import F0, q, syn, two_averages_frame


def mk_keys(fr: pd.DataFrame, keep_2017: int) -> pd.MultiIndex:
    """Общие ключи = ключи ряда, у которых в 2017 году оставлено только `keep_2017` первых строк на бумагу (у других моделей остальных ключей 2017 года нет)."""
    d = fr[(fr["date"].dt.year != 2017) | (fr["date"] < pd.Timestamp(2017, 1, 5) + pd.Timedelta(days=keep_2017))]
    return pd.MultiIndex.from_arrays([d["date"], d["ticker"]], names=["date", "ticker"])


def test_t38_common_keys_known_answer_and_own_key_mutant():
    """2017: 10 строк r = 2 (потеря q(2), ошибка F0); 2018–2025: по строке r = 1. Общие ключи — 5 строк 2017 + 8 других: М17 = 5q(2)/13, n = 13·17, RMSE = 1e4·F0·√(5/13).
    Собственные ключи (мутант): М17 = 10q(2)/18, n = 18·17, RMSE = 1e4·F0·√(10/18)."""
    fr = two_averages_frame()
    ck = {h: mk_keys(fr, 5) for h in K.HORIZONS}
    t = T.t38({h: fr for h in K.HORIZONS}, ck).set_index("показатель")
    assert t.loc["QLIKE (М17 full)", "h1"] == pytest.approx(5 * q(2.0) / 13, rel=1e-12) and t.loc["строк (общие ключи семи моделей, rv > 0)", "h1"] == 13 * 17
    assert t.loc["RMSE × 10⁴", "h1"] == pytest.approx(1e4 * F0 * np.sqrt(5 / 13), rel=1e-12)
    assert t.loc["справочно, собственные ключи HAR-J: QLIKE (М17 full)", "h1"] == pytest.approx(10 * q(2.0) / 18, rel=1e-12)
    assert t.loc["строк, собственные ключи HAR-J (rv > 0)", "h1"] == 18 * 17
    assert t.loc["справочно, собственные ключи HAR-J: RMSE × 10⁴", "h1"] == pytest.approx(1e4 * F0 * np.sqrt(10 / 18), rel=1e-12)
    mutant = M.level_metrics(fr)  # то, что дал бы мутант «3.8 на собственных ключах»: основная строка обязана от него отличаться
    assert mutant["rmse_e4"] != pytest.approx(t.loc["RMSE × 10⁴", "h1"], rel=1e-3) and mutant["qlike_m17"] != pytest.approx(t.loc["QLIKE (М17 full)", "h1"], rel=1e-3)
    assert mutant["n"] != t.loc["строк (общие ключи семи моделей, rv > 0)", "h1"]


def test_t38_common_key_missing_in_series_refused():
    fr = two_averages_frame()
    ghost = mk_keys(fr, 2017).append(pd.MultiIndex.from_tuples([(pd.Timestamp("2030-01-01"), "SBER")], names=["date", "ticker"]))
    with pytest.raises(ValueError):
        VK.metrics_on_keys(fr, ghost, 1)


def test_t38_d1_and_2022_share_known_answer():
    """2022: 2 строки с ошибкой 2·F0, остальные годы — по строке с нулевой ошибкой (r = 1): доля 2022 в сумме квадратов = 100 %, RMSE без 2022 = 0."""
    rows = {(2022, 0): 3.0, (2022, 1): 3.0} | {(y, 0): 1.0 for y in K.YEARS if y != 2022}
    fr = syn(rows)
    x = VK.metrics_on_keys(fr, mk_keys(fr, 1900), 1)
    assert x["доля_2022_%"] == pytest.approx(100.0, rel=1e-12) and x["rmse_без_2022"] == pytest.approx(0.0, abs=1e-9)
    assert x["D1"] == pytest.approx(q(3.0) / 9, rel=1e-12)  # среднее девяти годовых пулов: 2022 даёт q(3), остальные 0


def test_contrib_sums_to_m17_known_answer_and_mutant():
    fr = two_averages_frame()  # 2017: 10 строк на бумагу, потеря q(2); 2018–2025: по строке, потеря 0
    c = VK.contrib(fr, goal=0.5)
    m = M.m17_years(fr, K.YEARS)
    assert c["c"].sum() == pytest.approx(m, rel=1e-12) == pytest.approx(10 * q(2.0) / 18, rel=1e-12)
    assert c.loc[2017, "c"] == pytest.approx(m, rel=1e-12) and c["доля_%"].sum() == pytest.approx(100.0, rel=1e-12) and c["s"].sum() == pytest.approx(1.0, rel=1e-12)
    assert c["вклад_в_откл"].sum() == pytest.approx(m - 0.5, rel=1e-12)
    assert c.loc[2017, "s"] == pytest.approx(10 / 18, rel=1e-12)
    # мутант «вклад = М17 года / 9» (простое среднее лет вместо весов по строкам) не складывается в М17 full
    wrong = np.array([M.m17_years(fr, [y]) / 9 for y in K.YEARS])
    assert wrong.sum() != pytest.approx(m, rel=1e-3)


def test_contrib_refuses_if_not_additive(monkeypatch):
    fr = two_averages_frame()
    monkeypatch.setattr(M, "m17_years", lambda f, y: 123.0)  # итог изменён так, что вклады лет не сходятся — отказ, а не молчание
    with pytest.raises(ValueError):
        VK.contrib(fr, goal=0.5)


def test_row_2026_counts_filter_replacements():
    fr = syn({(2026, 0): 2.0, (2026, 1): 2.0})
    fr["repl"] = False
    fr.loc[fr.index[:3], "repl"] = True
    assert M.row_2026(fr)["n_замен"] == 3 and M.row_2026(fr)["n_строк"] == 34
    assert np.isnan(M.row_2026(fr.drop(columns="repl"))["n_замен"])  # нет признака — не ноль
    out = fr.copy()
    out.loc[out["date"] == out["date"].max(), "tp"] = pd.Timestamp("2026-02-04")  # цель после границы — охрана, не счёт
    with pytest.raises(O.HeldOutError):
        M.row_2026(out)


def test_orig_year_matches_tab3_original_column():
    d = pd.read_csv(OB.PREV_CSV, dtype={"строка": str})
    for h in K.HORIZONS:
        for i, y in enumerate(K.YEARS):
            s = d[(d["строка"] == str(y)) & (d["столбец"] == f"QLIKE H = {h}")]["оригинал"].iloc[0]
            assert float(str(s).replace(",", ".")) == pytest.approx(K.ORIG_YEAR[h][i], abs=1e-12)
        assert np.mean(K.ORIG_YEAR[h]) == pytest.approx(K.ORIG_FULL[h], abs=1.5e-3)  # среднее девяти годовых оригинала — печатное среднее


def test_prev_version_read_and_t32_new_columns():
    pv = OB.prev_version()
    assert set(pv[1]) == {str(y) for y in K.YEARS} | {"avg"} and all(np.isfinite(v) for h in K.HORIZONS for v in pv[h].values())
    t = pd.DataFrame({"h": [1]})
    assert list(T.COLS32)[:2] == ["h", "строка"] and "цель_проекта" in T.COLS32 and "цель" not in T.COLS32 and len(t) == 1
    r = T.row32(1, "x", оригинал=0.5)
    assert r["оригинал"] == 0.5 and np.isnan(r["замен_фильтром"]) and r["примечание"] == ""


def test_t32_contributions_and_changes_known_answer():
    """На синтетике: изменение к оригиналу и к предыдущей версии — в % от базы; вклады лет суммируются в строку «М17 full»."""
    fr = two_averages_frame()
    prev = {h: {str(y): 0.1 for y in K.YEARS} | {"avg": 0.1} for h in K.HORIZONS}
    z26 = syn({(2026, 0): 2.0})
    z26["repl"] = [True] + [False] * (len(z26) - 1)
    t = T.t32({h: fr for h in K.HORIZONS}, {h: z26 for h in K.HORIZONS}, prev)
    a = t[(t["h"] == 1) & t["строка"].isin([str(y) for y in K.YEARS])]
    full = t[(t["h"] == 1) & (t["строка"] == T.LBL_M17)].iloc[0]
    assert a["вклад_года"].sum() == pytest.approx(full["вклад_года"], rel=1e-12) == pytest.approx(full["qlike_m17"], rel=1e-12)
    assert a["доля_вклада_%"].sum() == pytest.approx(100.0, rel=1e-12) and a["вклад_в_откл_от_цели"].sum() == pytest.approx(full["вклад_в_откл_от_цели"], rel=1e-12)
    r17 = a[a["строка"] == "2017"].iloc[0]
    assert r17["изм_к_предыдущей_%"] == pytest.approx(100.0 * (r17["qlike_m17"] / 0.1 - 1), rel=1e-12)
    assert r17["изм_к_оригиналу_m17_%"] == pytest.approx(100.0 * (r17["qlike_m17"] / K.ORIG_YEAR[1][0] - 1), rel=1e-12) and r17["оригинал"] == K.ORIG_YEAR[1][0]
    r26 = t[(t["h"] == 1) & (t["строка"] == T.LBL_2026)].iloc[0]
    assert r26["замен_фильтром"] == 1 and np.isnan(r26["цель_проекта"]) and r26["оригинал"] == K.ORIG_2026[1]
