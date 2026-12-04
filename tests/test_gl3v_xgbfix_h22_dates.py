"""Лист H22, П8 (вклад дат, `h22_dates`) и строка «Справочно» (`h22_doc.nowk_line`): известные ответы на синтетике (дроби), мутанты — копии модуля, сверка с числами проверяющего."""
from __future__ import annotations

import statistics
from fractions import Fraction as Fr

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.xgbfix import h22_boot as B
from models_v2.gl3v.xgbfix import h22_dates as X
from models_v2.gl3v.xgbfix import h22_doc, h22_run
from tests.test_gl3v_xgbfix_h22_boot2 import HUGE_AT, T_DATES, huge_panel, p_absent
from tests.test_gl3v_xgbfix_h22_mut import mutant

TICK = [f"T{k:02d}" for k in range(17)]
DATES = pd.to_datetime(["2017-01-30", "2017-01-31", "2017-02-01", "2017-02-02", "2017-02-03"])


def val(k: int, t: int) -> Fr:
    """Потеря бумаги k в дате t: разные значения и ничьи с медианой у бумаг с нечётным числом строк."""
    return Fr(1 + (3 * k + 7 * t * t) % 9, 2)


def has(k: int, t: int) -> bool:
    return not (k == 0 and t == 4)  # бумага T00 без последней даты: n_0 = 4, у остальных 5


def panel() -> pd.DataFrame:
    rows = [(DATES[t], TICK[k], float(val(k, t))) for t in range(5) for k in range(17) if has(k, t)]
    L = pd.DataFrame(rows, columns=["date", "ticker", "a"])
    L["rv"], L["year"] = 1.0, 2017
    return L


def n_of(k: int) -> int:
    return sum(has(k, t) for t in range(5))


def oracle_contrib(drop=()) -> dict:
    """Вклад даты по определению: Σ по бумагам потеря / (n_i · 17), n_i — строки бумаги среди оставшихся дат."""
    keep = [t for t in range(5) if t not in drop]
    n = {k: sum(has(k, t) for t in keep) for k in range(17)}
    return {t: sum(val(k, t) / (n[k] * 17) for k in range(17) if has(k, t)) for t in keep}


def assert_dates_known(mod) -> None:
    """Все известные ответы П8 для модуля `mod` (оригинал или мутант)."""
    L = panel()
    g = mod.by_date(L)
    oc = oracle_contrib()
    total = sum(oc.values())
    order = sorted(oc, key=lambda t: (-oc[t], t))
    assert [d.date() for d in g.index] == [DATES[t].date() for t in order]  # по убыванию вклада
    for t in range(5):
        assert abs(g.loc[DATES[t], "contrib"] - float(oc[t])) < 1e-12
        assert abs(g.loc[DATES[t], "share"] - float(oc[t] / total)) < 1e-12
    assert abs(g["contrib"].sum() - float(sum(Fr(1) * sum(val(k, t) for t in range(5) if has(k, t)) / n_of(k) for k in range(17)) / 17)) < 1e-12  # Σ вкладов = М17
    med = {k: statistics.median([val(k, t) for t in range(5) if has(k, t)]) for k in range(17)}
    for t in range(5):  # строго выше СВОЕЙ медианы
        assert g.loc[DATES[t], "n_above_median"] == sum(val(k, t) > med[k] for k in range(17) if has(k, t))
    assert sum(val(k, t) == med[k] for k in range(17) for t in range(5) if has(k, t)) > 0  # ничьи с медианой есть — граница проверяема
    cum = np.cumsum([float(oc[t] / total) for t in order])
    assert np.allclose(g["cum_share"], cum, rtol=0, atol=1e-12)
    # М17 без худших дат: n_i пересчитаны (не разность вкладов)
    w = mod.without_table(L, g, ks=(0, 1, 2)).set_index("k")
    for k in (0, 1, 2):
        rest = oracle_contrib(drop=order[:k])
        assert abs(w.loc[k, "m17_without"] - float(sum(rest.values()))) < 1e-12
    assert abs(w.loc[1, "m17_without"] - (g["contrib"].sum() - g["contrib"].iloc[0])) > 1e-6  # не «М17 минус вклад»
    # месяцы: два дня января, три дня февраля
    m = mod.months_table(g, n_top=2)
    top2 = [DATES[t] for t in order[:2]]
    exp = pd.Series([d.strftime("%Y-%m") for d in top2]).value_counts().to_dict()
    got = m[m["set"] == "top2"].set_index("month")["n_dates"].to_dict()
    assert got == exp


def test_dates_known_answers() -> None:
    assert_dates_known(X)


def test_dates_to_share_boundary_and_summary() -> None:
    """Четыре даты с равным вкладом: накопленные доли 0,25 / 0,5 / 0,75 / 1; 50 % — ровно 2 даты (граница включительно), 80 % — 4."""
    L = pd.DataFrame([(DATES[t], k, 2.0) for t in range(4) for k in TICK], columns=["date", "ticker", "a"]).assign(rv=1.0, year=2017)
    g = X.by_date(L)
    assert list(g["cum_share"]) == [0.25, 0.5, 0.75, 1.0] and list(g.index) == sorted(g.index)  # ничья — по дате
    assert X.dates_to_share(g["cum_share"], 0.5) == 2 and X.dates_to_share(g["cum_share"], 0.8) == 4
    summ = X.summary(g, 2.0)
    s = summ.set_index("item")["value"]
    assert s["dates_to_50"] == 2 and s["dates_to_80"] == 4 and abs(float(s["top_share"]) - 0.25) < 1e-12 and s["top_date"] == "2017-01-30"
    assert (summ["status"] == X.STATUS).all() and "на вердикт не влияет" in X.STATUS  # пометка «дополнение 04.12 … на вердикт не влияет» в самой таблице


MUT = [
    ("n_i_obshchee_vmesto_chisla_strok_bumagi", 'n = sub.groupby("ticker")["a"].transform("size")', 'n = sub.groupby("ticker")["a"].transform("size").mean()'),
    ("sortirovka_po_vozrastaniyu", '-g["contrib"].to_numpy()', 'g["contrib"].to_numpy()'),
    ("mediana_nestrogo", 'r["a"] > r.groupby("ticker")["a"].transform("median")', 'r["a"] >= r.groupby("ticker")["a"].transform("median")'),
    ("bez_dat_kak_raznost_vkladov", "m = C.m17_of(L[~L[\"date\"].isin(gone)], years)", "m = base - float(g[\"contrib\"].iloc[:k].sum())"),
]


@pytest.mark.parametrize(("name", "old", "new"), MUT, ids=[m[0] for m in MUT])
def test_dates_mutants_are_caught(tmp_path, name, old, new) -> None:
    assert_dates_known(X)
    with pytest.raises(AssertionError):
        assert_dates_known(mutant(tmp_path, X, old, new))


def test_share_boundary_mutant_is_caught(tmp_path) -> None:
    L = pd.DataFrame([(DATES[t], k, 2.0) for t in range(4) for k in TICK], columns=["date", "ticker", "a"]).assign(rv=1.0, year=2017)
    m = mutant(tmp_path, X, "float) < p).sum()) + 1", "float) <= p).sum()) + 1")
    assert X.dates_to_share(X.by_date(L)["cum_share"], 0.5) == 2 and m.dates_to_share(m.by_date(L)["cum_share"], 0.5) == 3


def test_target_dates_known_answer_and_mutant(tmp_path) -> None:
    """t⁺ = дата строки той же бумаги через h позиций; у разных бумаг цель одной даты может различаться — берутся min и max."""
    d = pd.bdate_range("2017-01-02", periods=5)
    fr = pd.DataFrame([(x, "A") for x in d] + [(x, "B") for i, x in enumerate(d) if i != 1], columns=["date", "ticker"])
    t = X.target_dates(fr, 2)
    assert t.loc[d[0], "tplus"] == d[2] and t.loc[d[0], "tplus_max"] == d[3]  # A: d0 → d2; B (без d1): d0 → d3
    assert t.loc[d[2], "tplus"] == d[4] and pd.isna(t.loc[d[3], "tplus"])
    mt = mutant(tmp_path, X, "shift(-h)", "shift(-h + 1)").target_dates(fr, 2)
    assert mt.loc[d[0], "tplus"] != d[2]


def test_count_groups_known_answer_and_mutant(tmp_path) -> None:
    x, k = np.array([0.5, 1.1, 1.2, 1.0, 1.1]), np.array([0, 1, 2, 3, 0])

    def check(mod) -> None:
        t = mod.count_groups(x, k, 1.1).set_index("group")
        assert list(t["n"]) == [2, 1, 2, 5] and list(t["share_ge_cond"]) == [0.5, 1.0, 0.5, 0.6]  # граница ≥ включительно
        assert np.allclose(t["share_of_all_ge"], [1 / 3, 1 / 3, 1 / 3, 1.0]) and np.allclose(t["prob"], [0.4, 0.2, 0.4, 1.0])
    check(X)
    with pytest.raises(AssertionError):
        check(mutant(tmp_path, X, "k >= 2", "k > 2"))


def test_boot_by_top_date_matches_exact_probability_of_zero_entries() -> None:
    """Огромная потеря в одной дате: внутри группы «0 раз» доля ≥ цели 0, в группах «1 раз» и «≥ 2 раз» — 1; вероятность «0 раз» — точная (блок 44, T = 40)."""
    L, day = huge_panel(), pd.bdate_range("2017-01-02", periods=T_DATES)[HUGE_AT]
    t = X.boot_by_top_date(L, day).set_index("group")
    assert list(t["share_ge_cond"].iloc[:3]) == [0.0, 1.0, 1.0] and t.loc["все", "n"] == 9999
    assert abs(t.loc["0 раз", "prob"] - p_absent(T_DATES, B.BLOCK_MAIN, HUGE_AT)) < 0.02
    assert abs(t.loc["все", "share_ge_cond"] - (1 - t.loc["0 раз", "prob"])) < 1e-12 and abs(t["prob"].iloc[:3].sum() - 1) < 1e-12


def test_weekend_table_known_answer_and_mutant(tmp_path) -> None:
    d = pd.to_datetime(["2024-12-27", "2024-12-28", "2024-12-30", "2025-01-04", "2025-01-05", "2025-01-06"])  # пт, сб, пн, сб, вс, пн
    L = pd.DataFrame({"date": d, "ticker": "A", "a": 1.0})
    want = {"rows_osn": 6, "rows_weekend": 3, "dates_weekend": 3, "rows_saturday": 2, "rows_sunday": 1, "rows_weekend_before_2025": 1, "dates_weekend_before_2025": 1,
            "rows_sunday_before_2025": 0, "rows_weekend_2025": 2, "rows_nowk": 3}
    got = X.weekend_table(L).set_index("item")["value"].to_dict()
    assert got == want
    assert mutant(tmp_path, X, 'dt.dayofweek >= 5', 'dt.dayofweek > 5').weekend_table(L).set_index("item")["value"].to_dict() != want


def _nowk_tables(n_ok: int) -> dict:
    s = pd.DataFrame([{"version": "UPR8.XG22.L6", "window": "nowk", "min": 1.0, "min_ticker": "MTLR", "max": 1.1003, "max_ticker": "HYDR", "n_ok": n_ok, "n": 17}])
    p1 = pd.DataFrame([{"version": "UPR8.XG22.L6", "window": "nowk", "m17": 1.0736, "ok": True}])
    b = pd.DataFrame([{"window": "nowk", "scheme": "даты, блок 44 (основная)", "share_ge": 0.409}])
    w = pd.DataFrame({"item": ["rows_osn", "rows_weekend", "dates_weekend", "rows_weekend_before_2025", "dates_weekend_before_2025", "rows_sunday_before_2025"], "value": [39488, 1201, 72, 119, 7, 0]})
    return {"P2_SVODKA": s, "P1_TOCHKA": p1, "P4_BUTSTRAP": b, "P7_VYHODNYE": w}


def test_nowk_reference_line_names_p2_failure_and_definition() -> None:
    text = h22_doc.nowk_line(_nowk_tables(16))
    assert "П2 не выполнено: 16 из 17" in text and "HYDR" in text and "1,1003" in text and "1201" in text and "39488" in text and "рабочие субботы" in text and "m17_extra" in text
    assert "П2 выполнено" in h22_doc.nowk_line(_nowk_tables(17))  # при 17 из 17 — не «не выполнено»


REAL = h22_run.OUT / "P8_TOP10.csv"
VER = h22_run.ROOT / "docs/plany/xgb/proverki"


@pytest.mark.skipif(not (REAL.exists() and (VER / "V22_DATES_TOP40.csv").exists() and (S.ROOT / "data/regen/gl3v/UPR8/UPR8.XG22.L6_add_s42.parquet").exists()), reason="нет рядов или файлов проверяющего")
def test_p8_agrees_with_independent_verifier_numbers() -> None:
    """Сверка с проверяющим (`V22_DATES*.csv`, его код из parquet): первые 10 дат и вклады, число дат на 50 %, М17 без k дат."""
    top = pd.read_csv(REAL, parse_dates=["date"])
    ver = pd.read_csv(VER / "V22_DATES_TOP40.csv", parse_dates=["date"]).head(10)
    assert list(top["date"]) == list(ver["date"]) and np.allclose(top["contrib"], ver["vklad_M17"], rtol=0, atol=1e-9)
    v = pd.read_csv(VER / "V22_DATES.csv").set_index("item")
    s = pd.read_csv(h22_run.OUT / "P8_SVODKA.csv").set_index("item")["value"]
    assert int(float(s["dates_to_50"])) == int(v.loc["dates_to_half_M17", "value"]) and int(float(s["n_dates"])) == int(v.loc["n_dates", "value"])
    w = pd.read_csv(h22_run.OUT / "P8_BEZ_DAT.csv").set_index("k")["m17_without"]
    for k in (1, 5, 10):
        assert abs(w[k] - v.loc[f"without_worst_{k}", "m17_point"]) < 1e-9, k
