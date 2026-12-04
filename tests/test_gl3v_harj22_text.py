"""harj22: текст отчёта сверен с кодом и рядом (правило обучения, три итога против таблицы 3.2, вклады лет, год 2019 — одна величина). Сеть не нужна."""
from __future__ import annotations

import csv
import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import wf
from models_v2.gl3v.harj22 import build, meas, render, render_y, spec, src
from models_v2.gl3v.harj22 import obuch as rule

DOC = spec.OUT / "USTOYCHIVOST.md"
DATE_LITERAL = re.compile(r"\d{2}\.\d{2}\.\d{4}")


@pytest.fixture(scope="module")
def R():
    return build.compute()


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _no_gap_split(pr, year, skip_years=0, mode="purged", freq="Y", window=None, sub=0):
    """Мутант: обучение — годы < Y (без разрыва в год): год Y − 1 попал в обучение."""
    st = wf.split(pr, year, skip_years, mode, freq, window, sub)
    return st._replace(train=pr.index[pr["date"].dt.year < year].to_numpy())


# ---- 1. правило обучения: из кода проекта ----------------------------------------------------------------------------------------------
def test_rule_known_answer_and_independent_recompute():
    rows = {r["year"]: r for r in rule.describe(1)}
    assert rows[2019]["train_last"] == pd.Timestamp("2017-12-31") and rows[2019]["val_year"] == 2018 and rows[2019]["gap_years"] == 1
    assert rows[2019]["test_first"] == pd.Timestamp("2019-01-01") and rows[2019]["test_last"] == pd.Timestamp("2019-12-31")
    for y, r in rows.items():  # независимо: даты t < начала года Y − 1
        assert r["train_last"] == pd.Timestamp(y - 2, 12, 31) and r["val_year"] == y - 1 and r["anchor"] == y


def test_rule_on_real_engine_path_train_is_years_before_y_minus_1():
    """Боевая `t1s7.calc._model` (тот же вызов, что в `upr8.harj.forecast`) на синтетических парах: число обучающих строк = число пар с годом t < Y − 1."""
    from models_v2.gl3v.t1 import engine
    from models_v2.gl3v.t1s7 import calc as C7, spec as S7
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "fe"})
    assert cfg["rule"] == rule.MODE and cfg["window"] is None and cfg["freq"] == "Y"
    d = pd.date_range("2014-01-01", "2021-12-31", freq="7D")
    tk = np.array(["A", "B"] * (len(d) // 2 + 1))[: len(d)]
    pr = pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=30), "y": np.random.default_rng(0).uniform(0.5, 2, len(d))})
    X, ok = np.random.default_rng(1).normal(size=(len(d), 3)), np.ones(len(d), bool)
    sp = S7.Spec(22, "d_wm", None, "fe", 0, False, True, ("KL0",), 1)
    for a in (2018, 2019, 2021):
        n_tr = C7._model(pr, X, ok, tk, cfg, a, sp)[2]
        assert n_tr == int((pr["date"].dt.year < a - 1).sum()) and n_tr < int((pr["date"].dt.year < a).sum())


def test_report_rule_line_equals_code_and_mutants_caught(R):
    rows = rule.describe(1)
    doc = _doc()
    assert rule.check_text(doc, rows) == []
    assert rule.text(1, rows) in doc.splitlines()
    assert "31.12.2017" in rule.text(1, rows) and "31.12.2018" not in rule.text(1, rows)
    bad_rows = rule.describe(1, split=_no_gap_split)  # правило без разрыва: последняя обучающая дата 2018, разрыв 0
    assert bad_rows[2]["gap_years"] == 0 and bad_rows[2]["train_last"] == pd.Timestamp("2018-12-31")
    assert rule.check_text(doc, bad_rows)  # честный отчёт против мутантного кода: ловится
    assert rule.check_text(doc.replace(rule.text(1, rows), rule.text(1, bad_rows)), rows)  # мутантный текст против честного кода: ловится
    assert rule.check_text("без правила", rows) == ["нет строки правила обучения"]


def test_old_wrong_wording_is_gone():
    d = _doc()
    for s in ("t⁺ ≤ 31.12.2018", "двумя способами", "свойство среднего", "механика среднего", "Механика среднего"):
        assert s not in d, s


def test_rule_boundary_is_not_a_literal_in_sources():
    pkg = spec.ROOT / "models_v2/gl3v/harj22"
    for name in ("obuch.py", "render_y.py", "build.py"):
        assert not DATE_LITERAL.search((pkg / name).read_text(encoding="utf-8")), name
    assert "rule.text(" in (pkg / "render.py").read_text(encoding="utf-8")  # правило в отчёте — только из `rule.text`
    assert DATE_LITERAL.search("до 31.12.2017")  # сканер видит литерал: мутант «граница вписана» ловится


def test_refs_point_to_tokens_and_vanish_loudly():
    for key, (path, a, b) in rule.REFS.items():
        r = rule.ref(key)
        n = int(re.search(r":(\d+)", r).group(1))
        assert a in (rule.PKG / path).read_text(encoding="utf-8").splitlines()[n - 1], key
    rule.REFS["x"] = ("common/wf.py", "нет такого токена", None)
    try:
        with pytest.raises(StopIteration):
            rule.ref("x")
    finally:
        del rule.REFS["x"]


# ---- 2. три итога и таблица 3.2 -------------------------------------------------------------------------------------------------------
def _tab32_independent():
    with open(spec.TAB32, encoding="utf-8", newline="") as f:
        r = [x for x in csv.DictReader(f) if x["строка"] == "Среднее 2017-2025" and x["столбец"] == "QLIKE H = 22"]
    assert len(r) == 1
    return float(r[0]["итоговый"]), int(r[0]["n"])


def test_totals_known_values_and_both_numbers_shown_with_labels(R):
    itog, n = _tab32_independent()
    assert (itog, n) == (0.925768, 39236) and build.tab32()["itog"] == itog
    t = R["totals"]
    assert abs(t["mean_pooled"] - 0.9260) < 5e-5 and abs(t["mean_m17y"] - 0.9258) < 5e-5 and abs(t["m17_full"] - 0.8953) < 5e-5
    d = _doc()
    assert "0,925768" in d and "39236" in d and "0,9260" in d and "Поэтому «0,9260» не называется числом таблицы 3.2" in d
    assert abs(float(R["weights"]["pool_all"].iloc[0]) - R["D"]["full"]["a"].mean()) < 1e-15


def test_mutation_n1_keys_total_given_as_table_32_number_caught(R):
    """Мутант: итог на ключах N1 выдан за число таблицы 3.2 — текст теряет 0,925768 и число строк таблицы; независимое чтение таблицы это видит."""
    bad = {**R, "tab32": {**R["tab32"], "itog": R["totals"]["mean_pooled"], "n": len(R["D"]["full"])}}
    honest, mutant = "\n".join(render_y.sec_years(R)), "\n".join(render_y.sec_years(bad))
    itog, n = _tab32_independent()
    assert f"{itog:.6f}".replace(".", ",") in honest and str(n) in honest
    assert f"{itog:.6f}".replace(".", ",") not in mutant and str(n) not in mutant


def test_mutation_build_tab32_wrong_row_or_column_stops(monkeypatch):
    monkeypatch.setattr(spec, "TAB32_COL", "QLIKE H = 5")
    assert build.tab32()["itog"] != 0.925768
    monkeypatch.setattr(spec, "TAB32_ROW", "нет такой строки")
    with pytest.raises(src.Stop):
        build.tab32()


# ---- 3. веса, вклады, пороги: пересчёт из сырого ряда ---------------------------------------------------------------------------------------
def _raw(R):
    path = next(spec.ROOT / k for k in R["D"]["shas"] if k.endswith("_full.parquet"))
    d = pd.read_parquet(path, columns=["date", "ticker", "rv", "f"])
    d = d[d["rv"] > 0]
    r = d["rv"].to_numpy() / d["f"].to_numpy()
    return d.assign(l=r - np.log(r) - 1.0, y=pd.to_datetime(d["date"]).dt.year)


def test_weights_contributions_thresholds_equal_independent_recompute(R):
    d = _raw(R)
    N, P = len(d), d["l"].mean()
    pooled = d.groupby("y")["l"].mean()
    n_y = d.groupby("y").size()
    n_i = d.groupby("ticker").size()
    c = {y: np.mean([d[(d["ticker"] == t) & (d["y"] == y)]["l"].sum() / n_i[t] for t in n_i.index]) for y in range(2017, 2026)}
    w = R["weights"]
    M = R["totals"]["m17_full"]
    for y in range(2017, 2026):
        assert abs(w.loc[y, "w"] - n_y[y] / N) < 1e-12 and abs(w.loc[y, "contrib"] - c[y]) < 1e-12
        assert abs(w.loc[y, "thr"] - (0.9 + (P - 0.9) / (n_y[y] / N))) < 1e-12
        assert abs(w.loc[y, "dmean"] - (1 / 9 - n_y[y] / N) * pooled[y]) < 1e-12
        assert (pooled[y] < w.loc[y, "thr"]) == meas.lose(R["without_year"][y])  # порог = граница «цель теряется» для всех девяти лет
    assert abs(sum(c.values()) - M) < 1e-12 and abs(w["dmean"].sum() - (pooled.mean() - P)) < 1e-12
    assert abs(c[2022] / M - 0.4261) < 5e-5 and abs(c[2020] / M - 0.1312) < 5e-5 and abs(c[2022] - 0.3815) < 5e-5 and abs(c[2020] - 0.1175) < 5e-5
    assert abs(w.loc[2022, "w"] - 0.1006) < 5e-5 and abs(w.loc[2025, "w"] - 0.1362) < 5e-5
    assert abs(w.loc[2022, "dmean"] - 0.0399) < 5e-5 and abs(w.loc[2025, "dmean"] + 0.0178) < 5e-5 and abs(pooled.mean() - P - 0.0307) < 5e-5


def test_numbers_in_report_and_csv_equal_weights(R):
    d = _doc()
    for s in ("0,3815 (42,6 %)", "0,1175 (13,1 %)", "2022 +0,0399", "2025 −0,0178", "0,8533 (2022)", "0,8655 (2025)", "2022 — 0,1006", "2025 — 0,1362"):
        assert s in d, s
    with open(spec.OUT / "H22_YEARS.csv", encoding="utf-8", newline="") as f:
        rows = {r["year"]: r for r in csv.DictReader(f)}
    for y in range(2017, 2026):
        assert abs(float(rows[str(y)]["contrib_m17_full"]) - R["weights"].loc[y, "contrib"]) < 1e-15
        assert abs(float(rows[str(y)]["goal_threshold"]) - R["weights"].loc[y, "thr"]) < 1e-15
    assert abs(float(rows["m17_full"]["contrib_m17_full"]) - R["totals"]["m17_full"]) < 1e-12


def _syn(years=(2017, 2018, 2019)):
    rng = np.random.default_rng(5)
    rows = [(f"T{i}", y, float(v)) for i in range(17) for y in years for v in rng.uniform(0.2, 2.0, 10 + 3 * i + (y - 2017))]  # 17 бумаг, разное число строк
    L = pd.DataFrame(rows, columns=["ticker", "year", "a"])
    return L


def test_weights_known_answer_synthetic_and_mutants():
    years = (2017, 2018, 2019)
    L = _syn(years)
    w = meas.weights(L, years)
    assert abs(w["contrib"].sum() - meas.m17_of(L, years)) < 1e-12 and abs(w["w"].sum() - 1) < 1e-12
    pooled = L.groupby("year")["a"].mean()
    assert abs(w["dmean"].sum() - (pooled.mean() - L["a"].mean())) < 1e-12
    mut = (1.0 / 3 + w["w"]) * pooled  # мутант: перепутан знак (1/n + w вместо 1/n − w)
    assert abs(mut.sum() - (pooled.mean() - L["a"].mean())) > 1e-3
    mut_c = (L.groupby("year")["a"].sum() / len(L))  # мутант: вклад без нормировки по строкам бумаги
    assert abs(mut_c.sum() - meas.m17_of(L, years)) > 1e-4
    for y in years:  # порог: пул года ниже порога ⇔ исключение года поднимает М17 выше GOAL при GOAL между значениями
        assert (pooled[y] < w.loc[y, "thr"]) == ((L["a"].sum() - L[L["year"] == y]["a"].sum()) / (len(L) - (L["year"] == y).sum()) > spec.GOAL)


# ---- 4. год 2019: одна величина --------------------------------------------------------------------------------------------------------
def test_2019_protocol_file_bitwise_equal_to_series_year(R):
    s = R["same2019"]
    assert s["bitwise"] and s["n_series"] == s["n_file"] == 4284 and s["file"] == "T2019.HARJ.both.F13_h22.parquet"
    full = src._frame(R["D"]["files"]["full"])
    full = full[full["date"].dt.year == 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
    p = pd.read_parquet(spec.T2019_DIR / s["file"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert np.array_equal(full["f"].to_numpy().view("i8"), p["f_s0"].to_numpy().view("i8")) and np.array_equal(full["rv"].to_numpy().view("i8"), p["rv"].to_numpy().view("i8"))
    d = _doc()
    assert "Это одна величина, а не два способа: файл протокола побитно равен" in d and "не является независимым подтверждением" in d


def test_mutation_bitwise_one_ulp_or_swapped_keys_caught():
    a = pd.DataFrame({"date": pd.date_range("2019-01-01", periods=4), "ticker": list("ABAB"), "rv": [1.0, 2.0, 3.0, 4.0], "f": [1.1, 2.2, 3.3, 4.4]})
    assert build.bitwise_equal(a, a.sample(frac=1, random_state=1))
    b = a.copy()
    b.loc[2, "f"] = np.nextafter(b.loc[2, "f"], 10.0)  # один ulp
    assert not build.bitwise_equal(a, b)
    assert not build.bitwise_equal(a, a.assign(ticker=list("BABA")))
    assert not build.bitwise_equal(a, a.iloc[:3])
    assert not build.bitwise_equal(a, a.assign(rv=a["rv"] + 1e-300 + 1e-15))


# ---- 5. первая строка ------------------------------------------------------------------------------------------------------------------
def test_first_line_is_conclusion_with_numbers_from_data(R):
    first = _doc().splitlines()[0]
    assert first == render.first_line(R)
    assert first.startswith("Вывод: цель 0,900 выполнена по точке (М17 full 0,8953, запас 0,52 %); доля бутстрап-реплик с М17* ≤ 0,900 — 56,2 %")
    assert abs(R["boots"][0]["share_le"] - 0.562) < 5e-4 and abs((spec.GOAL - R["point"]) / spec.GOAL - 0.0052) < 5e-5
