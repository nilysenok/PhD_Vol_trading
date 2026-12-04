"""HARJ-K2, записанные выходы: числа таблиц равны независимому пересчёту из рядов (свой QLIKE и среднее по бумагам, без функций пакета), скан — один день IRAO, исключено 23 пары на якорь и горизонт, выбор — первая прошедшая,
ключи рядов с исключением = круг 1, контроль воспроизведения круга 1 ≤ 1e-9, реестр (14 пар LS2.*, регистрация раньше рядов), `--check` зелёный. Читает только записанное; обучения нет."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k2 import out, reg, run, spec as S

pytestmark = pytest.mark.skipif(not (S.OUT / "CONTROL.json").exists(), reason="прогон круга 2 ещё не выполнен")


def m17_own(fr: pd.DataFrame, years) -> float:
    d = fr[(fr["rv"] > 0)].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year.isin(list(years))]
    r = d["rv"] / d["f"]
    d["q"] = r - np.log(r) - 1.0
    return float(d.groupby("ticker")["q"].mean().mean())


def series(st, w):
    d = pd.read_parquet(S.series_path(st.h, st.n, w))
    d["date"] = pd.to_datetime(d["date"])
    return d[pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31")] if w == "dev" else d


def test_stupeni_numbers_equal_independent_recomputation():
    t = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#")
    assert len(t) == 14
    for r in t.itertuples():
        st = S.BY_ID[r.id]
        assert abs(m17_own(series(st, "dev"), S.DEV_YEARS) - r.М17_dev_круг2) < 1.1e-6
        assert abs(m17_own(series(st, "full"), S.FULL_YEARS) - r.М17_full_круг2) < 1.1e-6
        c1 = pd.read_parquet(S.circle1_path(st, "full"))
        assert abs(m17_own(c1, S.FULL_YEARS) - r.М17_full_круг1) < 1.1e-6


def test_skan_one_day_and_23_pairs_per_anchor():
    d = pd.read_csv(S.DOCS / "SKAN.csv", comment="#")
    days = d[d["вид"] == "день"]
    assert list(days["бумага"]) == ["IRAO"] and list(days["дата"]) == ["2015-01-20"] and float(days["отношение"].iloc[0]) > 100
    pairs = d[d["вид"] == "пары"]
    assert len(pairs) == 18 and (pairs["исключено"] == 23).all() and set(pairs["h"]) == {1, 5}
    assert (d[d["вид"] == "оценка"]["исключено"] == 0).all()


def test_selection_is_first_passing_and_keys_equal_circle1():
    w, dev = json.loads((S.OUT / run.WALK).read_text()), json.loads((S.OUT / run.DEV).read_text())
    for h in S.HORIZONS:
        q = {s.id: m17_own(series(s, "full"), S.FULL_YEARS) for s in S.STEPS[h]}
        want = next(s.id for s in S.STEPS[h] if dev["steps"][s.id]["admission"]["admitted"] and q[s.id] <= S.GOAL[h])
        assert w["chosen"][str(h)] == want
    for st in S.ALL:
        assert w["full"][st.id]["keys_vs_circle1"]["keys_equal"] and dev["steps"][st.id]["keys_vs_circle1"]["keys_equal"]
        assert w["full"][st.id]["keys_vs_circle1"]["rv_equal"] and w["full"][st.id]["keys_vs_circle1"]["tp_equal"]


def test_control_reproduces_circle1_to_1e9_all_14():
    c, dev = json.loads((S.OUT / run.CONTROL).read_text()), json.loads((S.OUT / run.DEV).read_text())
    assert len(c) == 14
    for st in S.ALL:
        for cmp in (c[st.id]["compare"], dev["steps"][st.id]["control"]):
            assert cmp["ok"] and cmp["max_rel_f"] <= S.TOL_REPRO and cmp["keys_equal"]


def test_goda_two_averagings_and_2019():
    g = pd.read_csv(S.DOCS / "GODA.csv", comment="#")
    w = json.loads((S.OUT / run.WALK).read_text())
    for h in S.HORIZONS:
        st = S.BY_ID[w["chosen"][str(h)]]
        fr = series(st, "full")
        fr = fr[fr["rv"] > 0].assign(year=lambda d: d["date"].dt.year)
        r = fr["rv"] / fr["f"]
        fr["q"] = r - np.log(r) - 1.0
        rows = g[(g["горизонт"] == h) & g["год"].astype(str).isin([str(y) for y in S.FULL_YEARS])]
        rows = rows.set_index(rows["год"].astype(str))
        pooled = fr.groupby("year")["q"].mean()
        by_t = fr.groupby(["year", "ticker"])["q"].mean().groupby("year").mean()
        for y in S.FULL_YEARS:
            assert abs(rows.loc[str(y), "по_годам_табл32"] - pooled[y]) < 1.1e-6 and abs(rows.loc[str(y), "по_бумагам"] - by_t[y]) < 1.1e-6
        tot = g[(g["горизонт"] == h) & g["год"].astype(str).str.startswith("итог")].iloc[0]
        assert abs(tot["по_годам_табл32"] - pooled.mean()) < 1.1e-6 and abs(tot["по_бумагам"] - m17_own(series(st, "full"), S.FULL_YEARS)) < 1.1e-6


def test_registry_and_check_green():
    assert reg.check() == [] and out.check() == []
    rs = [r for r in reg.rows() if r["id"].startswith("LS2.")]
    assert len([r for r in rs if r["kind"] == "reg"]) == 14 and len([r for r in rs if r["kind"] == "res"]) == 14
    assert {(r["id"], r["h"]) for r in rs if r["kind"] == "reg"} == {(s.id, str(s.h)) for s in S.ALL}
