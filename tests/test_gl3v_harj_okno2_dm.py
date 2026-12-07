"""HARJ-OKNO2, тест Дибольда — Мариано окон против O2.W62 на синтетике с известным ответом: окно со смещением прогноза хуже базовой (d < 0, «хуже»), окно с меньшим шумом лучше (d > 0, «лучше»); p Холма — на известных числах.
Мутанты: M3 знак разности потерь перепутан; M4 Холм без монотонности и без множителя (m − j + 1)."""
from __future__ import annotations

import functools
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_centr import ct_spec as CS
from models_v2.gl3v.harj_okno import ok_dm as ODM
from models_v2.gl3v.harj_okno2 import o2_dm as DM, o2_metriki as MT, o2_spec as S
from tests.s_harj_pod_kit import killed, load_mutant2

OFFSET = {"O2.W12": 0.5, "O2.W18": 0.4, "O2.W24": 0.3, "O2.W36": 0.2, "O2.W48": 0.1, "O2.W62": 0.0, "O2.RAS": 0.0}
SD = {w: (0.05 if w == S.RAS else 0.2) for w in S.IDS}  # у расширяющегося шум прогноза меньше — оно лучше базовой


def frame(days, seed: int, off: float, sd: float, h: int) -> pd.DataFrame:
    """17 бумаг; rv общий (seed 1), прогноз f = rv·exp(off + sd·N(0,1)); потери QLIKE минимальны при f = rv."""
    rows = []
    for k, t in enumerate(CS.TICKERS):
        rv = np.exp(np.random.default_rng(100 + k).normal(-7.0, 0.5, len(days)))
        e = np.random.default_rng(seed * 1000 + k).standard_normal(len(days))
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": rv * np.exp(off + sd * e), "tp": days + pd.offsets.BDay(h), "repl": False, "n_train": 300, "anchor": days[0], "f_nof": rv}))
    d = pd.concat(rows, ignore_index=True)
    return d[d["tp"] <= S.LIMIT].reset_index(drop=True)  # как в счёте: дата цели не позже 03.02.2026


@functools.lru_cache(maxsize=None)
def R():
    full, y26 = pd.bdate_range("2017-01-02", "2025-12-31"), pd.bdate_range("2026-01-05", "2026-01-23")
    out = {}
    for i, w in enumerate(S.IDS):
        out[w] = {"full": {h: frame(full, 7 + i, OFFSET[w], SD[w], h) for h in S.HORIZONS}, "y2026": {h: frame(y26, 70 + i, OFFSET[w], SD[w], h) for h in S.HORIZONS}}
    return out


def row(t, w, h, var="карточка", p="A"):
    return t[(t["okno"] == w) & (t["h"] == h) & (t["variant"] == var) & (t["period"] == p)].iloc[0]


def check_signs(t) -> None:
    for var in ("карточка", "проект"):
        for h in S.HORIZONS:
            w12, ras = row(t, "O2.W12", h, var), row(t, S.RAS, h, var)
            assert w12["mean_d"] < 0 and w12["znachimo"] == "хуже", (var, h, w12["mean_d"])
            assert ras["mean_d"] > 0 and ras["znachimo"] == "лучше", (var, h, ras["mean_d"])


def test_known_answer_worse_and_better_windows_both_variants():
    t = DM.dm_table(R())
    assert len(t) == 6 * 3 * 2 * 2 and S.BASE not in set(t["okno"])
    check_signs(t)
    assert (t["p2_holm"] >= t["p2"] - 1e-15).all() and (t["p2_holm"] <= 1).all()
    assert (row(t, "O2.W12", 5)["znachimo_holm"], row(t, S.RAS, 5)["znachimo_holm"]) == ("хуже", "лучше")


def test_m3_sign_swapped_is_caught():
    with mock.patch.object(ODM, "d_card", lambda L: (L["a"] - L["b"]).groupby(L["date"]).mean().sort_index().to_numpy(float)):
        t = DM.dm_table(R())
    assert row(t, "O2.W12", 5)["mean_d"] > 0, "мутант не изменил знак — тест слеп"
    assert killed(check_signs_card, t), "мутант «знак перепутан» не пойман"
    check_signs_card(DM.dm_table(R()))


def check_signs_card(t) -> None:
    w12 = row(t, "O2.W12", 5)
    assert w12["mean_d"] < 0 and w12["znachimo"] == "хуже"


def check_holm(fn) -> None:
    p = [0.01, 0.04, 0.03]
    assert np.allclose(fn(p), [0.03, 0.06, 0.06]), fn(p)  # 3·0,01; max(2·0,03; 0,06); 1·0,04 → монотонно 0,06
    assert np.allclose(fn([0.5, 0.001, 0.2, 0.04]), [0.5, 0.004, 0.4, 0.12]), fn([0.5, 0.001, 0.2, 0.04])
    assert np.allclose(fn([0.3, 0.9]), [0.6, 0.9])


def test_holm_known_answer_and_nan_refused():
    check_holm(DM.holm)
    try:
        DM.holm([0.1, float("nan")])
        raise AssertionError("NaN принят")
    except ValueError:
        pass


def test_m4_holm_mutants_are_caught():
    mono = load_mutant2("models_v2.gl3v.harj_okno2.o2_dm", [("np.maximum.accumulate(adj)", "adj")], "m4a")
    mult = load_mutant2("models_v2.gl3v.harj_okno2.o2_dm", [("(m - np.arange(m)) * p[order]", "m * p[order]")], "m4b")
    assert killed(check_holm, mono.holm), "Холм без монотонности не пойман"
    assert killed(check_holm, mult.holm), "Бонферрони вместо Холма не пойман"


def check_based_scope(based) -> None:
    """`based()` подменяет базовое и список окон старого пакета на окна OKNO2 внутри блока и снимает подмену на выходе."""
    from models_v2.gl3v.harj_okno import ok_spec as OS
    before = (OS.BASE, OS.IDS)
    with based():
        assert (OS.BASE, OS.IDS) == (S.BASE, S.IDS), "внутри блока окна OKNO2 не подставлены"
    assert (OS.BASE, OS.IDS) == before, "подмена не снята после блока"


def test_holm_group_is_six_windows_inside_h_period_variant():
    t = DM.dm_table(R())
    for _, g in t.groupby(DM.GROUP):
        assert len(g) == 6
        assert np.allclose(g["p2_holm"].to_numpy(), DM.holm(g["p2"].to_numpy()))
    check_based_scope(MT.based)  # подмена списка окон действует внутри и снята после сборки
    from models_v2.gl3v.harj_okno import ok_spec as OS
    assert OS.BASE == "OK.W55" and "OK.RAS" in OS.IDS
