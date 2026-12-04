"""HARJ-K2, известный ответ на синтетике: дефектный день (цена ×107, RV ×10⁴) в обучении сдвигает коэффициенты ступени 1а; исключение дефектных пар по ПРАВИЛУ (скан по цене, окно из 22 строк и цель) возвращает их к истинным
и совпадает побитно с чистой панелью при том же наборе исключённых пар; σ̂² считается без дефектных пар; строки оценки не меняются. Сеть и реальные данные не нужны."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_k2 import core, defect, spec as S
from models_v2.gl3v.harj_h1 import kit
from models_v2.gl3v.t1 import engine

TRUE = np.array([0.25, 0.30, 0.30, 0.0, 2e-5])  # β_d, β_w, β_m, γ_J, α процесса в уровнях
DEFECT = ("BBB", "2012-03-14")


def synth_raw(seed: int = 3, defect_at=None, start="2009-01-05", end="2019-12-31", tickers=("AAA", "BBB", "CCC")) -> pd.DataFrame:
    """rv_{t+1} = (α + β_d rv + β_w w + β_m m)·exp(0.3ε − 0.045): условное среднее линейно в уровнях; J независим от rv; close — случайное блуждание.
    defect_at = (бумага, дата): RV дня ×10⁴ и цена закрытия ×107 с этого дня (корпоративное действие без корректировки)."""
    rng, rows, days = np.random.default_rng(seed), [], pd.bdate_range(start, end)
    for t in tickers:
        rv = np.full(len(days), 1.33e-4)
        for i in range(22, len(days) - 1):
            lin = TRUE[4] + TRUE[0] * rv[i] + TRUE[1] * rv[i - 4:i + 1].mean() + TRUE[2] * rv[i - 21:i + 1].mean()
            rv[i + 1] = lin * np.exp(0.3 * rng.standard_normal() - 0.045)
        close = 10 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(days))))
        jump = rng.random(len(days)) * 1e-5
        if defect_at and defect_at[0] == t:
            k = int(np.searchsorted(days, pd.Timestamp(defect_at[1])))
            rv[k] *= 1e4
            close[k:] *= 107.0
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "jump": jump, "close": close}))
    return pd.concat(rows, ignore_index=True)


def synth(**kw) -> pd.DataFrame:
    return kit.finish(synth_raw(**kw))


def setup(p: pd.DataFrame, st: S.St):
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": st.svob})
    X, ok = core.design(p, st)
    return cfg, X, ok, data.pairs(p, st.h), p["ticker"].to_numpy()


def anchor(p, st, bad, excl, a=2017, mod=core) -> dict:
    cfg, X, ok, pr, tk = setup(p, st)
    return mod.fit_anchor(X, ok, pr, tk, cfg, a, st, bad, excl)


@pytest.fixture(scope="module")
def panels():
    p1 = synth(defect_at=DEFECT)
    return {"clean": synth(), "bad": p1, "days": defect.scan(p1), "st": S.by(1, "1a")}


def check_pairs(mod, p, days) -> None:
    """Дефектных пар горизонта h ровно 23: цель (строка t + h) и 22 строки окна; ключи — именно эти строки бумаги."""
    for h in (1, 5):
        bad = mod.bad_pairs(p, days, h)
        assert len(bad) == 23, f"h={h}: {len(bad)} пар"
        g = p[p["ticker"] == DEFECT[0]].reset_index(drop=True)
        j = int(g.index[g["date"] == pd.Timestamp(DEFECT[1])][0])
        want = set(g.loc[list(range(j, j + 22)) + [j - h], "date"])
        assert {d for t, d in bad} == want and {t for t, d in bad} == {DEFECT[0]}


def test_scan_finds_defect_by_rule_and_nothing_else(panels):
    d = panels["days"]
    assert len(d) == 1 and d.loc[0, "ticker"] == DEFECT[0] and d.loc[0, "date"] == pd.Timestamp(DEFECT[1])
    assert d.loc[0, "ratio"] > 100 and d.loc[0, "rv"] > 0.5
    assert defect.scan(panels["clean"]).empty


def test_scan_rule_has_no_date_list_and_respects_threshold():
    p = synth(defect_at=("AAA", "2011-06-01"))
    assert list(defect.scan(p)["ticker"]) == ["AAA"]
    q = p.copy()
    q.loc[q["ticker"] == "AAA", "close"] = np.where(q.loc[q["ticker"] == "AAA", "date"] >= "2011-06-01", q.loc[q["ticker"] == "AAA", "close"] / 107.0 * 4.0, q.loc[q["ticker"] == "AAA", "close"])
    assert defect.scan(q).empty, "скачок цены в 4 раза (меньше 5) дефектом не считается"


def test_bad_pairs_target_and_window(panels):
    check_pairs(defect, panels["bad"], panels["days"])


def test_defect_shifts_coefficients_and_exclusion_returns_truth(panels):
    st, p = panels["st"], panels["bad"]
    bad = defect.bad_pairs(p, panels["days"], 1)
    raw, fixed = anchor(p, st, bad, False), anchor(p, st, bad, True)
    e_raw, e_fix = np.abs(raw["coef"] - TRUE)[:3].max(), np.abs(fixed["coef"] - TRUE)[:3].max()
    assert e_raw > 0.2 and abs(raw["coef"][3]) > 10, "дефектная строка обязана сдвинуть коэффициенты (наклоны и скачок)"
    assert e_fix < 0.15 and e_fix < 0.6 * e_raw and abs(fixed["coef"][3]) < 3, "исключение по правилу возвращает коэффициенты к истинным"
    assert fixed["n_excl"] == 23 and raw["n_excl"] == 0 and fixed["n_train"] == raw["n_train"] - 23


def test_exclusion_equals_clean_panel_with_same_pairs_removed(panels):
    """Известный ответ без шума: на чистой панели (те же значения вне дефектных пар) с тем же набором исключённых пар коэффициенты и σ̂² совпадают побитно."""
    st, p = panels["st"], panels["bad"]
    bad = defect.bad_pairs(p, panels["days"], 1)
    a, b = anchor(p, st, bad, True), anchor(panels["clean"], st, bad, True)
    assert np.array_equal(a["coef"], b["coef"]) and a["s2"] == b["s2"] and a["n_train"] == b["n_train"]


def test_sigma2_without_defect_pairs_is_small(panels):
    st, p = panels["st"], panels["bad"]
    bad = defect.bad_pairs(p, panels["days"], 1)
    assert anchor(p, st, bad, False)["s2"] > 100 * anchor(p, st, bad, True)["s2"]


def keys(fr: pd.DataFrame) -> set:
    return set(zip(fr["date"], fr["ticker"]))


def check_eval_keys(mod) -> None:
    """Дефект в годе оценки (2018): исключённые из обучения пары остаются строками оценки — ключи ряда те же, что без исключения."""
    p = synth(defect_at=("CCC", "2018-05-16"))
    st = S.by(1, "1a")
    bad = defect.bad_pairs(p, defect.scan(p), 1)
    on, _ = mod.forecast_rows(p, st, "dev", bad, True)
    off, _ = mod.forecast_rows(p, st, "dev", bad, False)
    assert keys(on) == keys(off) and len(on) == len(off)
    assert pd.Timestamp("2018-05-16") in set(on.loc[on["ticker"] == "CCC", "date"])
    assert np.array_equal(on["y"].to_numpy(), off["y"].to_numpy())


def test_evaluation_rows_keep_defect_pairs():
    check_eval_keys(core)


def test_exclusion_off_reproduces_round1_h1_and_h5_engines():
    """Контроль на синтетике: excl = False — ряд закрытого движка круга 1 (h1: `harj_h1.calc.forecast`, h5: `harj_h5.engine.forecast`) побитно."""
    from models_v2.gl3v.harj_h1 import calc as K1, spec as S1  # noqa: PLC0415
    from models_v2.gl3v.harj_h5 import engine as E5  # noqa: PLC0415

    p = synth(defect_at=DEFECT)
    for n in ("1a", "1b", "1v", "2", "3", "4", "5"):
        old, _ = K1.forecast(p, S1.BY_N[n], "dev")
        new, _ = core.forecast_rows(p, S.by(1, n), "dev", core.NO_BAD, False)
        f = core._frame_h1(new, S.by(1, n), "dev") if S.by(1, n).kal != "KL1" else None
        if f is not None:
            assert np.array_equal(old["f"].to_numpy(), f["f"].to_numpy()) and np.array_equal(old["date"].to_numpy(), f["date"].to_numpy())
    for n in ("1a", "1b", "1v", "2", "3", "4"):
        st = S.by(5, n)
        old = E5.forecast(p, st.form, st.svob, st.rv, st.sig, st.k, [2017, 2018, 2019], 5, check_pit=False)
        new, _ = core.forecast_rows(p, st, "dev", core.NO_BAD, False)
        assert np.array_equal(old["z"].to_numpy(), new["z"].to_numpy())
        assert not st.sig or np.array_equal(old["s2"].to_numpy(), new["s2"].to_numpy())  # круг 1 считает σ̂² только у ступеней с σ̂²/2
