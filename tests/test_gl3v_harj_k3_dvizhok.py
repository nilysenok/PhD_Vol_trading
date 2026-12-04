"""HARJ-K3, движок на синтетике с известным ответом (карточка круга 3, разд. 6): T1 оценка по тикеру, T2 PIT, T3 окно S4-k, T4 S5, T5 дефектные пары, T9 минимум наблюдений, T10 фильтр S3*, T11 нет строк после 31.12.2025,
T12 цель и столбцы скачков; L1 при h = 1 ≡ S1. Каждый мутант — копия модуля с одной подложенной правкой (в памяти) — обязан уронить свою проверку. Сети и реальных данных нет."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S
from models_v2.gl3v.t1 import feat
from tests.test_gl3v_harj_k3_kit import PKG, _truth, killed, load_mutant, prep, raw_panel

DVIZH = f"{PKG}.k3_dvizhok"


def mut(old: str, new: str, tag: str):
    return load_mutant(DVIZH, old, new, tag)


@pytest.fixture(scope="module")
def exact_dev():
    return prep(raw_panel(exact=True), "dev")


@pytest.fixture(scope="module")
def noisy_dev():
    return prep(raw_panel(seed=2, scale=True, spike=("SBER", "2018-05-14")), "dev")


@pytest.fixture(scope="module")
def defected():
    return prep(raw_panel(seed=3, defect=("IRAO", "2015-01-20")), "dev")


def n_expected(p, st, h, a, t, flags=None) -> int:
    """Независимый подсчёт обучающих пар бумаги t якоря a: i-я строка бумаги, полные окна (i ≥ 22 у пятискачковых, ≥ 21 иначе), цель есть, правило окна якоря, без дефектных."""
    g = p[p["ticker"] == t].reset_index(drop=True)
    first = 22 if st.nj == 5 else 21
    ok = (np.arange(len(g)) >= first) & g[f"y{h}"].notna().to_numpy()
    if st.closed:
        ok &= (g[f"tp{h}"] <= pd.Timestamp(a - 1, 12, 31)).to_numpy()
    else:
        ok &= (g["date"] <= pd.Timestamp(a - 2, 12, 31)).to_numpy()
        if st.window:
            ok &= (g["date"].dt.year >= a - 1 - st.window).to_numpy()
    if flags is not None:
        ok &= ~flags[(p["ticker"] == t).to_numpy()]
    return int(ok.sum())


# ---- T1 ----
def check_per_ticker(mod, p) -> None:
    fr, info = mod.forecast(p, S.BY_N["S1"], 1, "dev")
    for a in S.DEV_YEARS:
        for k, t in enumerate(S.TICKERS):
            beta, gamma = _truth(k)
            c = np.array(info[a][t]["coef"])
            assert np.allclose(c[:3], beta, atol=1e-7) and np.allclose(c[3:8], gamma, atol=1e-7), f"{t} {a}: коэффициенты не равны истинным"
    assert np.allclose(fr["f"], fr["rv"], rtol=1e-6), "прогноз без шума обязан совпасть с фактом"


def test_t1_known_answer_per_ticker(exact_dev):
    check_per_ticker(D, exact_dev)
    assert len({tuple(np.round(_truth(k)[0], 6)) for k in range(17)}) > 3  # коэффициенты у бумаг разные


def test_t1_mutant_pool_instead_of_tickers(exact_dev):
    m = mut("    i = tr[tk[tr] == t]\n    if len(i) < S.N_MIN:", "    i = tr\n    if len(i) < S.N_MIN:", "t1pool")
    assert killed(check_per_ticker, m, exact_dev)


# ---- T2, T3 ----
def check_pit_counts(mod, p, st, h=1) -> None:
    fr, info = mod.forecast(p, st, h, "dev")
    for a in S.DEV_YEARS:
        pit = info[a]["_pit"]
        if st.closed:
            assert pd.Timestamp(pit["max_tp"]) <= pd.Timestamp(a - 1, 12, 31)
        else:
            assert pd.Timestamp(pit["max_date"]) <= pd.Timestamp(a - 2, 12, 31) and pd.Timestamp(pit["max_tp"]) < pd.Timestamp(a, 1, 1)
        for t in S.TICKERS:
            assert info[a][t]["n"] == n_expected(p, st, h, a, t), f"{st.id} {t} {a}: n_train {info[a][t]['n']} ≠ {n_expected(p, st, h, a, t)}"


@pytest.mark.parametrize("n", ["S1", "L2", "S4-2", "S4-3", "S4-4", "S2"])
def test_t2_t3_pit_and_windows(noisy_dev, n):
    check_pit_counts(D, noisy_dev, S.BY_N[n], 5)


def test_t2_l2_uses_closed_pairs_only_up_to_prev_year(noisy_dev):
    _, i1 = D.forecast(noisy_dev, S.BY_N["S1"], 22, "dev")
    _, i2 = D.forecast(noisy_dev, S.BY_N["L2"], 22, "dev")
    assert all(i2[a]["AFLT"]["n"] > i1[a]["AFLT"]["n"] for a in S.DEV_YEARS)  # L2 берёт год Y−1 (закрытые пары), diss — нет


MUTANTS_PIT = [
    ("закрыто + 1", "return pd.Timestamp(a - 2, 12, 31)", "return pd.Timestamp(a - 1, 12, 31)", "S1", 5),
    ("L2: t⁺ ≤ 31.12.Y", "np.datetime64(pd.Timestamp(a - 1, 12, 31)))", "np.datetime64(pd.Timestamp(a, 12, 31)))", "L2", 5),
    ("окно k + 1", "pd.DateOffset(years=st.window)", "pd.DateOffset(years=st.window + 1)", "S4-3", 5),
    ("окно от 31.12.(Y−1)", "train_end(a) - pd.DateOffset", "pd.Timestamp(a - 1, 12, 31) - pd.DateOffset", "S4-2", 5),
]


@pytest.mark.parametrize("title,old,new,n,h", MUTANTS_PIT, ids=[m[0] for m in MUTANTS_PIT])
def test_t2_t3_mutants(noisy_dev, title, old, new, n, h):
    assert killed(check_pit_counts, mut(old, new, "pit" + n), noisy_dev, S.BY_N[n], h)


# ---- T4 ----
def check_s5(mod, p) -> None:
    X, ok = mod.design(p, S.BY_N["S5"])
    g = p[p["ticker"] == "LKOH"]
    rv, ix = g["rv"].to_numpy(), np.flatnonzero((p["ticker"] == "LKOH").to_numpy())
    i = 300
    assert np.allclose(X[ix[i], :3], np.log([rv[i], rv[i - 4:i].mean(), rv[i - 21:i - 4].mean()]), atol=1e-12), "S5: окна не t; t−1…t−4; t−5…t−21"
    Xo, _ = mod.design(p, S.BY_N["S1"])
    assert not np.allclose(X[ix[i], 1], Xo[ix[i], 1]), "непересекающиеся окна совпали с пересекающимися"
    lv = dataclasses.replace(S.BY_N["S3u"], nov=True)
    a, _ = mod.forecast(p, lv, 5, "dev")
    b, _ = mod.forecast(p, S.BY_N["S3u"], 5, "dev")
    assert np.allclose(a["f"], b["f"], rtol=1e-6), "в уровнях окна S5 дают то же линейное пространство → те же прогнозы"


def test_t4_s5_windows(noisy_dev):
    check_s5(D, noisy_dev)


@pytest.mark.parametrize("old,new", [('    if not nov:\n        return np.column_stack(feat.rv_block(p, "d0"))', '    if True:\n        return np.column_stack(feat.rv_block(p, "d0"))'),
                                     ("rolling(4).mean().shift(1)", "rolling(5).mean()")])
def test_t4_mutants(noisy_dev, old, new):
    assert killed(check_s5, mut(old, new, "s5"), noisy_dev)


# ---- T5 ----
def check_defects(mod, p) -> None:
    days = mod.scan_days(p)
    assert len(days) == 1 and days["ticker"].iloc[0] == "IRAO" and str(days["date"].iloc[0].date()) == "2015-01-20"
    for n, h, want in [("S1", 1, 24), ("S1", 22, 24), ("S3k", 5, 24), ("L3", 5, 24), ("S2", 5, 23), ("S3u1", 1, 23), ("K0", 5, 23), ("L1", 1, 24), ("L1", 5, 28), ("L1", 22, 45)]:
        c = mod.excluded_counts(p, S.BY_N[n], h, days)
        assert c["pairs"] == want, f"{n} h{h}: исключено {c['pairs']} пар, ожидалось {want}"
        assert c["in_eval"] == 0, "дефектные пары среди строк оценки"
    st = S.BY_N["S1"]
    fl = mod.defect_flags(p, days, st, 5)
    fr, info = mod.forecast(p, st, 5, "dev")
    for a in S.DEV_YEARS:
        assert info[a]["IRAO"]["n"] == n_expected(p, st, 5, a, "IRAO", fl), "в обучении остались дефектные пары"
    eval_rows = int(((p["date"].dt.year.between(2017, 2021)) & p["y5"].notna()).sum())
    assert len(fr) == eval_rows, "строки оценки изменены исключением"


def test_t5_defect_pairs(defected):
    check_defects(D, defected)


MUT_DEF = [("пары в обучении", "    if excl:\n        base &= ~defect_flags(p, scan_days(p), st, h)", "    if False:\n        base &= ~defect_flags(p, scan_days(p), st, h)"),
           ("цель не проверена", "    elif j - h >= 0:\n                f[j - h] = True", "    elif False:\n                f[j - h] = True")]


@pytest.mark.parametrize("title,old,new", MUT_DEF, ids=[m[0] for m in MUT_DEF])
def test_t5_mutants(defected, title, old, new):
    assert killed(check_defects, mut(old, new, "def"), defected)


def check_eval_rows(mod, p) -> None:
    """Дефектный день внутри 2017–2021: его пары исключены из обучения, но строки оценки на месте."""
    st = S.BY_N["S1"]
    assert mod.excluded_counts(p, st, 5, mod.scan_days(p))["in_eval"] > 0, "проверка пуста: дефект не попал в строки оценки"
    fr, _ = mod.forecast(p, st, 5, "dev")
    assert len(fr) == int(((p["date"].dt.year.between(2017, 2021)) & p["y5"].notna()).sum()), "строки оценки изменены исключением"


def test_t5_eval_rows_untouched():
    p = prep(raw_panel(seed=6, defect=("IRAO", "2018-03-15")), "dev")
    check_eval_rows(D, p)
    m = mut('evalm = np.isfinite(p[f"y{h}"].to_numpy(dtype=float))', 'evalm = np.isfinite(p[f"y{h}"].to_numpy(dtype=float)) & ~defect_flags(p, scan_days(p), st, h)', "evalx")
    assert killed(check_eval_rows, m, p)


def test_t5_mutant_window_22_for_five_jumps(defected, monkeypatch):
    monkeypatch.setattr(S.St, "win_rows", property(lambda self: 22))
    assert killed(check_defects, D, defected)


# ---- T9 ----
def short_panel():
    return prep(raw_panel(seed=4, start="2015-06-01"), "dev")


def check_nmin(mod) -> None:
    try:
        mod.forecast(short_panel(), S.BY_N["S1"], 1, "dev")
    except mod.Inadmissible as e:
        assert "250" in str(e)
        return
    raise AssertionError("у бумаги < 250 пар, а ступень не отказана")


def test_t9_nmin_refuses_without_pool_fallback():
    check_nmin(D)


@pytest.mark.parametrize("old,new", [("    if len(i) < S.N_MIN:", "    if False:"),
                                     ('        raise Inadmissible(f"{st.id}: {t} якорь {a}: {len(i)} пар < {S.N_MIN}")', "        i = tr")])
def test_t9_mutants(old, new):
    assert killed(check_nmin, mut(old, new, "nmin"))


# ---- T10 ----
def check_filter(mod, p) -> None:
    st = S.BY_N["S3u"]
    fr, info = mod.forecast(p, st, 5, "dev")
    X, ok = mod.design(p, st)
    y = p["y5"].to_numpy()
    tk, date = p["ticker"].to_numpy(), p["date"]
    total = 0
    for a in (2017, 2018, 2019):
        for t in ("SBER", "AFLT", "VTBR"):
            m = (tk == t) & ok & np.isfinite(y) & (date <= pd.Timestamp(a - 2, 12, 31)).to_numpy()
            lo, hi, mean = y[m].min(), y[m].max(), y[m].mean()
            b = np.array(info[a][t]["coef"])
            te = (tk == t) & (date.dt.year == a).to_numpy() & np.isfinite(y)
            z = np.column_stack([X[te], np.ones(te.sum())]) @ b
            bad = ~((z >= lo) & (z <= hi))
            got = fr[(fr["ticker"] == t) & (fr["step"] == a)]
            assert int(got["repl"].sum()) == int(bad.sum()), f"{t} {a}: замен {int(got['repl'].sum())}, ожидалось {int(bad.sum())}"
            assert np.allclose(np.sort(got["f"].to_numpy()[got["repl"].to_numpy()]), mean) if bad.any() else True
            total += int(bad.sum())
    assert total > 0, "синтетика не вызвала ни одной замены — проверка пуста"


def test_t10_filter_own_ticker_and_anchor(noisy_dev):
    check_filter(D, noisy_dev)


@pytest.mark.parametrize("old,new", [("filt(z, float(yt[i].min()), float(yt[i].max()), float(yt[i].mean()))", "filt(z, float(yt[tr].min()), float(yt[tr].max()), float(yt[tr].mean()))"),
                                     ("filt(z, float(yt[i].min()), float(yt[i].max()), float(yt[i].mean()))", "filt(z, float(z.min()), float(z.max()), float(yt[i].mean()))")])
def test_t10_mutants(noisy_dev, old, new):
    assert killed(check_filter, mut(old, new, "flt"), noisy_dev)


# ---- T11 ----
def check_no_2026(mod, monkeypatch_load) -> None:
    mod._PANELS.clear()
    p = mod.load_panel("full")
    assert p["date"].max() <= pd.Timestamp("2025-12-31"), "строка прогноза позже 31.12.2025"
    last = p[p["date"] == p["date"].max()]
    assert last["y1"].notna().all() and last["y22"].notna().all(), "цели конца 2025 обязаны считаться по RV января 2026"


def test_t11_no_rows_after_2025(monkeypatch):
    raw = raw_panel(seed=5)
    monkeypatch.setattr(data, "load", lambda scope, features="diss", fill=None: data._add_targets(raw[raw["date"] <= data.CUT[scope]].sort_values(["ticker", "date"]).reset_index(drop=True)))
    check_no_2026(D, monkeypatch)
    m = mut('p = p[p["date"] <= pd.Timestamp(S.LAST_DATE)]', "p = p", "t11")
    assert killed(check_no_2026, m, monkeypatch)
    D._PANELS.clear()


# ---- T12 ----
def check_target22(mod, p) -> None:
    st = S.BY_N["S1"]
    fr, info = mod.forecast(p, st, 22, "dev")
    t, a = "LKOH", 2019
    g = p[p["ticker"] == t].reset_index(drop=True)
    s = g["rv"]
    X = np.column_stack([np.log(s), np.log(s.rolling(5).mean()), np.log(s.rolling(22).mean()), *[np.log(np.clip(g[c].to_numpy(), 1e-10, None)) for c in feat.JB]])
    y = np.log(s.shift(-22).to_numpy() + 1e-10)
    ok = np.isfinite(X).all(1) & np.isfinite(y) & (g["date"] <= pd.Timestamp(a - 2, 12, 31)).to_numpy()
    b, *_ = np.linalg.lstsq(np.column_stack([X[ok], np.ones(ok.sum())]), y[ok], rcond=None)
    assert np.allclose(info[a][t]["coef"], b, atol=1e-8), "цель h22 — RV строки t + 22 одной бумаги, регрессоры — ln окон и ln J"


def test_t12_target_is_rv_of_row_t_plus_22(noisy_dev):
    check_target22(D, noisy_dev)


def test_t12_mutant_mean_target(noisy_dev):
    assert killed(check_target22, mut('p[f"yc{h}" if st.mean else f"y{h}"]', 'p[f"yc{h}"]', "t12"), noisy_dev)


def test_l1_equals_s1_at_h1(noisy_dev):
    a, _ = D.forecast(noisy_dev, S.BY_N["L1"], 1, "dev")
    b, _ = D.forecast(noisy_dev, S.BY_N["S1"], 1, "dev")
    assert np.array_equal(a["f"].to_numpy(), b["f"].to_numpy())
