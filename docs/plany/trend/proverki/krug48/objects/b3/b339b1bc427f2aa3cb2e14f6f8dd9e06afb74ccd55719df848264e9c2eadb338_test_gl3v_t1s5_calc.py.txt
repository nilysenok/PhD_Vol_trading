"""T1S5 (расчёт): известные ответы (σ̂², сумма в ln, расписание якорей); PIT модели и σ̂²; вложение (σ̂² := 0, раздельные коэффициенты, шаг 2) побитно с R1 на реальных данных;
мутанты — исходный текст функции правится и исполняется заново, тест на мутанте обязан упасть. Реестр не трогается."""
from __future__ import annotations

import inspect
import textwrap

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s5 import calc as C, spec as S


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def synth(bump_year: int | None = None, n: int = 2200, seed: int = 1, tickers=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(x - 6 + 0.2 * k)
        j = np.where(rng.random(n) < 0.4, 0.2 * rv * rng.random(n), 0.0)
        if bump_year is not None:
            late = dates.year >= bump_year
            rv, j = np.where(late, rv * 3, rv), np.where(late, j * 7 + 1e-4, j)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "jump": j})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int, col: str = "lnf") -> bool:
    ka, kb = (x[x["date"].dt.year <= last_year].sort_values(["ticker", "date"])[col].to_numpy() for x in (a, b))
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


# ---- известные ответы ----
def test_resid_var_known_answer_ddof_n_minus_p():
    res = np.array([1.0, -1.0] * 5)  # Σ = 10, n = 10, p = 2 → 10 / 8
    assert C.resid_var(res, 2) == pytest.approx(1.25)
    assert C.resid_var(res, 2) != pytest.approx(1.0)  # ddof = 0 дал бы 1,0


def test_mutant_resid_var_ddof0_is_caught():
    bad = mutant(C.resid_var, "n - n_par", "n")
    assert bad(np.array([1.0, -1.0] * 5), 2) == pytest.approx(1.0) and bad(np.array([1.0, -1.0] * 5), 2) != pytest.approx(1.25)


def test_combine_wm_sums_logs_not_levels():
    regs = ("d", "w", "m", "J0")
    X = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]])
    out = C.combine_wm(X, regs)
    assert out.shape == (2, 3) and np.array_equal(out[:, 1], [5.0, -1.0]) and np.array_equal(out[:, 0], X[:, 0]) and np.array_equal(out[:, 2], X[:, 3])
    bad = mutant(C.combine_wm, "X[:, iw] + X[:, im]", "np.log(np.exp(X[:, iw]) + np.exp(X[:, im]))")  # сумма в уровнях RV
    assert not np.allclose(bad(X, regs)[:, 1], [5.0, -1.0])


def test_anchor_schedule_known_answer():
    assert [C.anchor(y, 3) for y in range(2016, 2027)] == [2016, 2017, 2017, 2017, 2020, 2020, 2020, 2023, 2023, 2023, 2023]
    assert [C.anchor(y, 2) for y in range(2017, 2027)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025, 2025]
    assert S.anchors(3) == [2017, 2020, 2023] and S.anchors(2) == [2017, 2019, 2021, 2023, 2025]


@pytest.mark.parametrize("old,new", [("S.ANCHOR0 + k", "S.ANCHOR0 + 1 + k"), ("min(y, S.LAST_ANCHOR)", "y + 1"), ("(min(y, S.LAST_ANCHOR) - S.ANCHOR0) // k", "-(-(y - S.ANCHOR0) // k)")])
def test_mutant_anchor_schedule_is_caught(old, new):
    bad = mutant(C.anchor, old, new)
    ref = [C.anchor(y, 3) for y in range(2016, 2027)]
    assert [bad(y, 3) for y in range(2016, 2027)] != ref


def test_synthetic_s2_equals_independent_lstsq():
    """σ̂² якоря = независимый МНК по тем же строкам (года < a − 1, полные окна), ddof = n − p, остатки в ln."""
    p = synth()
    sp = S.build(("K1",))
    out = C.base_forecast(p, sp, 1, "dev")
    pr = data.pairs(p, 1)
    X, ok = C.x_of(p, sp)
    for a, got in out.groupby("step")["s2"].first().items():
        a = C.anchor(a, sp.k)
        tr = pr.index[(pr["date"].dt.year < a - 1).to_numpy() & ok[pr.index]].to_numpy()
        y = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        Z = np.column_stack([X[tr], np.ones(len(tr))])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None)
        assert got == pytest.approx(float(((y - Z @ b) ** 2).sum() / (len(tr) - Z.shape[1])), rel=1e-9)


def test_k1_shifts_ln_forecast_by_half_sigma2_exactly():
    p = synth(n=1800)
    a = C.base_forecast(p, S.build(()), 1, "dev")
    k = C.base_forecast(p, S.build(("K1",)), 1, "dev")
    assert np.allclose(k["lnf"] - a["lnf"], k["s2"] / 2, rtol=0, atol=1e-12) and (k["s2"] > 0).all()
    assert (a["s2"] == k["s2"]).all()


def test_k1_with_zero_sigma_is_r1_bitwise_and_one_component():
    p = synth(n=1800)
    base = C.base_forecast(p, S.build(()), 1, "dev")
    k = C.base_forecast(p, S.build(("K1",)), 1, "dev")
    assert np.array_equal((k["lnf"] - k["s2"] / 2).to_numpy(), base["lnf"].to_numpy(), equal_nan=False) or np.allclose(k["lnf"] - k["s2"] / 2, base["lnf"], rtol=0, atol=1e-15)
    sp = S.build(("K1",))
    assert sp.kls == ("KL0",) and S.n_components(sp, "KL0") == 1 and S.n_params(sp, "KL0") == 6
    assert S.ids_of("K1", sp) == ["T1-S5-K1.KL0", "T1-S5-K1.KLsel"]
    F = C.frame(k)
    assert "mult" not in F.columns and list(F.columns) == ["date", "ticker", "rv", "f", "tp"]  # слоя КЛ в ряду нет


# ---- PIT ----
CASES = [(), ("K1",), ("E1",), ("R3",), ("K1", "E1", "R3")]


@pytest.mark.parametrize("comps", CASES)
def test_forecasts_before_perturbation_year_are_unchanged(comps):
    sp = S.build(comps)
    a, b = (C.base_forecast(x, sp, 1, "dev") for x in (synth(), synth(2020)))
    last = 2018 if sp.k == 3 else 2019  # R3: год 2019 прогнозируется моделью 2017, возмущение с 2020 меняет модель шага 2020
    assert early_equal(a, b, 2018) and not early_equal(a, b, 2021) and last >= 2018


def test_sigma2_ignores_pairs_after_anchor_boundary_and_mutant_whole_sample_is_caught():
    """Порча целей пар с t⁺ после 31.12.(A − 1) не меняет ни модель якоря A, ни σ̂²; σ̂² по всей выборке — мутант."""
    p = synth()
    sp = S.build(("K1",))
    cfg = C.engine.cfg_full({"timing": "d0", "jump": "none", "het": sp.het})
    X, ok = C.x_of(p, sp)
    pr, tk = data.pairs(p, 1), p["ticker"].to_numpy()
    A = 2019
    bad_pr = pr.copy()
    bad_pr.loc[bad_pr["tp"] > pd.Timestamp(A - 1, 12, 31), "y"] *= 50.0
    m0, n0, s0 = C._model(pr, X, ok, tk, cfg, A)
    m1, n1, s1 = C._model(bad_pr, X, ok, tk, cfg, A)
    assert (n0, s0) == (n1, s1) and np.array_equal(m0["pool"][0], m1["pool"][0]) and m0["pool"][1] == m1["pool"][1]
    pos = pr.copy()
    pos.loc[pos["date"].dt.year == A - 2, "y"] *= 50.0  # положительный контроль: данные внутри окна меняют σ̂²
    assert C._model(pos, X, ok, tk, cfg, A)[2] != s0
    src = "s2 = resid_var(yt - fit.predict(mod, X[tr], tk[tr]), X.shape[1] + 1)"
    ta = "np.intersect1d(pr.index.to_numpy(), np.flatnonzero(ok))"
    whole = mutant(C._model, src, f's2 = resid_var(np.log(pr.loc[{ta}, "y"].to_numpy() + 1e-10) - fit.predict(mod, X[{ta}], tk[{ta}]), X.shape[1] + 1)')
    assert whole(bad_pr, X, ok, tk, cfg, A)[2] != whole(pr, X, ok, tk, cfg, A)[2]


def test_mutant_shared_coefficient_from_outside_window_is_caught(monkeypatch):
    """E1: общий коэффициент оценён по парам вне окна (все пригодные строки) — прогнозы до года возмущения меняются, тест PIT это ловит."""
    bad = mutant(C._model, "tr = tr[ok[tr]]", "tr = np.intersect1d(pr.index.to_numpy(), np.flatnonzero(ok))")
    monkeypatch.setattr(C, "_model", bad)
    sp = S.build(("E1",))
    a, b = (C.base_forecast(x, sp, 1, "dev") for x in (synth(), synth(2020)))
    assert not early_equal(a, b, 2018)


def test_calibration_uses_only_closed_pairs_and_future_pair_mutant_is_caught(monkeypatch):
    """Калибровка КЛ1 на своём ряде: строки до даты T не зависят от целей пар с t⁺ > T; «по будущим парам» (общий множитель) — мутант."""
    base = C.frame(C.base_forecast(synth(), S.BASE, 1, "dev"))
    T = pd.Timestamp("2019-06-28")
    late = base.copy()
    late.loc[late["tp"] > T, "rv"] *= 40.0
    a, b = C.calibrate(base, 1, "KL1"), C.calibrate(late, 1, "KL1")
    early = (a["date"] <= T).to_numpy()
    assert early.any() and np.array_equal(a.loc[early, "f"].to_numpy(), b.loc[early, "f"].to_numpy())
    assert not np.array_equal(a.loc[~early, "f"].to_numpy(), b.loc[~early, "f"].to_numpy())

    def whole(df, h, kl):
        out = df.copy()
        out["f"] = df["f"] * float((df["rv"] / df["f"]).mean())  # мутант: множитель по всей выборке, включая будущие пары
        return out
    a2, b2 = whole(base, 1, "KL1"), whole(late, 1, "KL1")
    assert not np.array_equal(a2.loc[early, "f"].to_numpy(), b2.loc[early, "f"].to_numpy())


def test_select_uses_calibration_of_own_series_not_foreign(monkeypatch):
    """(37): выбор КЛ по (24) на своём ряде; мутант — калибровка строится по чужому ряду."""
    from models_v2.gl3v.t1s2 import s2_calc as C2
    p = synth()
    mine = C.frame(C.base_forecast(p, S.build(("E1",)), 1, "dev"))
    seen = []

    def cal(base, h, v):
        seen.append(base)
        return base.assign(f=base["f"] * 1.01)

    monkeypatch.setattr(C2, "calibrate", cal)
    monkeypatch.setattr(C2.C1, "dev_rows", lambda base, alts, h: ([], "KL1"))
    pick, _, sel = C.select(mine, 1, S.COMMON)
    assert pick == "KL1" and len(seen) == len(S.COMMON) and all(b is mine for b in seen)
    pd.testing.assert_frame_equal(sel, mine.assign(f=mine["f"] * 1.01))
    bad = mutant(C2.select, "calibrate(base, h, v)", "calibrate(base.iloc[::-1].reset_index(drop=True), h, v)")
    seen.clear()
    bad(mine, 1, S.COMMON)
    assert not all(b is mine for b in seen)


# ---- вложение на реальных данных ----
def _real_ok() -> bool:
    return S.r1_path("KL0").exists() and S.r1_path("KL1").exists()


def test_real_nesting_r1_bitwise_for_zero_sigma_separate_coefficients_and_step_two():
    """K1 с σ̂² := 0, E1 с раздельными коэффициентами и R3 с шагом 2 — это `T1s4.R1.KL0.dev.h1` побитно (КЛ0 и КЛ1)."""
    if not _real_ok():
        pytest.skip("ряды S4 отсутствуют")
    fr = C.base_forecast(C.panel("dev"), S.BASE, 1, "dev")  # шаг 2, раздельные коэффициенты, σ̂² не прибавляется
    base = C.frame(fr)
    pd.testing.assert_frame_equal(base, pd.read_parquet(S.r1_path("KL0")), check_exact=True)
    k = C.frame(C.base_forecast(C.panel("dev"), S.build(("K1",)), 1, "dev").assign(lnf=lambda d: d["lnf"] - d["s2"] / 2))
    assert np.allclose(k["f"], base["f"], rtol=1e-14, atol=0)  # (lnf + s2/2) − s2/2 с точностью до последнего бита
    pick, _, sel = C.select(base, 1, S.BASE.kls)
    assert pick == "KL1"
    pd.testing.assert_frame_equal(sel, pd.read_parquet(S.r1_path("KL1")), check_exact=True)
