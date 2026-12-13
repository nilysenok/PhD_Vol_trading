"""Р3-M7T: дневной GJR (`gjrd_fit`), замыкание и охрана счёта закрытия (`gjr_close_run`), сборка ряда (`gjr3_run.finish_frame`), годовая таблица GJR/NN (`gjr_nn_years`).

Синтетика и сохранённые таблицы; сеть не нужна. Мутанты — копии модулей (`gl3v_m7t_helpers.mutant`).
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import numpy as np
import pandas as pd
import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7z import gjr3_run, gjr_close_run as CR, gjr_nn_years, gjrd_fit as DF


# ---------- дневной ряд: сумма баров по датам панели ----------
def _daily_case(mod):
    days = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-07"])
    bars = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-04", "2020-01-06", "2020-01-07", "2020-01-07"]),
                         "r": [100.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]})
    s = mod.daily_returns(bars, days)
    # бар 02.01 до первой даты панели — отброшен; 04.01 (вне панели) переходит к 06.01
    assert list(s) == [3.0, 12.0, 48.0], list(s)
    with pytest.raises(ValueError):
        mod.daily_returns(bars[bars["date"] != "2020-01-06"].query("date != '2020-01-04'"), days)


def test_daily_returns_known_answer():
    _daily_case(DF)


@pytest.mark.parametrize("old,new", [('side="left"', 'side="right"'), ("take = (pos < len(days)) & (bars[\"date\"].to_numpy() >= days[0].to_datetime64())", "take = (pos < len(days))")])
def test_daily_returns_mutants_caught(old, new):
    with pytest.raises(H.CAUGHT):
        _daily_case(H.mutant("gjrd_fit", old, new))


def _fc_case(mod):
    p = pd.Series({"omega": 0.5, "alpha[1]": 0.05, "gamma[1]": 0.06, "beta[1]": 0.85})
    pi = DF.gjr.persistence(p)
    v = 0.5 / (1 - pi)
    for h in (1, 5, 22):
        want = [v + pi ** (h - 1) * (n - v) for n in (40.0, 3.0)]
        assert np.allclose(mod.forecast_days(p, [40.0, 3.0], h), want, rtol=1e-12)


def test_daily_forecast_known_answer():
    _fc_case(DF)


def test_daily_forecast_mutant_caught():
    with pytest.raises(AssertionError):
        _fc_case(H.mutant("gjrd_fit", "pi ** (h - 1) * (np.asarray(nxt, dtype=float) - v)", "pi ** h * (np.asarray(nxt, dtype=float) - v)"))


def _series(seed=21):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2013-01-01", "2020-12-31")
    x, s2 = np.empty(len(d)), 100.0 ** 2
    for i in range(len(d)):
        x[i] = np.sqrt(s2) * rng.standard_normal()
        s2 = 40.0 + (0.05 + 0.07 * (x[i] < 0)) * x[i] ** 2 + 0.86 * s2
    return pd.Series(x, index=d)


T0 = pd.Timestamp("2018-06-15")


def _daily_pit_case(mod):
    r = _series()
    base, flag, _ = mod.step_rows(r, "T", 2018)
    assert flag["status"] == "ok", flag
    r2 = r.copy()
    r2[r2.index > T0] *= 2.5
    alt, _, _ = mod.step_rows(r2, "T", 2018)
    for h in (1, 5, 22):
        a, b = base.loc[base["date"] <= T0, f"f{h}"].to_numpy(), alt.loc[alt["date"] <= T0, f"f{h}"].to_numpy()
        assert len(a) > 50 and np.array_equal(a, b), f"f{h}: прогноз даты ≤ t0 зависит от дней после t0"
    r3 = r.copy()
    r3[r3.index.year >= 2018] *= 3.0
    _, flag3, _ = mod.step_rows(r3, "T", 2018)
    assert all(flag[k] == flag3[k] for k in ("omega", "alpha[1]", "gamma[1]", "beta[1]", "n_fit")), "подгонка видит год шага"


def test_daily_step_pit():
    _daily_pit_case(DF)


def test_daily_step_pit_mutant_caught():
    with pytest.raises(AssertionError):
        _daily_pit_case(H.mutant("gjrd_fit", "tr = r[r.index <= pd.Timestamp(Y - 1, 12, 31)]", "tr = r[r.index <= pd.Timestamp(Y, 12, 31)]"))


# ---------- замыкание модулей и охрана счёта ----------
def _closure_case(mod):
    cl = {p.name for p in mod.closure([H.ROOT / "models_v2/gl3v/m7z/gjr3_report.py"])}
    assert {"gjr3_report.py", "gjr3_run.py", "gjr_close_fit.py", "frz.py", "gjr3_sym.py", "gjr3_k2.py"} <= cl, cl
    assert "nn3_train.py" not in cl


def test_closure_follows_imports():
    _closure_case(CR)


def test_closure_mutant_not_transitive_caught():
    old = 'todo += [c.resolve() for c in cand if c.exists() and "models_v2/gl3v" in str(c)]'
    with pytest.raises(AssertionError):
        _closure_case(H.mutant("gjr_close_run", old, "todo += []"))


def test_sha_of_changes_with_content(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x=1\n")
    b.write_text("y=2\n")
    s0 = CR.sha_of([a, b])
    assert CR.sha_of([a, b]) == s0
    b.write_text("y=3\n")
    assert CR.sha_of([a, b]) != s0


def _reg_rows(kind, scope, code=None, par=None, hs=(1, 5, 22)):
    sid = CR.IDS[(kind, scope)]
    return [{"kind": "reg", "id": sid, "scope": scope, "h": str(h), "code_sha": code or CR.calc_sha(), "params_sha": par or CR.params_sha(kind, scope)} for h in hs]


def _guard_case(mod, mp):
    ok = _reg_rows("main", "dev")
    mp.setattr(reestr, "read", lambda *a, **k: ok)
    mod.guard("main", "dev")
    for rows in (ok[:2], _reg_rows("main", "dev", code="0" * 64), _reg_rows("main", "dev", par="0" * 64), []):
        mp.setattr(reestr, "read", lambda *a, _r=rows, **k: _r)
        with pytest.raises(SystemExit):
            mod.guard("main", "dev")


def test_guard_refuses_unregistered_and_stale(monkeypatch):
    _guard_case(CR, monkeypatch)


@pytest.mark.parametrize("old,new", [(' or r["params_sha"] != params_sha(kind, scope)', ""), ('r["code_sha"] != calc_sha() or ', ""),
                                     ("if {r[\"h\"] for r in rows} != {str(h) for h in spec.HORIZONS}:", "if not rows:")])
def test_guard_mutants_caught(monkeypatch, old, new):
    m = H.mutant("gjr_close_run", old, new)
    m.calc_sha, m.params_sha = CR.calc_sha, CR.params_sha          # копия лежит вне пакета: суммы кода и карточки — настоящие
    with pytest.raises(H.CAUGHT):
        _guard_case(m, monkeypatch)


# ---------- сборка ряда: пропуск допустим только в ячейке status = none ----------
def _finish_case(mod, mp):
    d = pd.bdate_range("2018-03-01", periods=6)
    pr = pd.DataFrame({"date": d, "ticker": "T", "y": 1.0, "tp": d + pd.Timedelta(days=1)})
    mp.setattr(D, "pairs", lambda panel, h, scale="O": pr.copy())
    fr = pd.DataFrame({"date": d[:5], "ticker": "T", "step": 2018, "f": 1.0})
    with pytest.raises(SystemExit):
        mod.finish_frame(fr, None, set(), "dev", 1)                      # дата без прогноза вне ячейки none
    out = mod.finish_frame(fr, None, {("T", 2018)}, "dev", 1)
    assert len(out) == 5 and list(out.columns[:2]) == ["date", "ticker"]
    with pytest.raises(SystemExit):
        mod.finish_frame(fr.assign(f=[1.0, 1.0, 0.0, 1.0, 1.0]), None, {("T", 2018)}, "dev", 1)   # f ≤ 0


def test_finish_frame_gaps_and_nonpositive(monkeypatch):
    _finish_case(gjr3_run, monkeypatch)


@pytest.mark.parametrize("old,new", [("if bad or not (out.loc[~miss, \"f\"] > 0).all():", "if not (out.loc[~miss, \"f\"] > 0).all():"),
                                     ("if bad or not (out.loc[~miss, \"f\"] > 0).all():", "if bad:")])
def test_finish_frame_mutants_caught(monkeypatch, old, new):
    with pytest.raises(H.CAUGHT):
        _finish_case(H.mutant("gjr3_run", old, new), monkeypatch)


# ---------- годовая таблица GJR / NN против К0 ----------
def _years_check(t: pd.DataFrame) -> list:
    k0 = t[(t["kind"] == "ticker") & (t["series"] == "k0")].set_index(["key", "h"])["m17"]
    bad = []
    for r in t[(t["kind"] == "ticker") & (t["series"] != "k0")].itertuples():
        d = k0[(r.key, r.h)] - r.m17
        want = (int(d > gjr_nn_years.TOL), int(d < -gjr_nn_years.TOL), int(abs(d) <= gjr_nn_years.TOL))
        if (r.n_impr, r.n_worse, r.n_eq) != want:
            bad.append((r.key, r.h, r.series))
    return bad


def test_years_table_counters_known_answer():
    t = pd.read_csv(H.ROOT / "docs/otchety/gl3v/M7/GJR_NN_YEARS.csv")
    assert len(t[(t["kind"] == "ticker")]) == 17 * 3 * 4 and _years_check(t) == []


def test_years_table_mutant_sign_caught():
    t = pd.read_csv(H.ROOT / "docs/otchety/gl3v/M7/GJR_NN_YEARS.csv")
    m = t.copy()
    i = m[(m["kind"] == "ticker") & (m["series"] == "gjr")].index[0]
    m.loc[i, ["n_impr", "n_worse"]] = m.loc[i, ["n_worse", "n_impr"]].to_numpy() if m.loc[i, "n_impr"] != m.loc[i, "n_worse"] else (1, 0)
    assert _years_check(m) != []
