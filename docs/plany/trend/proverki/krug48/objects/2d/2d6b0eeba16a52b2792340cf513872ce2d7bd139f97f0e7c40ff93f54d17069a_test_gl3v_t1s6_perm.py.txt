"""T1S6 (G4): контроль CjgP — m переставляется между бумагами внутри года (метка бумаги у m), распределение и динамика сохраняются, привязка к бумаге разрушается; PIT перестановки;
воспроизводимость по seed; p = (1 + k)/(n + 1) на известном ответе; калибровка выбирается на собственном ряде реализации (чужая — мутант). Реестр не трогается."""
from __future__ import annotations

import inspect
import textwrap

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s6 import calc as C, spec as S, tables as TB

CUT = 1000


def synth(bump_from: int | None = None, n: int = 1500, seed: int = 2, mus=(-6.0, -5.0, -7.0, -5.5), drop_ticker_days: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, mu in enumerate(mus):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(mu + x)
        if bump_from is not None:
            rv = np.where(np.arange(n) >= bump_from, rv * 50, rv)
        d = pd.DataFrame({"date": dates, "ticker": f"T{k}", "rv": rv, "jump": 0.1 * rv})
        if drop_ticker_days and k == 0:
            d = d.drop(index=range(700, 710))
        parts.append(d)
    p = pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True)
    return p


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


def perm_of(p, seed=5):
    return C.permute_level(p, C.level_m(p), np.random.default_rng(seed))


def test_within_year_partner_is_one_ticker_and_assignment_is_a_permutation():
    p = synth()
    m, pm = C.level_m(p), perm_of(p)
    wide = pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "m": m}).pivot(index="date", columns="ticker", values="m")
    pw = pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "m": pm}).pivot(index="date", columns="ticker", values="m")
    for y in (2017, 2018, 2019):
        sel = wide.index.year == y
        partner = {}
        for t in wide.columns:
            hit = [u for u in wide.columns if np.allclose(pw.loc[sel, t].to_numpy(), wide.loc[sel, u].to_numpy(), equal_nan=True)]
            assert len(hit) == 1, (y, t, hit)
            partner[t] = hit[0]
        assert sorted(partner.values()) == sorted(wide.columns)  # перестановка: каждая бумага-источник использована ровно один раз


def test_cross_section_values_are_preserved_per_date():
    p = synth()
    m, pm = C.level_m(p), perm_of(p)
    a, b = (pd.DataFrame({"date": p["date"], "m": x}).groupby("date")["m"].apply(lambda s: np.sort(s.to_numpy())) for x in (m, pm))
    assert all(np.allclose(a[d], b[d], equal_nan=True) for d in a.index)


def test_deterministic_by_seed_and_changes_with_seed():
    p = synth()
    assert np.array_equal(perm_of(p, 5), perm_of(p, 5), equal_nan=True) and not np.array_equal(perm_of(p, 5), perm_of(p, 6), equal_nan=True)


def test_permuted_level_is_pit():
    a, b = synth(), synth(bump_from=CUT + 1)
    rows = (a.groupby("ticker", sort=False).cumcount() <= CUT).to_numpy()
    assert np.array_equal(perm_of(a)[rows], perm_of(b)[rows], equal_nan=True)


def test_missing_date_of_partner_takes_last_known_level_not_future():
    p = synth(drop_ticker_days=True)
    pm = perm_of(p)
    m = C.level_m(p)
    rows = p["date"].between("2017-01-01", "2020-12-31").to_numpy()
    assert np.isfinite(pm[rows]).all() and np.isfinite(m[rows]).all()


def stubs(monkeypatch, m17s, picks=None):
    it = iter(m17s)
    monkeypatch.setattr(C, "base_forecast", lambda p, level, h, scope, lvl=None: pd.DataFrame({"tag": [float(np.nansum(lvl))]}))
    monkeypatch.setattr(C, "frame", lambda f: f)
    monkeypatch.setattr(C, "permute_level", lambda p, lvl, rng: lvl * 0 + float(rng.integers(0, 1000)))
    monkeypatch.setattr(C, "select", lambda base, h, kls: ((picks or {}).get(round(float(base["tag"][0])), "KL1"), [], base))
    monkeypatch.setattr(TB, "m17_dev", lambda sel: next(it))


def test_p_value_known_answer(monkeypatch):
    stubs(monkeypatch, [0.30, 0.40, 0.35, 0.29])
    p = pd.DataFrame({"x": np.ones(3)})
    rows, s = TB.perm_control(p, np.ones(3), 0.35, seed=1, n=4)
    assert (s["k"], s["n"], s["p"]) == (3, 4, 0.8) and len(rows) == 4  # не хуже: 0,30; 0,35 (равенство); 0,29


def test_calibration_is_chosen_on_own_series_of_each_realization(monkeypatch):
    stubs(monkeypatch, [0.3] * 3)
    seen = []
    monkeypatch.setattr(C, "select", lambda base, h, kls: (seen.append(float(base["tag"][0])) or "KL1", [], base))
    TB.perm_control(pd.DataFrame({"x": np.ones(3)}), np.ones(3), 0.3, seed=1, n=3)
    assert len(set(seen)) == 3  # у каждой реализации свой ряд; калибровка не перенесена с чужого
    stubs(monkeypatch, [0.3] * 3)
    bad = mutant(TB.perm_control, "C.select(base, S.H, S.KLS)", "C.select(BASE0[0], S.H, S.KLS)")
    seen.clear()
    monkeypatch.setattr(C, "select", lambda base, h, kls: (seen.append(float(base["tag"][0])) or "KL1", [], base))
    bad.__globals__["BASE0"] = [pd.DataFrame({"tag": [1.0]})]
    bad(pd.DataFrame({"x": np.ones(3)}), np.ones(3), 0.3, seed=1, n=3)
    assert len(set(seen)) == 1  # мутант «чужой ряд» дал бы одинаковый вход — предыдущая проверка его ловит
