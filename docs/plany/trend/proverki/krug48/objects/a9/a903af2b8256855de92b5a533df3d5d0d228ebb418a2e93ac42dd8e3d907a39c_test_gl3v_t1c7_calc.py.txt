"""T1 цикл 7: воспроизведение B0 = FINAL h22, известный ответ ограниченного МНК (сумма наклонов = s), мутант «ограничение не применено»."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import series as SS
from models_v2.gl3v.t1c7 import c7_calc as C, c7_spec as S
from models_v2.gl3v.t1s import s_calc


def test_b0_dev_series_equals_saved_final_h22():
    """G2: режим без ограничения (FE, блок скачков, КЛ0) на dev даёт ряд `T1-FULL-FINAL` h22 (допуск 1e-12)."""
    mine = C.series(s_calc.panel("dev"), "dev")
    (fix,) = SS.version_frames(SS.find_version(22, "T1-FULL-FINAL", "KL0"), "dev")
    m = mine.merge(fix, on=["date", "ticker"], suffixes=("", "_fix"))
    assert len(m) == len(mine) > 20000 and np.allclose(m["f"], m["f_fix"], rtol=1e-12, atol=0)


def _world(monkeypatch, n: int = 2300, seed: int = 2, a=(-0.2, 0.1, 0.3), bd=0.3, bw=0.2, s_true=1.0, noise=0.0):
    """Синтетика с точным соотношением: ln y = s·ln m + a_i + bd(ln d − ln m) + bw(ln w − ln m) + 0,1·J. Подменяются `design` и `data.pairs`."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    p = pd.concat([pd.DataFrame({"date": dates, "ticker": t}) for t in ("A", "B", "C")], ignore_index=True)
    X = np.column_stack([rng.normal(-6, 0.5, len(p)) for _ in range(3)] + [rng.normal(0, 1, len(p)) for _ in range(5)])
    tk = p["ticker"].map({"A": a[0], "B": a[1], "C": a[2]}).to_numpy()
    lny = s_true * X[:, 2] + tk + bd * (X[:, 0] - X[:, 2]) + bw * (X[:, 1] - X[:, 2]) + 0.1 * X[:, 3] + noise * rng.standard_normal(len(p))
    monkeypatch.setattr(C, "design", lambda q: (X, np.ones(len(q), bool)))
    pr = p.assign(y=np.exp(lny), tp=p["date"] + pd.Timedelta(days=30))
    monkeypatch.setattr(data, "pairs", lambda q, h: pr)
    return p, pr


def test_restricted_ls_known_answer_recovers_betas_and_sum_equals_s(monkeypatch):
    p, pr = _world(monkeypatch)
    fr = C.base_forecast(p, "dev", s=1.0)
    assert np.allclose(np.exp(fr["lnf"]), fr["y"], rtol=1e-7)  # ограничение верное → точный прогноз
    for c in fr.attrs["coef"]:
        assert abs(c["beta_d"] - 0.3) < 1e-8 and abs(c["beta_w"] - 0.2) < 1e-8 and abs(c["beta_m"] - 0.5) < 1e-8
        assert abs(c["beta_d"] + c["beta_w"] + c["beta_m"] - 1.0) < 1e-12  # сумма равна s точно


def test_unrestricted_recovers_same_world_and_sum_is_free(monkeypatch):
    p, pr = _world(monkeypatch)
    fr = C.base_forecast(p, "dev", s=None)
    assert np.allclose(np.exp(fr["lnf"]), fr["y"], rtol=1e-7)
    assert all(abs(c["beta_d"] + c["beta_w"] + c["beta_m"] - 1.0) < 1e-5 for c in fr.attrs["coef"])  # сумма и без ограничения 1 (плохая обусловленность уровней ~ −6)


def test_wrong_restriction_binds_and_is_not_exact(monkeypatch):
    """Мутант «ограничение не действует» ловится: при s = 0,5 (мир с суммой 1) сумма наклонов равна 0,5, прогноз неточен."""
    p, pr = _world(monkeypatch)
    fr = C.base_forecast(p, "dev", s=0.5)
    assert all(abs(c["beta_d"] + c["beta_w"] + c["beta_m"] - 0.5) < 1e-12 for c in fr.attrs["coef"])
    assert not np.allclose(np.exp(fr["lnf"]), fr["y"], rtol=1e-3)


def test_anchor_added_once_mutants_forgotten_or_doubled_are_caught(monkeypatch):
    """Якорь s·ln RV_m: прогноз точен только при однократном добавлении; мутанты «якорь забыт» и «якорь дважды» дают неточный прогноз."""
    p, pr = _world(monkeypatch)
    fr = C.base_forecast(p, "dev", s=1.0)
    X, _ = C.design(p)
    lnf = fr["lnf"].to_numpy()
    assert np.allclose(np.exp(lnf), fr["y"], rtol=1e-7)
    key = fr.merge(pr.reset_index()[["index", "date", "ticker"]], on=["date", "ticker"])["index"].to_numpy()
    a = X[key, 2]
    assert not np.allclose(np.exp(lnf - a), fr["y"], rtol=1e-3) and not np.allclose(np.exp(lnf + a), fr["y"], rtol=1e-3)
