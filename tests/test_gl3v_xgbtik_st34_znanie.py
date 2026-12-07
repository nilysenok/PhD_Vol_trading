"""st34: известные ответы опор круга 11 с ограничением скачка «c». (а) там, где ни один скачок не превышает обучающего максимума, `lpc62g`/`lpc62k`/`lpceg`/`l0c62g` побитно равны `lp62g`/`lp62k`/`lpeg`/`l062g` круга 10
(синтетика и боевая панель); отличаются только строки с ограниченным скачком; (б) синтетика с точными коэффициентами (разные константы бумаг): коэффициенты всех семи опор восстановлены; (в) строка со скачком выше обучающего
максимума прогнозируется при скачке на максимуме. Мутанты: обучающий максимум по всем данным; ограничение применено и к обучающим парам (обучающие скачки обрезаны) — тесты обязаны их ловить."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_ryad as R25, st25_synt as S, st31_engine as E31, st31_reg as G, st31_ryad as R31, st34_engine as E, st34_reg as R

PS = S.synthetic_panel(tickers=("AAA", "BBB"), seed=3, spike=("AAA", "2019-06-12", "jump", 1e6))
PAIRS = [("lpc62g", "lp62g"), ("lpc62k", "lp62k"), ("lpceg", "lpeg"), ("l0c62g", "l062g")]
SHIFT = {"AAA": 0.0, "BBB": 0.4}  # свои константы бумаг в точных данных


def same_or_nan(a, b) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


@pytest.mark.parametrize("new,old", PAIRS)
@pytest.mark.parametrize("h", [1, 5, 22])
def test_bitwise_equals_k10_where_no_jump_is_clipped_synthetic(new, old, h):
    a, info = E.forecast(PS, new, h)
    b, _ = E31.forecast(PS, old, h)
    dif = ~same_or_nan(a["f"].to_numpy(), b["f"].to_numpy())
    assert not (dif & ~info["clip"]).any()  # отличие только там, где скачок ограничен
    assert 0 < dif.sum() < 0.1 * len(a)  # ограничение что-то меняет (иначе тест пуст), но не всё
    for c in ("opora", "repl", "n_par", "yakor"):  # прочие столбцы — там же
        x, y = a[c].to_numpy()[~info["clip"]], b[c].to_numpy()[~info["clip"]]
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
    assert ((a["pravilo"] == "net") == (b["pravilo"] == "net")).all()  # одни и те же строки без опоры


def test_bitwise_equals_k10_real_panel():
    p = R25.load_panel()
    for new, old in (("lpc62g", "lp62g"), ("l0c62g", "l062g")):
        a, info = E.forecast(p, new, 5)
        b = R31.load_opora(old, 5)
        dif = ~same_or_nan(a["f"].to_numpy(), b["f"].to_numpy())
        assert not (dif & ~info["clip"]).any() and 0 < dif.sum() < 0.1 * len(p), new


def known_panel(kind: str, seed: int = 3):
    """Панель, где ln(y_h + EPS) = X·b + константа бумаги точно (шума нет); X — регрессоры опоры без пола."""
    p = S.synthetic_panel(tickers=("AAA", "BBB"), seed=seed, spike=("AAA", "2019-06-12", "jump", 1e6))
    pr = G.prep(p)
    X, ok = G.design_rows(pr, kind, None, np.arange(len(p)))
    b = np.random.default_rng(seed).uniform(0.05, 0.3, X.shape[1])
    b[0] = 0.6
    with np.errstate(all="ignore"):
        z = np.where(ok, X @ b + p["ticker"].map(SHIFT).to_numpy(), -9.0)
    for h in S.HORIZONS:
        p[f"y{h}"] = np.exp(z) - G.EPS
    return p, pr, b, X, ok


@pytest.mark.parametrize("name", E.NAMES)
def test_known_coefficients_recovered_synthetic(monkeypatch, name):
    kind = "0" if name[1] == "0" else "p"
    monkeypatch.setattr(G, "floor_value", lambda d0, tr, ix: 0.0)  # пол не нужен для точных данных (ноль — не действует)
    p, pr, b, X, ok = known_panel(kind)
    fr, info = E.forecast(p, name, 5, pr)
    assert len(info["fits"]) >= 12
    for (y, mo, t), v in info["fits"].items():
        want = b.copy()
        want[0] += SHIFT[t]
        np.testing.assert_allclose(v["coef"], want, rtol=1e-6, atol=1e-8)
    inside = np.array([(lambda v: v is None or v["v0b"] is None or v["v0b"][0] <= pr.v0[i] <= v["v0b"][1])(info["fits"].get((int(y), int(m) if name[-1] == "m" else 0, t)))
                       for i, (y, m, t) in enumerate(zip(fr["yakor"], fr["date"].dt.month, fr["ticker"]))])
    sel = np.isfinite(fr["f"].to_numpy()) & ~fr["repl"].to_numpy() & ok & ~info["clip"] & inside
    assert sel.sum() > 0.3 * ok.sum()
    with np.errstate(all="ignore"):
        z_true = X @ b + p["ticker"].map(SHIFT).to_numpy()
    np.testing.assert_allclose(np.log(fr["f"].to_numpy()[sel]), z_true[sel], rtol=1e-6)


def check_clipped_to_train_max(name: str) -> int:
    """Известный ответ: у строки со скачком выше обучающего максимума регрессии опора равна прогнозу при скачке на максимуме (границы «по всем данным» не задели бы ни одной строки). Возвращает число проверенных строк."""
    fr, info = E.forecast(PS, name, 5)
    pr, n = G.prep(PS), 0
    for i in np.flatnonzero(info["clip"] & ~fr["repl"].to_numpy() & fr["f"].notna().to_numpy()):
        v = info["fits"][(int(fr["yakor"].iat[i]), 0, fr["ticker"].iat[i])]
        X, _ = G.design_rows(pr, R.own_kind(name[1]), v["floor"], np.array([i]))
        assert (X[0, R.JC] > np.array(v["jmax"])).any()  # скачок действительно выше обучающего максимума
        X[0, R.JC] = np.minimum(X[0, R.JC], v["jmax"])
        if v["v0b"] is not None:
            X[0, -1] = min(max(X[0, -1], v["v0b"][0]), v["v0b"][1])
        np.testing.assert_allclose(fr["opora"].iat[i], (X @ np.array(v["coef"]))[0], rtol=1e-9)
        n += 1
    assert n >= 5, n
    return n


@pytest.mark.parametrize("name", ["lpc62g", "lpc62k", "l0c62g", "lxc62g", "lpceg"])
def test_clip_known_answer_row_above_train_max_uses_max(name):
    check_clipped_to_train_max(name)


def test_clip_changes_nothing_in_training_pairs():
    """Обучающие пары не меняются: матрица обучения равна матрице круга 10, а максимум скачка — максимум обучающих пар."""
    pr = G.prep(PS)
    ix = np.arange(0, 1500)
    raw = PS["y5"].to_numpy(float)
    yln = np.log(raw + G.EPS)
    pt = R.part(pr, "p", raw, yln, ix[np.isfinite(yln[ix])], ix)
    X, ok = G.design_rows(pr, "p", pt.floor, ix[np.isfinite(yln[ix])])
    np.testing.assert_array_equal(pt.X, X[ok])
    np.testing.assert_array_equal(pt.jmax, pt.X[:, R.JC].max(axis=0))


def all_rows_jump_max(J, tr, ix):
    return J[ix].max(axis=0)


def test_mutant_train_max_from_all_data_is_caught(monkeypatch):
    assert check_clipped_to_train_max("lpc62g") >= 5
    monkeypatch.setattr(R, "jump_max", all_rows_jump_max)  # максимум по всем данным бумаги: строки «выше обучающего» перестают ограничиваться
    with pytest.raises(AssertionError):
        check_clipped_to_train_max("lpc62g")


def train_clipped_design(pr, own, floor, cand):
    """Мутант: обучающие скачки обрезаны по 99-му процентилю обучающих пар (ограничение «применено и к обучающим парам»)."""
    X, ok = G.design_rows(pr, own, floor, cand)
    X = X.copy()
    if not ok.any():
        return X, ok
    X[:, R.JC] =np.minimum(X[:, R.JC], np.percentile(X[ok][:, R.JC], 99, axis=0))
    return X, ok


def test_mutant_clip_applied_to_training_pairs_is_caught(monkeypatch):
    monkeypatch.setattr(G, "floor_value", lambda d0, tr, ix: 0.0)
    p, pr, b, _, _ = known_panel("p")
    _, info = E.forecast(p, "lpc62g", 5, pr)
    assert all(np.allclose(v["coef"], b + np.eye(len(b))[0] * SHIFT[t], rtol=1e-6, atol=1e-8) for (_, _, t), v in info["fits"].items())
    monkeypatch.setattr(R, "train_design", train_clipped_design)
    _, bad = E.forecast(p, "lpc62g", 5, pr)
    assert not all(np.allclose(v["coef"], b + np.eye(len(b))[0] * SHIFT[t], rtol=1e-6, atol=1e-8) for (_, _, t), v in bad["fits"].items())
    q, _ = E.forecast(PS, "lpc62g", 5)
    r, _ = E31.forecast(PS, "lp62g", 5)
    assert pd.Series(q["f"].to_numpy() != r["f"].to_numpy()).sum() > 0
