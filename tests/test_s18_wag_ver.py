"""W12-AG, проверки тестировщика: общее и агрегация (своя сборка из баров, свой softmax, свой score). `a_*` берут модуль (честный или мутантная копия в tmp_path) и падают AssertionError / SystemExit.
Seeds тестов — 80500…80999 (объявлены в `W12/AG/GATES_TEST.md`); 63000…63999 не используются. Только синтетика / реальные бары без цели; реальная RV новых рядов не читается."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
import torch

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import wag_data as WD
from models_v2.s18 import wag_model as WM
from models_v2.s18 import wag_syn as SY
from models_v2.s18 import wag_walk as W

CAUGHT = (AssertionError, SystemExit)
ROOT = WD.ROOT
S_AGG, S_PIT, S_SIM = 80500, 80501, 80502
_C: dict = {}


def mutant(tmp_path, mod: str, pairs, tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами; отсутствие якоря — RuntimeError (ошибка теста, не «поймано»)."""
    src = (ROOT / "models_v2/s18" / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = tmp_path / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("mutag_%s_%s_%d" % (mod, tag, len(_C)), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "SCR"):
        m.SCR = tmp_path / "scr"          # мутантный склад не пишет кэш в рабочий каталог автора
    return m


def bars() -> pd.DataFrame:
    if "bars" not in _C:
        _C["bars"] = Src().bars("SBER", LAST_SESSION)
    return _C["bars"]


def prep() -> dict:
    return WD.load()


def fr() -> dict:
    return W.frame()


def pair_sub(rows, key: str = "main", T=None):
    T = fr()["T"] if T is None else T
    return WM.Sub(T, np.asarray(rows), T["Z"][key])


def own_scores(X: np.ndarray, a: np.ndarray) -> np.ndarray:
    """X (6, 53) одного дня -> s (53): свёртка ядра 3 по трём каналам контекста + положение, нулевое дополнение слева (своя реализация)."""
    s = np.zeros(53)
    for k in range(53):
        for l in range(3):
            if k - l >= 0:
                s[k] += a[3 * l:3 * l + 3] @ X[:3, k - l]
        s[k] += a[9] * X[3, k] + a[10] * X[4, k] + a[11] * X[5, k]
    return s


def own_w(s: np.ndarray, n: int) -> np.ndarray:
    z = s[:n] - s[:n].max()
    e = np.exp(z)
    return n * e / e.sum()


# ---------------------------------------------------------------- проверки


def a_q_own_bars():
    """q_k = 1e4·r²_k по своим барам (r₁ = ln(c/o) первого бара, далее close-к-close соседних присутствующих); Σq = RV склада; n = число баров."""
    p, b = prep(), bars()
    m = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b = b[(m >= 600) & (m <= 1120)].sort_values("begin")
    day = b["begin"].dt.normalize()
    cnt = day.value_counts()
    pos = pd.Series(np.arange(len(p["days"])), index=p["days"])
    cand = [d for d in cnt.index[cnt.values == 53] if d in pos.index]
    rng = np.random.default_rng(S_AGG)
    pick = rng.choice(len(cand), 40, replace=False)
    g = {d: x for d, x in b.groupby(day)}
    for j in pick:
        d = cand[j]
        x = g[d]
        o, c = x["open"].to_numpy(float), x["close"].to_numpy(float)
        r = np.r_[np.log(c[0] / o[0]), np.log(c[1:] / c[:-1])]
        q = 1e4 * r ** 2
        i = pos[d]
        assert p["n"][i] == 53, "n ≠ числу баров"
        assert np.allclose(p["Q"][i, :53], q, rtol=1e-8, atol=1e-13), "q_k склада ≠ своей сборке (%s)" % d.date()
        assert abs(q.sum() / p["rv"][i] - 1) < 1e-12, "Σq ≠ RV склада (%s)" % d.date()


def a_n_is_present_count(T=None):
    """n_t (тензор склада) = число присутствующих баров дня; в числителе и знаменателе softmax одна и та же маска."""
    T = fr()["T"] if T is None else T
    assert (T["n"].numpy() == T["M"].numpy().sum(1)).all(), "n_t ≠ числу присутствующих баров"


def a_weights_own(WM=WM):
    """w = n·softmax_present(s): свой numpy на реальных днях (в т. ч. с n < 53) = WM.weights; Σw = n; Ṽ = Σ w q = exp(log_vtilde); равные score ⇒ w ≡ 1, Ṽ = RV."""
    p, F = prep(), fr()
    rng = np.random.default_rng(S_AGG)
    rows = np.sort(rng.choice(len(F["d"]), 80, replace=False))
    short = np.flatnonzero(p["n"][F["T"]["i"].numpy()] < 53)[:5]
    rows = np.unique(np.r_[rows, short])
    sub = WM.Sub(F["T"], rows, F["T"]["Z"]["main"])
    a = rng.normal(0, 0.5, WM.NA)
    w = WM.weights(a, sub)
    lnv = WM.log_vtilde(WM.scores(torch.as_tensor(a), sub), sub).numpy()
    for j, day in enumerate(sub.days.numpy()):
        n = int(p["n"][day])
        ow = own_w(own_scores(p["X"][day], a), n)
        assert np.allclose(w[j, :n], ow, rtol=1e-10, atol=1e-14), "w ≠ n·softmax (свой расчёт), день %d" % day
        assert (w[j, n:] == 0).all(), "вес в маске ≠ 0"
        assert abs(w[j].sum() / n - 1) < 1e-12 and abs(ow.mean() - 1) < 1e-12, "среднее w ≠ 1"
        assert abs(np.exp(lnv[j]) / (ow * p["Q"][day, :n]).sum() - 1) < 1e-10, "Ṽ ≠ Σ w q"
    w0 = WM.weights(np.zeros(WM.NA), sub)
    assert np.array_equal(w0[sub.M.numpy()], np.ones(int(sub.M.sum()))), "равные score: w ≢ 1"
    l0 = WM.log_vtilde(WM.scores(torch.zeros(WM.NA, dtype=WM.DT), sub), sub).numpy()
    assert np.allclose(np.exp(l0), p["rvq"][sub.days.numpy()], rtol=1e-12), "равные score: Ṽ ≠ RV"
    big = WM.log_vtilde(WM.scores(torch.as_tensor(a * 1e3), sub), sub).numpy()
    q, n = np.exp(sub.lnq.numpy()), sub.n.numpy()
    assert np.isfinite(big).all() and (np.exp(big) <= n * q.max(1) * (1 + 1e-12)).all(), "LSE неустойчив при |s| ~ 1e3"
    assert np.isfinite(WM.log_vtilde(WM.scores(torch.as_tensor(a * 1e6), sub), sub).numpy()).all(), "LSE неустойчив при |s| ~ 1e6"


def a_mask_garbage():
    """Мусор в маскированных позициях (Z ~ 1e6, ln q = 50) не меняет Ṽ побитно."""
    sub = pair_sub(np.arange(0, 2198, 11))
    a = torch.as_tensor(np.random.default_rng(S_AGG + 1).normal(0, 0.5, WM.NA))
    base = WM.log_vtilde(WM.scores(a, sub), sub).numpy()
    sub.Z = sub.Z.clone()
    sub.Z[~sub.M] = 1e6
    lq = sub.lnq.clone()
    lq[~sub.M] = 50.0
    sub.lnq = lq
    assert np.array_equal(base, WM.log_vtilde(WM.scores(a, sub), sub).numpy()), "мусор в маске изменил Ṽ"


def a_causal(wm=WM):
    """Score причинен: бары > k (признаки) не меняют строки Z и score на ≤ k; score = своя свёртка; позиция c = 2·слот/52 − 1."""
    p = prep()
    s = int(np.flatnonzero(p["n"] == 53)[-20])
    X = p["X"][s:s + 1].copy()
    Z = wm.design(X)
    k = 17
    Xc = X.copy()
    Xc[:, :, k + 1:] += np.random.default_rng(S_AGG + 2).normal(0, 1, Xc[:, :, k + 1:].shape)
    Zc = wm.design(Xc)
    assert np.array_equal(Z[:, :k + 1], Zc[:, :k + 1]), "бары k+1… изменили Z ≤ k (нарушена причинность)"
    a = np.random.default_rng(S_AGG + 3).normal(0, 0.5, wm.NA)
    s1, s2 = Z[0] @ a, Zc[0] @ a
    assert np.array_equal(s1[:k + 1], s2[:k + 1]), "score k зависит от баров k+1…"
    assert np.allclose(s1, own_scores(X[0], a), rtol=1e-12, atol=1e-13), "score ≠ своей свёртке"
    assert np.allclose(p["X"][s, 3], 2.0 * p["SL"][s] / 52.0 - 1.0) and p["X"][s, 5, 0] == 1.0 and (p["X"][s, 5, 1:] == 0).all(), "позиционные каналы"


def a_feat_pit(wd=WD, seed: int = S_PIT):
    """Признаки и ожидаемый вклад e_k дней ≤ D не зависят от баров после D (порча цен после D); Σ_k e_k = L_s (среднее RV 22 прошлых сессий)."""
    p0 = wd.load() if wd is WD else wd.prepare(bars(), Src().index_days(LAST_SESSION))
    D = pd.Timestamp("2023-01-03")
    di = int(np.searchsorted(p0["days"].values, np.datetime64(D)))
    pc = wd.prepare(wd.corrupt_after(bars(), D, seed), Src().index_days(LAST_SESSION))
    assert np.array_equal(pc["days"][:di + 1], p0["days"][:di + 1])
    assert np.array_equal(pc["X"][:di + 1], p0["X"][:di + 1]), "признаки дней ≤ D зависят от баров после D"
    assert np.array_equal(pc["E"][:di + 1], p0["E"][:di + 1]), "ожидаемый вклад зависит от баров после D"
    assert not np.array_equal(pc["X"][di + 1:], p0["X"][di + 1:]), "стенд: порча не изменила будущее"
    return p0


def prep_of(wd=WD) -> dict:
    if wd is WD:
        return prep()
    if id(wd) not in _C:
        _C[id(wd)] = wd.prepare(bars(), Src().index_days(LAST_SESSION))
    return _C[id(wd)]


def a_level_own(wd=WD):
    p = prep_of(wd)
    rv = p["rvq"]
    for s in np.random.default_rng(S_AGG + 4).choice(np.arange(30, len(rv)), 25, replace=False):
        L = rv[s - 22:s].mean()
        assert abs(wd.level(rv)[s] / L - 1) < 1e-12, "уровень L_s ≠ среднему 22 прошлых RV (день s не входит)"
        assert abs(p["E"][s][p["M"][s]].sum() / L - 1) < 1e-10, "Σ e_k ≠ L_s"


# ---------------------------------------------------------------- честные тесты


def test_q_from_own_bars_sums_to_rv():
    a_q_own_bars()


def test_n_is_present_count():
    a_n_is_present_count()


def test_weights_own_softmax_masks_and_stability():
    a_weights_own()
    a_mask_garbage()


def test_score_causal_and_own_convolution():
    a_causal()


def test_features_pit_and_level():
    a_feat_pit()
    a_level_own()


def test_synthetic_world_ids_and_seed_range():
    """Миры синтетики — над F⁰ = S-RCK, реальная RV не участвует: кадр несёт rv = NaN; цель мира зависит только от seed."""
    F = fr()
    assert np.isnan(F["Y"]).all() and np.isnan(F["x"]["rv"].to_numpy()).all(), "кадр проверок несёт реальную RV"
    y1, y2 = SY.null(F, S_AGG), SY.null(F, S_AGG)
    assert np.array_equal(y1, y2) and not np.array_equal(y1, SY.null(F, S_AGG + 1))
    assert np.allclose(np.log(y1 / F["F0"]).mean(), -0.125, atol=0.03) and abs(np.log(y1 / F["F0"]).std() - 0.5) < 0.03


@pytest.mark.parametrize("bad", [0, 1])
def test_helper_catches_own_mutant_n(bad):
    """Стенд: функция проверки n различает подложенное n_t = 53."""
    T = dict(fr()["T"])
    if bad:
        T["n"] = torch.full_like(T["n"], 53.0)
        with pytest.raises(CAUGHT):
            a_n_is_present_count(T)
    else:
        a_n_is_present_count(T)
