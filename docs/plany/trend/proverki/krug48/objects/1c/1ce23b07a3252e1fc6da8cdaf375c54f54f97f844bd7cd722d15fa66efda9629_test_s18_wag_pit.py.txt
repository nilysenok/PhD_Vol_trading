"""W12-AG, PIT всего пути (бары → score → Ṽ → ΔH → обучение → выпуск) и контроли AGp / AGo. `a_*(Wm, …)` берут модуль прохода (честный или мутантная копия).
Seeds 80501 (PIT), 80502 (мир «простая модель»). Реальная RV не читается; порча баров и целей — в памяти."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import test_s18_wag_ver as V
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wag_data as WD
from models_v2.s18 import wag_model as WM
from models_v2.s18 import wag_syn as SY
from models_v2.s18 import wag_walk as W
from test_s18_wag_ver import S_PIT, S_SIM, bars, fr, prep


def a_pit(Wm=W, WDm=WD):
    """Порча цен баров после D и целей с t⁺ > D не меняет a, λ*, w, G и ΔH дня D (боевой `walk` на переоценке D); D ≠ дате автора (2023-01-03)."""
    F0 = Wm.frame()
    Y = SY.positive(fr(), S_PIT)
    xd = F0["d"]
    a = next(aa for aa, _ in Wm.refit_bounds(F0) if xd[aa] >= pd.Timestamp("2022-06-01"))
    D = xd[a]
    r1 = Wm.walk(Wm.frame(Y), "ag1", positions=[a])[0][2]
    pc = WDm.prepare(WDm.corrupt_after(bars(), D, S_PIT), Src().index_days(LAST_SESSION))
    Yc = Y.copy()
    late = np.asarray(F0["tp"]) > np.datetime64(D)
    Yc[late] *= np.random.default_rng(S_PIT).uniform(0.2, 5.0, int(late.sum()))
    r2 = Wm.walk(Wm.frame(Yc, prep=pc), "ag1", positions=[a])[0][2]
    assert r1["active"] and r1["lam"] > 0.0, "стенд: на D нет ненулевой подгонки (PIT не проверяется)"
    assert np.array_equal(r1["a"], r2["a"]), "a зависит от данных после D"
    assert r1["lam"] == r2["lam"] and r1["w"] == r2["w"] and np.array_equal(r1["G"], r2["G"]), "выбор λ зависит от данных после D"
    assert r1["dh"][0] == r2["dh"][0], "ΔH дня D зависит от баров после D"


def a_closed_plus_one_refused(Wm=W):
    """Пара, закрытая лишь к d + 1 (t⁺ = D + 1), в пуле D: сторож отказывает; честные переоценки всех месяцев проходят."""
    F = Wm.frame()
    bounds = Wm.refit_bounds(F)
    a = bounds[3][0]
    Fm = dict(F, x=F["x"].copy())
    Fm["x"].loc[Fm["x"].index[a], "t_plus"] = F["d"][a]
    with pytest.raises(SystemExit):                # пул берёт пару дня D как закрытую, истинный t⁺ (Fr["tp"]) = D + 1 > D
        Wm.pool(Fm, a)
    for aa, _ in bounds[1:]:
        P = Wm.pool(F, aa)
        assert (F["tp"][P] <= np.datetime64(F["d"][aa])).all() and len(P) >= RW.MIN_POOL


def a_blocks(Wm=W, mp=None):
    """Выбор λ: подгонка блока b — только на парах раньше V_b (T_b = `r_walk.blocks`), G — на V_b; сетка = LAMS; обучение на T_b ∌ V_b."""
    F = Wm.frame(SY.positive(fr(), S_PIT))
    a = Wm.refit_bounds(F)[5][0]
    P = Wm.pool(F, a)
    calls = []
    orig = Wm.WM.fit

    def rec(sub, Y, lam, mode="main", start=None):
        calls.append((np.asarray(sub.pairs), lam))
        return orig(sub, Y, lam, mode, start)
    mp.setattr(Wm.WM, "fit", rec)
    lam, w, G = Wm.choose(F, P, "main")
    exp = RW.blocks(np.asarray(P), RW.NB)
    assert len(calls) == len(exp) * len(Wm.LAMS) and [c[1] for c in calls[:3]] == list(Wm.LAMS), "сетка или число подгонок"
    for i, (Tb, Vb) in enumerate(exp):
        for c in calls[3 * i:3 * i + 3]:
            assert np.array_equal(c[0], Tb) and c[0].max() < Vb.min(), "блок %d: обучение вместе с проверкой (T_b ∋ V_b)" % i
    assert lam in (0.0,) + tuple(Wm.LAMS) and set(G) == set(Wm.LAMS) and all(len(g) == RW.NB for g in G.values())


# ---------------------------------------------------------------- контроли


def own_ord_check(s: int, Zo: np.ndarray, Zm: np.ndarray, p: dict, perm: np.ndarray):
    n = int(p["n"][s])
    ctx = p["X"][s, :3, :n].T
    pi = perm[s, :n]
    seq = ctx[pi]
    for j in range(n):
        row = pi[j]
        l1 = seq[j - 1] if j > 0 else np.zeros(3)
        l2 = seq[j - 2] if j > 1 else np.zeros(3)
        assert np.array_equal(Zo[s, row, 0:3], ctx[row]), "лаг 0 контроля порядка — не собственный"
        assert np.array_equal(Zo[s, row, 3:6], l1) and np.array_equal(Zo[s, row, 6:9], l2), "лаги не от соседей по перестановке"
        assert np.array_equal(Zo[s, row, 9:], Zm[s, row, 9:]), "положение контроля порядка — не собственное"


def a_ago(wm=WM):
    p, F = prep(), fr()
    T = F["T"]
    perm = wm.perm_index(p["n"], p["days"])
    assert np.array_equal(perm, wm.perm_index(p["n"], p["days"])) and wm.PERM_SEED == 12
    Zm, Zo = wm.design(p["X"]), wm.design(p["X"], perm)
    for s in np.random.default_rng(S_PIT + 7).choice(len(p["days"]), 25, replace=False):
        n = int(p["n"][s])
        exp = np.random.default_rng([12, int(p["days"][s].toordinal())]).permutation(n)
        assert np.array_equal(perm[s, :n], exp) and np.array_equal(perm[s, n:], np.arange(n, 53)), "перестановка ≠ default_rng([12, ordinal])"
        own_ord_check(s, Zo, Zm, p, perm)
    assert not np.array_equal(perm[100, :53], perm[101, :53]), "перестановки разных дней совпали"
    assert np.array_equal(T["lnq"].numpy(), np.where(p["M"] & (p["Q"] > 0), np.log(np.where(p["Q"] > 0, p["Q"], 1.0)), -np.inf)), "q изменены"
    assert T["Z"]["ord"].shape == T["Z"]["main"].shape and (T["M"].numpy() == p["M"]).all()
    assert not np.array_equal(T["Z"]["ord"][..., 3:9].numpy(), T["Z"]["main"][..., 3:9].numpy()), "контроль порядка не меняет лаги"
    assert np.array_equal(T["Z"]["ord"][..., [0, 1, 2, 9, 10, 11]].numpy(), T["Z"]["main"][..., [0, 1, 2, 9, 10, 11]].numpy())


def a_agp(Wm=W):
    """W12-AGp: столбцы контекста ровно нулевые (границы), веса — только функция положения: дни с равным n имеют одинаковые w; w = n·softmax(a9·c + a10·c² + a11·1[k=0])."""
    F = Wm.frame(SY.simple(fr(), S_SIM))
    a = Wm.refit_bounds(F)[8][0]
    P = Wm.pool(F, a)
    sub = Wm.WM.Sub(F["T"], P, F["T"]["Z"]["main"])
    av, _ = Wm.WM.fit(sub, F["Yt"], 1e-3, "pos")
    assert (av[:9] == 0.0).all() and av[10] > 0.05, "контекст не закреплён нулём / U-профиль не найден: %s" % np.round(av, 3)
    rows = np.arange(a, a + 40)
    s2 = Wm.WM.Sub(F["T"], rows, F["T"]["Z"]["main"])
    w = Wm.WM.weights(av, s2)
    p = prep()
    n = p["n"][s2.days.numpy()]
    c = 2.0 * np.arange(53) / 52.0 - 1.0
    for nn in np.unique(n):
        ws = w[n == nn][:, :nn]
        assert ws.shape[0] < 2 or np.allclose(ws, ws[0], rtol=1e-12), "веса AGp зависят от контекста дня"
    own = (av[9] * c + av[10] * c ** 2 + av[11] * (np.arange(53) == 0))
    d0 = int(np.flatnonzero(n == 53)[0])
    assert np.allclose(w[d0], own_w_pos(own), rtol=1e-10), "веса AGp ≠ n·softmax(положение)"
    r = Wm.fit_refit(F, a, a + 20, "pos")
    assert r["active"] and (r["a"][:9] == 0.0).all(), "fit_refit(pos) не закрепил контекст"


def own_w_pos(s):
    e = np.exp(s - s.max())
    return 53 * e / e.sum()


def a_dh_ordfix(Wm=W):
    """dH_ordfix: ΔH при тех же a месяца и переставленных соседях (вмешательство без переобучения), только у main; a — прежние."""
    F = Wm.frame(SY.positive(fr(), S_PIT))
    a = Wm.refit_bounds(F)[8][0]
    r = Wm.fit_refit(F, a, a + 15, "main")
    assert r["lam"] > 0 and r["dh_ord"] is not None
    sub = Wm.WM.Sub(F["T"], np.arange(a, a + 15), F["T"]["Z"]["ord"])
    assert np.array_equal(r["dh_ord"], Wm.WM.predict(r["a"], sub)), "dH_ordfix ≠ ΔH при фиксированных a и порядке-перестановке"
    assert not np.array_equal(r["dh_ord"], r["dh"]), "вмешательство не меняет ΔH"
    df = Wm.assemble(F, "ag1", [(a, a + 15, r)], layers=False)
    assert np.array_equal(df["dH_ordfix"].iloc[a:a + 15].to_numpy(), r["dh_ord"]) and df["dH_ordfix"].iloc[:a].isna().all(), "колонка dH_ordfix ≠ вмешательству"
    r2 = Wm.fit_refit(F, a, a + 15, "ord")
    assert r2["dh_ord"] is None, "у AGo нет колонки вмешательства"


def a_ago_path(Wm=W):
    """W12-AGo в боевом проходе: подгонка и ΔH идут по порядку-перестановке (Z["ord"]), а не по исходному порядку."""
    F = Wm.frame(SY.positive(fr(), S_PIT))
    a = Wm.refit_bounds(F)[8][0]
    assert (Wm.zkey("ord"), Wm.zkey("main"), Wm.zkey("pos")) == ("ord", "main", "main")
    r = Wm.fit_refit(F, a, a + 15, "ord")
    rows = np.arange(a, a + 15)
    assert r["active"] and r["lam"] > 0, "стенд: AGo не включился"
    assert np.array_equal(r["dh"], Wm.WM.predict(r["a"], Wm.WM.Sub(F["T"], rows, F["T"]["Z"]["ord"]))), "ΔH AGo не по порядку-перестановке"
    assert not np.array_equal(r["dh"], Wm.WM.predict(r["a"], Wm.WM.Sub(F["T"], rows, F["T"]["Z"]["main"])))


def a_pos_mask(wm=WM):
    """AGp: столбцы контекста закреплены нулём на самой подгонке (границы), положение — свободно."""
    F = W.frame(SY.simple(fr(), S_SIM))
    sub = wm.Sub(F["T"], W.pool(F, len(F["d"]) - 1)[-900:], F["T"]["Z"]["main"])
    a, _ = wm.fit(sub, F["Yt"], 1e-3, "pos")
    assert (a[:9] == 0.0).all() and abs(a[10]) > 0.05, "контекст AGp не закреплён нулём: %s" % np.round(a, 3)


def test_truth_of_synthetic_worlds_is_causal():
    """g*_d (синтетика) — функция баров ≤ d: порча цен после D не меняет g* дат ≤ D."""
    F0 = fr()
    D = pd.Timestamp("2022-09-01")
    pc = WD.prepare(WD.corrupt_after(bars(), D, S_PIT), Src().index_days(LAST_SESSION))
    g0, g1 = SY.truth(F0, SY.A_POS), SY.truth(W.frame(prep=pc), SY.A_POS)
    k = int(np.searchsorted(pd.DatetimeIndex(F0["d"]).values, np.datetime64(D)))
    assert np.array_equal(g0[:k + 1], g1[:k + 1]) and not np.array_equal(g0[k + 1:], g1[k + 1:]), "g* зависит от баров после d"


def test_ago_path_uses_permuted_design():
    a_ago_path()


def test_agp_mask_in_fit():
    a_pos_mask()


def test_pit_whole_path():
    a_pit()


def test_closed_plus_one_refused():
    a_closed_plus_one_refused()


def test_lambda_blocks_train_before_validation(monkeypatch):
    a_blocks(W, monkeypatch)


def test_ago_order_control_as_declared():
    a_ago()


def test_agp_position_only_control():
    a_agp()


def test_dh_ordfix_and_ago_has_none():
    a_dh_ordfix()
