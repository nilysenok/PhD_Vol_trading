"""W10-Y, вложения и сдвиг: `a_*(yw)` берут модуль `yw` (честный или мутантная копия). Только синтетика над F_A, seeds 71701…71705 (мирами кадра `test_s18_wy_ver.world`)."""
from __future__ import annotations

import numpy as np

import test_s18_wy_ver as V
from models_v2.s18 import wu_walk as UW
from models_v2.s18 import wx_walk as XW
from models_v2.s18 import wy_walk as YW
from test_s18_wy_ver import CAUGHT, VARS, D0, run_df, world  # noqa: F401


def a_empty_pool(yw):
    """Пустой пул ⇒ F = F_A побитно у 3 рядов и 3 вариантов проверок."""
    Ds = world("null")
    for v in list(yw.VARS) + list(yw.CHK):
        assert run_df(yw, Ds, v, pool=lambda a: np.array([], int))["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: пустой пул, F ≠ F_A" % v


def a_const_h(yw):
    """h ≡ константа (свободный член 0; 0,37; −1,2, наклоны 0) ⇒ F = F_A побитно у 3 рядов."""
    Ds = world("null")
    for v in yw.VARS:
        for c in (0.0, 0.37, -1.2):
            fit = lambda Q, e, lv, c=c: np.r_[c, np.zeros(Q.shape[1] - 1)]  # noqa: E731
            assert run_df(yw, Ds, v, fit=fit)["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: h ≡ %.2f, F ≠ F_A" % (v, c)


def a_big_lambda(yw):
    """λ_N = 1e12 ⇒ Y1l (≤ 1e-8) в мирах нуль и П2."""
    n = len(D0()["d"])
    for kind in ("null", "p2"):
        Ds = world(kind)
        d = np.abs(yw._lnA(yw.walk(Ds, "y1big"), n) - yw._lnA(yw.walk(Ds, "wy1l"), n)).max()
        assert d <= 1e-8, "[%s] Y1(λ_N = 1e12) ≠ Y1l (%.1e)" % (kind, d)


def a_quad_equals_w9(yw):
    """Квадратичный базис (y1q: форма quad, λ_Q = 0,5) = `wx_walk.walk(wx1n)` (W9-U1n) побитно по ln A в трёх мирах."""
    n = len(D0()["d"])
    for kind in ("null", "p1", "p2"):
        Ds = world(kind)
        assert yw._lnA(yw.walk(Ds, "y1q"), n).tobytes() == XW._lnA(XW.walk(Ds, "wx1n"), n).tobytes(), "[%s] y1q ≠ W9-U1n" % kind


def a_linear_equals_u1l(yw):
    """b̂ и sha (T, X_T, X_R) Y1l = `wu_walk` u1l побитно; T, X_T, X_R Y1 и Y1e = wu1 / wu1e побитно; ln A Y1l — независимая сборка (≤ 1e-7)."""
    Ds = world("p1")
    y1l, u1l = yw.walk(Ds, "wy1l"), UW.walk(Ds, "u1l")
    for (_, _, r), (_, _, u) in zip(y1l, u1l):
        assert (r["p"][:4].tobytes() == u["p"][:4].tobytes() and r["sha"] == u["sha"]) if u["active"] else not r["active"], "Y1l ≠ u1l"
    for v, uv in (("wy1", "wu1"), ("wy1e", "wu1e")):
        for (_, _, r), (_, _, u) in zip(yw.walk(Ds, v), UW.walk(Ds, uv)):
            assert r["active"] == u["active"] and (not u["active"] or (r["sha"] == u["sha"] and r["nT"] == u["nT"])), "%s: T или X ≠ %s" % (v, uv)


def a_nontautological(yw):
    """Y1 ≠ U1n, Y1 ≠ Y1l, Y1 ≠ F_A в мире П2 (max |Δ ln A| > 1e-3)."""
    Ds, n = world("p2"), len(D0()["d"])
    l1, lq, ll = (yw._lnA(yw.walk(Ds, v), n) for v in ("wy1", "y1q", "wy1l"))
    assert min(np.abs(l1 - lq).max(), np.abs(l1 - ll).max(), np.abs(l1).max()) > 1e-3, "Y1 совпадает с U1n, Y1l или F_A — вложения слепы"


def a_shift(yw):
    """Y1e: x = состояние на 252 сессии склада раньше, без переноса (np.roll не используется); маска K1e (22 строки) у Y1e, 1 строка у Y1; процедура та же, что у Y1."""
    Dd = D0()
    src, pos = np.asarray(Dd["src"]), np.asarray(Dd["pos"])
    lag = np.searchsorted(Dd["sdates"], Dd["d"]) - src
    assert (src == pos - 252).all() and (src >= 0).all() and lag.min() == lag.max() == 252, "сдвиг ≠ ровно 252 сессии или с переносом"
    e, y = yw.spec("wy1e"), yw.spec("wy1")
    assert e["z"] == "shift" and y["z"] == "main" and e["form"] == y["form"] == "ncs" and e["lam_n"] == y["lam_n"] == "edf", "вход / форма Y1e ≠ shift / Y1"
    assert int(Dd["masks"]["shift"].sum()) == 22 and int(Dd["masks"]["main"].sum()) == 1
    Ds = world("null")
    assert (run_df(yw, Ds, "wy1e")["masked"].to_numpy() == Ds["masks"]["shift"]).all(), "маска Y1e ≠ K1e"
    assert (run_df(yw, Ds, "wy1")["masked"].to_numpy() == Ds["masks"]["main"]).all(), "маска Y1 ≠ основной"


def a_assemble_base(yw):
    """Активные строки вне маски: F = F_A·exp(ln A) (не S-RCK); остальные — F_A копией; колонка F_A — опора."""
    Ds = world("p2")
    df = run_df(yw, Ds, "wy1")
    act = (df["active"] & ~df["masked"]).to_numpy()
    F, F0 = df["F"].to_numpy(), Ds["F0"]
    assert act.sum() > 1000 and np.allclose(F[act], F0[act] * np.exp(df["lnA"].to_numpy()[act]), rtol=1e-12, atol=0), "F ≠ F_A·exp(lnA)"
    assert F[~act].tobytes() == F0[~act].tobytes() and df["F_A"].to_numpy().tobytes() == F0.tobytes(), "вне активных F ≠ F_A или колонка F_A ≠ опоре"


ALL = (a_empty_pool, a_const_h, a_big_lambda, a_quad_equals_w9, a_linear_equals_u1l, a_nontautological, a_shift, a_assemble_base)


def test_nest_empty_pool():
    a_empty_pool(YW)


def test_nest_const_h():
    a_const_h(YW)


def test_nest_big_lambda_gives_y1l():
    a_big_lambda(YW)


def test_nest_quad_basis_is_w9_u1n_bitwise():
    a_quad_equals_w9(YW)


def test_nest_linear_is_u1l_and_t_x_of_u1():
    a_linear_equals_u1l(YW)


def test_nest_not_tautological():
    a_nontautological(YW)


def test_shift_y1e_252_no_wrap_mask_k1e():
    a_shift(YW)


def test_assemble_base_is_fa_not_srck():
    a_assemble_base(YW)
