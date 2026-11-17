"""W9-X, проверки тестировщика: `a_*(xw)` берут модуль `xw` (честный `wx_walk` или мутантная копия в tmp_path) и падают AssertionError / SystemExit.
Только синтетика: реальные календарь, F_A (W1-A1), S-RCK, состояние K; поле rv реального кадра заменено NaN (`wx_walk._syn_frame`), RV_syn = F_A·e^ε. QLIKE на реальной RV не считается.
Seeds тестировщика (объявлены до запуска; ≥ 69600; 53000…57999 не используются; 69555 обойдён): 69601 нуль, 69602 перераспределение, 69603 PIT, 69604 смещение;
69610…69616 нуль, 69620…69621 перераспределение, 69630 смещение — малые прогоны условий допуска; 69640…69643 — замок (`test_s18_wx_chkver.py`).
Подмены — monkeypatch и копии исходников в tmp_path; дерево, ADMIT.*, CHECKPOINT, ALL_TRIALS не правятся; `--admit` / `--run` на боевых путях не вызываются."""
from __future__ import annotations

import numpy as np

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wq_model as QM
from models_v2.s18 import ws_model as SM
from models_v2.s18 import ws_syn as SS
from models_v2.s18 import ws_walk as SW
from models_v2.s18 import wu_walk as UW
from models_v2.s18 import wx_walk as XW
from test_s18_wu_ver import CAUGHT, ROOT, _expect_refuse, mutant  # noqa: F401

SEEDS = dict(null=69601, red=69602, bias=69604)
SEED_PIT = 69603
GEN = dict(null=KS.null, red=SS.redist, bias=SS.bias)
VARS = ("wx1n", "wx1ne")
_C: dict = {}


def D0() -> dict:
    if "D" not in _C:
        _C["D"] = XW._syn_frame()
    return _C["D"]


def world(kind: str, seed: int = 0) -> dict:
    seed = seed or SEEDS[kind]
    if (kind, seed) not in _C:
        _C[(kind, seed)] = KS.with_rv(D0(), GEN[kind](D0(), seed))
    return _C[(kind, seed)]


def src_of(kind: str, v: str) -> list:
    """Честный источник b̂ этого мира: `wu_walk.walk` (W8-U1 / W8-U1e)."""
    if ("src", kind, v) not in _C:
        _C[("src", kind, v)] = UW.walk(world(kind), XW.VARS[v]["src"])
    return _C[("src", kind, v)]


def run_df(xw, Ds, v, pool=None, src=None):
    return xw.assemble(Ds, v, xw.walk(Ds, v, pool, src))


def lme(h) -> float:
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(np.asarray(h) - c))))


def expected(Ds, v, a, b, p):
    """Независимо от `ws_model`: ln A месяца = clip(h_R; min_T h, max_T h) − ln mean_T e^h (честная сборка X через `XW._month`)."""
    P = np.asarray(RL.pool_of("CK", None, Ds["x"], a), int)
    T, okR, _, _, hT, hR = XW._month(Ds, XW.VARS[v], a, b, P, np.asarray(p[:7], float))
    m = lme(hT)
    out = np.zeros(b - a)
    out[okR] = np.clip(hR, hT.min(), hT.max()) - m
    return out, hT, m, int(np.sum(np.clip(hR, hT.min(), hT.max()) != hR))


def a_src_bitwise(xw):
    """b̂, T, X_T, X_R прохода W9 = `wu_walk.walk` (W8-U1 / W8-U1e) побитно, активность и n_T те же."""
    for kind in ("null", "red"):
        Ds = world(kind)
        for v in VARS:
            pu = src_of(kind, v)
            px = xw.walk(Ds, v, src=pu)
            for (_, _, ru), (_, _, rx) in zip(pu, px):
                if ru["active"]:
                    assert ru["p"][:7].tobytes() == rx["p"][:7].tobytes() and ru["sha"] == rx["sha"] and ru["nT"] == rx["nT"], "[%s] %s: b̂, T или X ≠ W8-U" % (kind, v)
                else:
                    assert not rx["active"] and rx["lnA"] is None


def a_expected(xw, kinds=("null", "red", "bias")):
    """ln A на каждом активном месяце = независимая формула; mean_T A = 1 (≤ 1e-12), обрезка на T тождественна; вне маски/до включения ln A = 0."""
    nclip = 0
    for kind in kinds:
        Ds = world(kind)
        for v in VARS:
            pu = src_of(kind, v)
            for (a, b, r), (_, _, s) in zip(xw.walk(Ds, v, src=pu), pu):
                if not r["active"]:
                    assert r["lnA"] is None
                    continue
                e, hT, m, nc = expected(Ds, v, a, b, s["p"])
                nclip += nc
                mT = float(np.mean(np.exp(np.clip(hT, hT.min(), hT.max()) - m)))
                assert abs(mT - 1.0) <= 1e-12, "mean_T A = %.3e" % mT
                assert np.abs(r["lnA"] - e).max() <= 1e-12, "[%s] %s месяц %d: ln A ≠ независимой формуле (max %.2e)" % (kind, v, a, np.abs(r["lnA"] - e).max())
    return nclip


def a_ws2n(xw):
    """W9-U1n = `ws_walk.walk(F⁰ := F_A, "ws2n")` побитно (оператор S над той же формой) в трёх мирах."""
    n = len(D0()["d"])
    for kind in ("null", "red", "bias"):
        Ds = world(kind)
        assert XW._lnA(xw.walk(Ds, "wx1n", src=src_of(kind, "wx1n")), n).tobytes() == XW._lnA(SW.walk(Ds, "ws2n"), n).tobytes(), "[%s] U1n ≠ ws2n" % kind


def a_empty_pool(xw):
    """Пустой пул (источник на том же пустом пуле) ⇒ F = F_A побитно у 2 рядов."""
    empty = lambda a: np.array([], int)  # noqa: E731
    Ds = world("null")
    for v in VARS:
        df = run_df(xw, Ds, v, pool=empty, src=UW.walk(Ds, XW.VARS[v]["src"], empty))
        assert df["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: пустой пул, F ≠ F_A" % v


def a_const_h(xw):
    """h ≡ константа (наклоны 0, свободный член 0; 0,37; −1,2) ⇒ F = F_A побитно."""
    Ds = world("null")
    for v in VARS:
        for c in (0.0, 0.37, -1.2):
            sc = [(a, b, dict(r, p=np.r_[c, np.zeros(6), np.full(XW.NP - 7, np.nan)]) if r["active"] else r) for a, b, r in src_of("null", v)]
            assert run_df(xw, Ds, v, src=sc)["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: h ≡ %.2f, F ≠ F_A" % (v, c)


def a_lemma(lam=None, nmonths=10):
    """Лемма: b̂(ε + c) = b̂(ε) + c·e₀ (свободный член без штрафа) ⇒ наклоны и ln A после нормировки не зависят от уровня цели."""
    Ds = world("red")
    lam = QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7) if lam is None else lam
    e = np.log(Ds["rv"] / Ds["F0"])
    pu = [(a, b, r) for a, b, r in src_of("red", "wx1n") if r["active"]]
    for a, b, r in pu[:: max(1, len(pu) // nmonths)]:
        P = np.asarray(RL.pool_of("CK", None, Ds["x"], a), int)
        T, okR, XT, XR, _, _ = XW._month(Ds, XW.VARS["wx1n"], a, b, P, r["p"][:7])
        if not okR.any():
            continue
        QT, QR = XW.W.design(XT, XR, "scale")
        b0 = QM.fit_ln(QT, e[T], lam)
        for c in (-0.3, 0.7):
            bc = QM.fit_ln(QT, e[T] + c, lam)
            e0 = np.r_[c, np.zeros(6)]
            assert np.abs(bc - b0 - e0).max() <= 1e-10, "лемма b̂(ε + c) = b̂(ε) + c·e₀ нарушена: %.2e" % np.abs(bc - b0 - e0).max()
            assert np.abs(SM.final(QT @ bc, QR @ bc)[0] - SM.final(QT @ b0, QR @ b0)[0]).max() <= 1e-10


def a_shift(xw, Dx=None):
    """W9-U1ne: источник x = позиция − 252 сессии без переноса; вход shift, b̂ = W8-U1e; маска K1e (22 строки) у ne, 1 строка у n; нормировка та же."""
    Dd = Dx or D0()
    src, pos = np.asarray(Dd["src"]), np.asarray(Dd["pos"])
    lag = np.searchsorted(Dd["sdates"], Dd["d"]) - src
    assert (src == pos - 252).all() and (src >= 0).all() and (src < pos).all() and lag.min() == lag.max() == 252, "сдвиг ≠ ровно 252 сессии или с переносом"
    n, v = xw.spec("wx1n"), xw.spec("wx1ne")
    assert v["z"] == "shift" and v["src"] == "wu1e" and n["z"] == "main" and n["src"] == "wu1", "вход/источник b̂ рядов W9 ≠ shift/W8-U1e и main/W8-U1"
    assert int(Dd["masks"]["shift"].sum()) == 22 and int(Dd["masks"]["main"].sum()) == 1
    Ds = world("null")
    assert (run_df(xw, Ds, "wx1ne", src=src_of("null", "wx1ne"))["masked"].to_numpy() == Ds["masks"]["shift"]).all(), "маска ряда ≠ K1e"


def a_const_bad(xw):
    """`const_bad`: честный разрыв ln A(W9) − ln A(U) постоянен в месяце и = −(k_T + m_T); порча одного месяца на 1e-6 — флаг."""
    Ds = world("red")
    pu = src_of("red", "wx1n")
    parts = xw.walk(Ds, "wx1n", src=pu)
    msk = Ds["masks"]["main"]
    assert xw.const_bad(parts, XW._lnA(pu, len(Ds["d"])), msk) == [], "честный разрыв флагуется"
    i = next(i for i, (_, _, r) in enumerate(parts) if r["active"] and r["lnA"] is not None)
    bad = [(a, b, dict(r, lnA=r["lnA"] + 1e-6) if j == i else r) for j, (a, b, r) in enumerate(parts)]
    assert xw.const_bad(bad, XW._lnA(pu, len(Ds["d"])), msk), "const_bad слепа к порче 1e-6 (допуск слишком широк)"
    bad = [(a, b, dict(r, lnA=r["lnA"] + np.linspace(-1e-6, 1e-6, len(r["lnA"]))) if j == i else r) for j, (a, b, r) in enumerate(parts)]
    assert xw.const_bad(bad, XW._lnA(pu, len(Ds["d"])), msk), "const_bad слепа к непостоянному разрыву"


def a_pit_months(Ds):
    pos = YA.month_starts(D0()["x"]["d"])
    return pos, [a for a in pos if len(RL.pool_of("CK", None, D0()["x"], a)) >= RW.MIN_POOL]
