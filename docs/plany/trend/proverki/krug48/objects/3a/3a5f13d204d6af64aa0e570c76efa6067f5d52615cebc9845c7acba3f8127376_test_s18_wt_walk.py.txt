"""W8-T, проверки тестировщика помесячного прохода `wt_walk` на честном коде (мутанты — `test_s18_wt_walk_mut.py`).
Seeds тестировщика: 67201 (нуль), 67301 (мир ранга 1), 67302 (мир ранга 1 для PIT) — см. `tests/wt_tlib.py`. Только синтетика: реальные календарь, F⁰ = S-RCK, состояние склада K; RV_syn = F⁰·e^ε.
Реальная RV не читается; Охрана `run` и реальный ряд W8 (`skipif` по отсутствию `data/regen/harj_struct/W8/T/W8-T1.parquet`) — `test_s18_wt_run.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_model as M
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wk_walk as WK
from models_v2.s18 import wq_walk as Q
from models_v2.s18 import wt_syn as TS
from models_v2.s18 import wt_walk as T0
from wt_tlib import refuses

pytestmark = pytest.mark.skipif(not WKD.OUT.exists(), reason="нет склада W3-K")
_C: dict = {}
VARS3 = ("wt1", "wt1d", "wt1e")


def D():
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def world(kind="r1", seed=67301):
    d = D()
    return KS.with_rv(d, TS.r1w(d, seed) if kind == "r1" else KS.null(d, seed))


def lnA(parts, n):
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def base(T, var, kind="r1", seed=67301):
    key = (id(T), var, kind, seed)
    if key not in _C:
        Ds = world(kind, seed)
        _C[key] = (Ds, T.walk(Ds, var))
    return _C[key]


def active(parts):
    return [(a, b, r) for a, b, r in parts if r["active"]]


def a_recon(T, var):
    """Независимая сборка ln A месяца по p0…p7: z̃ по T, w = z̃/√s, k_T = ln mean_T(U·e^{−h}) именно своей формы (T1 / T1d), обрезка [min_T h; max_T h]; месяцы 1, 38, 75."""
    Ds, parts = base(T, var)
    sp = T.VARS[var]
    Z, mask, U, act = Ds["Z"][sp["z"]], Ds["masks"][sp["z"]], Ds["rv"] / Ds["F0"], active(parts)
    for a, b, r in (act[0], act[len(act) // 2], act[-1]):
        P = np.asarray(RL.pool_of("CK", None, Ds["x"], a), int)
        Tm, R = P[~mask[P]], np.arange(a, b)
        okR = ~mask[R]
        XT, XR = M.std(Z[Tm], Z[R[okR]])
        rt = np.sqrt((XT[:, 1:] ** 2).std(axis=0, ddof=1))
        WT, WR = XT[:, 1:] / rt, XR[:, 1:] / rt
        th, v = r["p"][:5], r["p"][5:8]
        h = (lambda X, W: X @ th[:4] + th[4] * (W @ v) ** 2) if sp["form"] == "r1" else (lambda X, W: X @ th[:4] + th[4] * ((W * W) @ (v * v)))
        hT = h(XT, WT)
        k = float(np.log(np.mean(U[Tm] * np.exp(-hT))))
        ref = np.zeros(len(R))
        ref[okR] = k + np.clip(h(XR, WR), hT.min(), hT.max())
        assert abs(abs(np.linalg.norm(v)) - 1) <= 1e-12, "‖v‖ ≠ 1"
        assert abs(r["k"] - k) <= 1e-12 and np.max(np.abs(r["lnA"] - ref)) <= 1e-12, "%s: ln A месяца ≠ независимой сборке (k_T своей формы, обрезка по T)" % var


def a_t1d_params(T):
    """W8-T1d — те же (a, b, c, v) и старт, что у W8-T1, побитно, в каждом месяце (выключение, не переобучение)."""
    p1, p2 = base(T, "wt1")[1], base(T, "wt1d")[1]
    assert all(r1["p"].tobytes() == r2["p"].tobytes() and r1["start"] == r2["start"] for (_, _, r1), (_, _, r2) in zip(p1, p2)), "параметры T1d ≠ T1"
    assert any(np.any(r1["lnA"] != r2["lnA"]) for (_, _, r1), (_, _, r2) in zip(active(p1), active(p2))), "T1d ≡ T1 на мире ранга 1 — абляция слепа"


def a_inclusion(T):
    """75 активных месяцев с 2020-08-03, пул ≥ 630 у каждого; до включения ln A нет, F = F⁰ копией; строки маски — F = F⁰."""
    Ds, parts = base(T, "wt1")
    act = active(parts)
    assert len(act) == 75 and pd.Timestamp(Ds["d"][act[0][0]]).date() == pd.Timestamp("2020-08-03").date() and all(r["n"] >= RW.MIN_POOL == 630 for _, _, r in act)
    assert all(r["lnA"] is None and not np.isfinite(r["k"]) for _, _, r in parts if not r["active"]), "до включения — без подгонки"
    assert all((r["lnA"][Ds["masks"]["main"][a:b]] == 0).all() for a, b, r in act), "в строках маски ln A = 0 (F = F⁰)"
    df = T.assemble(Ds, "wt1", parts)
    ina = ~df["active"].to_numpy() | df["masked"].to_numpy()
    assert int(df["masked"].sum()) == 1 and df["F"].to_numpy()[ina].tobytes() == Ds["F0"][ina].tobytes(), "до включения и в маске F = F⁰ побитно"


def _corrupt(Ds, i, rng):
    ds = Ds["d"][i]
    C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
    C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
    for z in C["Z"].values():
        z[fd] += rng.normal(0, 2.0, z[fd].shape)
    return C


def a_pit(T, vars_=VARS3, which=(10, 40, 70)):
    """PIT на боевом `walk`: порча RV с t⁺ > d*, F⁰ и z с d > d* (d* — первый день активного месяца и день внутри) не меняет ln A ≤ d* побитно; порча пары пула меняет."""
    Ds = world("r1", 67302)
    n, rng = len(Ds["F0"]), np.random.default_rng(67302)
    act = [a for a in YA.month_starts(Ds["x"]["d"]) if len(RL.pool_of("CK", None, Ds["x"], a)) >= RW.MIN_POOL]
    b0 = {v: lnA(T.walk(Ds, v), n) for v in vars_}
    for i in [act[w] for w in which] + [act[which[1]] + 7]:
        C = _corrupt(Ds, i, rng)
        for v in vars_:
            assert lnA(T.walk(C, v), n)[: i + 1].tobytes() == b0[v][: i + 1].tobytes(), "%s: порча после d* = %s меняет прогноз ≤ d*" % (v, pd.Timestamp(Ds["d"][i]).date())
    a = act[which[1]]
    P = RL.pool_of("CK", None, Ds["x"], a)
    C2 = dict(Ds, rv=Ds["rv"].copy())
    C2["rv"][int(P[np.argmax(Ds["tp"][P])])] *= 50.0
    for v in vars_:
        assert lnA(T.walk(C2, v), n)[a: a + 15].tobytes() != b0[v][a: a + 15].tobytes(), "%s: порча пары пула не меняет прогноз" % v


def a_closed_plus_one(T):
    Ds = world("r1", 67302)
    plus = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a) if a < len(Ds["d"]) else RL.pool_of("CK", None, Ds["x"], a)  # noqa: E731
    for v in VARS3:
        refuses(T.walk, Ds, v, plus)


def a_nests(T):
    """λ_Q = 1e12 → Q2L (`wq_walk`) ≤ 1e-8; T, XT, XR = W6-Q2 (sha); осевая v: T1d ≡ T побитно; пустой пул → F = F⁰ побитно у 3 рядов."""
    for kind, seed in (("null", 67201), ("r1", 67301)):
        Ds, n = world(kind, seed), len(D()["F0"])
        assert np.max(np.abs(lnA(T.walk(Ds, "t1big"), n) - lnA(Q.walk(Ds, "q2l"), n))) <= 1e-8, "λ_Q → ∞ ≠ Q2L"
        assert all(r1["sha"] == r2["sha"] for (_, _, r1), (_, _, r2) in zip(T.walk(Ds, "t1ax0"), Q.walk(Ds, "wq2"))), "T, XT, XR ≠ W6-Q2"
        assert all(lnA(T.walk(Ds, "t1ax%d" % j), n).tobytes() == lnA(T.walk(Ds, "t1ax%dd" % j), n).tobytes() for j in range(3)), "осевая v: T1d ≠ T"
    Ds = world("null", 67201)
    for v in T.VARS:
        df = T.assemble(Ds, v, T.walk(Ds, v, lambda a: np.array([], int)))
        assert df["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: пустой пул → F ≠ F⁰ побитно" % v


def a_shift(T, Dd=None):
    """T1e: z = Z["shift"] = z сессии склада на 252 раньше (независимо из склада), без переноса (нет np.roll), NaN при src < 0, маска K1e 22 строки; подгонка/λ/старты = T1."""
    Dd = Dd or D()
    st = WKD.load(WKD.OUT)
    zs = np.column_stack([st[c] for c in WKD.ZCOLS])
    pos = st["dates"].get_indexer(pd.DatetimeIndex(Dd["d"]))
    exp = np.full((len(pos), 3), np.nan)
    exp[pos - 252 >= 0] = zs[pos[pos - 252 >= 0] - 252]
    assert np.array_equal(Dd["Z"]["shift"], exp, equal_nan=True), "Z[shift] ≠ z сессии −252 без переноса"
    assert (Dd["src"] == pos - 252).all() and int(Dd["masks"]["shift"].sum()) == 22
    v1, ve = T.VARS["wt1"], T.VARS["wt1e"]
    assert ve["z"] == "shift" and all(ve[k] == v1[k] for k in ("form", "lam", "fix")), "T1e ≠ T1 кроме состояния"


def a_determinism(T):
    Ds = world("null", 67201)
    p1, p2 = T.walk(Ds, "wt1"), T.walk(Ds, "wt1")
    assert all((r1["lnA"] is None) == (r2["lnA"] is None) and (r1["lnA"] is None or (r1["lnA"].tobytes() == r2["lnA"].tobytes() and r1["p"].tobytes() == r2["p"].tobytes() and r1["start"] == r2["start"]))
               for (_, _, r1), (_, _, r2) in zip(p1, p2)), "два прохода не равны побитно"


def a_vars(T):
    ids = [v["id"] for v in T.VARS.values()]
    assert ids == ["W8-T1", "W8-T1d", "W8-T1e"] and len(T.VARS) <= 4 and T.VARS["wt1d"]["form"] == "offdiag0" and T.VARS["wt1"]["form"] == "r1" and T.VARS["wt1"]["fix"] is None


@pytest.mark.parametrize("fn", [a_t1d_params, a_inclusion, a_closed_plus_one, a_shift, a_determinism, a_vars, a_nests, a_pit], ids=lambda f: f.__name__)
def test_honest(fn):
    fn(T0)


@pytest.mark.parametrize("var", VARS3)
def test_honest_recon(var):
    a_recon(T0, var)


