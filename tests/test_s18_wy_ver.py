"""W10-Y, проверки тестировщика: `a_*(yw)` берут модуль `yw` (честный `wy_walk` или мутантная копия в tmp_path) и падают AssertionError / SystemExit.
Только синтетика: реальные календарь, F_A (W1-A1), S-RCK, состояние K; поле rv реального кадра заменено NaN (`wy_walk.syn_frame`), RV_syn = F_A·e^ε. QLIKE на реальной RV не считается.
Seeds тестировщика (объявлены в `W10/Y/GATES_TEST.md`; вне SEEDS.md, вне 58000…58999): 71701 нуль, 71702 П1, 71703 П2, 71704 PIT, 71705 линейный,
71710…71714 малые нулевые прогоны, 71720…71722 условия мира, 71730…71733 замок и `run`.
Независимая сборка месяца `ref_month` — свой код (усечённые степени, lstsq, edf через шляпную матрицу, brentq): не использует `wy_model`."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from models_v2.s18 import r_loss as RL
from models_v2.s18 import wk_model as M
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wp_walk as W
from models_v2.s18 import wy_syn as YS
from models_v2.s18 import ws_syn as SS
from models_v2.s18 import wy_walk as YW
from test_s18_wu_ver import CAUGHT, ROOT, _expect_refuse, mutant  # noqa: F401

SEEDS = dict(null=71701, p1=71702, p2=71703, lin=71705)
SEED_PIT = 71704
GEN = dict(null=KS.null, p1=SS.redist, p2=YS.formw, lin=YS.linw)
VARS = ("wy1", "wy1l", "wy1e")
_C: dict = {}


def D0() -> dict:
    if "D" not in _C:
        _C["D"] = YW.syn_frame()
    return _C["D"]


def world(kind: str, seed: int = 0) -> dict:
    seed = seed or SEEDS[kind]
    if (kind, seed) not in _C:
        _C[(kind, seed)] = KS.with_rv(D0(), GEN[kind](D0(), seed))
    return _C[(kind, seed)]


def run_df(yw, Ds, v, **kw):
    return yw.assemble(Ds, v, yw.walk(Ds, v, **kw))


def my_ncs(x, xi):
    a, b, c = (float(v) for v in xi)
    d = lambda k: (np.clip(x - k, 0.0, None) ** 3 - np.clip(x - c, 0.0, None) ** 3) / (c - k)  # noqa: E731
    return d(a) - d(b)


def my_edf(Q, lam):
    n = len(Q)
    return float(np.trace(Q @ np.linalg.solve(Q.T @ Q + 2.0 * n * np.diag(lam), Q.T)))


def my_basis(XT, XR):
    NT, NR, xi, s = np.zeros((len(XT), 3)), np.zeros((len(XR), 3)), np.full((3, 3), np.nan), np.full(3, np.nan)
    for j in range(3):
        zt, zr = XT[:, 1 + j], XR[:, 1 + j]
        k = np.quantile(zt, [0.1, 0.5, 0.9])
        if min(k[1] - k[0], k[2] - k[1]) < 1e-6:
            continue
        nt, nr = my_ncs(zt, k), my_ncs(zr, k)
        A = np.c_[np.ones(len(zt)), zt]
        co = np.linalg.lstsq(A, nt, rcond=None)[0]
        res = nt - A @ co
        sj = float(res.std(ddof=1))
        if sj < 1e-8:
            continue
        NT[:, j], NR[:, j], xi[j], s[j] = res / sj, (nr - np.c_[np.ones(len(zr)), zr] @ co) / sj, k, sj
    return NT, NR, xi, s


def ref_month(Ds, a, b, form="ncs", zkey="main"):
    """Независимая сборка месяца: T, R, X, базис, λ_N (равные edf с U1), b̂ (расширенный МНК), ln A. Всё — по T месяца."""
    P = np.asarray(RL.pool_of("CK", None, Ds["x"], a), int)
    mk, Z = Ds["masks"][zkey], Ds["Z"][zkey]
    T = P[~mk[P]]
    R = np.arange(a, b)
    R = R[~mk[R]]
    XT, XR = M.std(Z[T], Z[R])
    NT, NR, xi, s = my_basis(XT, XR)
    QT, QR = (XT, XR) if form == "lin" else (np.hstack([XT, NT]), np.hstack([XR, NR]))
    lu = np.r_[0.0, np.full(3, 0.25), np.full(3, 0.5)]
    ln = np.nan
    if form == "lin":
        lam = np.r_[0.0, np.full(3, 0.25)]
    else:
        tgt = my_edf(W.design(XT, XR, "scale")[0], lu)
        lamf = lambda t: np.r_[0.0, np.full(3, 0.25), np.full(3, np.exp(t))]  # noqa: E731
        ln = float(np.exp(brentq(lambda t: my_edf(QT, lamf(t)) - tgt, np.log(1e-4), np.log(1e4), xtol=1e-14)))
        lam = lamf(np.log(ln))
    e, n = np.log(Ds["rv"][T] / Ds["F0"][T]), len(T)
    A = np.vstack([QT / np.sqrt(n), np.diag(np.sqrt(2.0 * lam))])
    th = np.linalg.lstsq(A, np.r_[e / np.sqrt(n), np.zeros(len(lam))], rcond=None)[0]
    hT, hR = QT @ th, QR @ th
    m = float(hT.max() + np.log(np.mean(np.exp(hT - hT.max()))))
    return dict(T=T, R=R, QT=QT, QR=QR, th=th, lam=lam, lam_n=ln, hT=hT, m=m, lnA=np.clip(hR, hT.min(), hT.max()) - m, xi=xi, s=s)


def _months(yw, Ds, v):
    return [(a, b, r) for a, b, r in yw.walk(Ds, v) if r["active"]]


def a_ref(yw, kinds=("null", "p1", "p2"), vs=VARS):
    """ln A, b̂, λ_N, узлы и масштабы каждого активного месяца = независимой сборке (≤ 1e-7); у честного кода есть обрезка строк R."""
    nclip = 0
    for kind in kinds:
        Ds = world(kind)
        for v in vs:
            for a, b, r in _months(yw, Ds, v):
                z = yw.spec(v)
                e = ref_month(Ds, a, b, z["form"], z["z"])
                nclip += r["nclip"]
                assert r["lnA"] is not None and len(r["lnA"][~Ds["masks"][z["z"]][a:b]]) == len(e["lnA"])
                assert not len(e["lnA"]) or np.abs(r["lnA"][~Ds["masks"][z["z"]][a:b]] - e["lnA"]).max() <= 1e-7, "[%s] %s месяц %d: ln A ≠ независимой сборке" % (kind, v, a)
                assert np.abs(r["p"][: len(e["th"])] - e["th"]).max() <= 1e-7, "[%s] %s месяц %d: b̂ ≠ независимой сборке" % (kind, v, a)
                if z["form"] == "ncs":
                    assert abs(r["lam_n"] - e["lam_n"]) <= 1e-7 * e["lam_n"], "[%s] %s месяц %d: λ_N ≠ независимой сборке" % (kind, v, a)
                    assert np.allclose(r["xi"], e["xi"], rtol=0, atol=1e-12) and np.allclose(r["sN"], e["s"], rtol=1e-9, atol=0), "узлы или масштабы ≠ независимой сборке"
    return nclip


def a_columns(yw):
    """Колонки ряда: p0…p6 = b̂, p7 пусто, k = −m_T, F_A = опора; lam_N, edf, edf_U, edf_flag, ndeg, xi_j_k, sN_j заполнены на активных и пусты вне."""
    Ds = world("p2")
    df = run_df(yw, Ds, "wy1")
    act = df["active"].to_numpy(bool)
    assert df["F_A"].to_numpy().tobytes() == Ds["F0"].tobytes()
    for c in ["lam_N", "edf", "edf_U", "edf_flag", "ndeg", "xi_1_1", "xi_3_3", "sN_1", "sN_3"]:
        assert df[c].notna().to_numpy()[act].all() and df[c].isna().to_numpy()[~act].all(), "колонка %s: заполнение не по активным" % c
    assert (df["edf_flag"][act] == 0).all() and (df["ndeg"][act] == 0).all() and df["p7"].isna().all()
    a, b, r = _months(yw, Ds, "wy1")[30]
    e = ref_month(Ds, a, b)
    row = df.iloc[a]
    assert np.allclose([row["p%d" % i] for i in range(7)], e["th"], atol=1e-7) and abs(row["k"] + e["m"]) <= 1e-9, "p0…p6 или k ≠ b̂ / −m_T"
    assert abs(row["lam_N"] - e["lam_n"]) <= 1e-7 * e["lam_n"] and abs(row["edf"] - row["edf_U"]) <= 1e-9 and 3.0 < row["edf_U"] < 7.0, "lam_N / edf / edf_U в колонках не те"
    assert np.allclose([row["sN_%d" % j] for j in (1, 2, 3)], e["s"], rtol=1e-9) and np.allclose([row["xi_%d_%d" % (j, k)] for j in (1, 2, 3) for k in (1, 2, 3)], e["xi"].ravel(), atol=1e-12)


def a_edf(yw):
    """edf Y1 = edf U1 на T (своя формула, шляпная матрица) ≤ 1e-9 на каждом активном месяце; флагов 0; edf при λ_N = 0,5 больше (тот же номер — другая регуляризация)."""
    Ds, n = world("p2"), 0
    for v in ("wy1", "wy1e"):
        for a, b, r in _months(yw, Ds, v):
            m_ = yw.month(Ds, v, a, b, np.asarray(RL.pool_of("CK", None, Ds["x"], a), int))
            QU = W.design(m_["XT"], m_["XR"], "scale")[0]
            eu = my_edf(QU, np.r_[0.0, np.full(3, 0.25), np.full(3, 0.5)])
            ey = my_edf(m_["QT"], m_["lam"])
            assert abs(ey - eu) <= 1e-9 and m_["flag"] == 0, "%s месяц %d: edf Y1 %.12f ≠ edf U1 %.12f" % (v, a, ey, eu)
            assert abs(r["edf"] - ey) <= 1e-9 and abs(r["edf_U"] - eu) <= 1e-9, "записанные edf ≠ своей формуле"
            n += 1
    assert n > 100


def a_level(yw):
    """mean_T A = 1 (≤ 1e-12), обрезанных строк T нет; границы обрезки R — [min_T h, max_T h]; уровень не k_T: ln A + m_T ∈ [min_T h; max_T h]."""
    Ds = world("p1")
    for v in VARS:
        for a, b, r in _months(yw, Ds, v):
            z = yw.spec(v)
            e = ref_month(Ds, a, b, z["form"], z["z"])
            hT = e["QT"] @ r["p"][: e["QT"].shape[1]]
            m = float(hT.max() + np.log(np.mean(np.exp(hT - hT.max()))))
            assert abs(np.mean(np.exp(hT - m)) - 1.0) <= 1e-12 and abs(r["k"] + m) <= 1e-9, "%s: mean_T A ≠ 1 или k ≠ −m_T" % v
            ln = r["lnA"][~Ds["masks"][z["z"]][a:b]] + m
            assert not len(ln) or (ln.min() >= hT.min() - 1e-10 and ln.max() <= hT.max() + 1e-10), "%s: обрезка не по [min_T h, max_T h]" % v
            assert not r["lev"]["nclip_T"], "обрезаны строки T"


def a_lemma(yw, nm=12):
    """Сдвиг цели на c не меняет наклоны и ln A (свободный член без штрафа): b̂(ε + c) = b̂(ε) + c·e₀ по матрицам и штрафу месяца."""
    from models_v2.s18 import wq_model as QM
    Ds = world("p1")
    e_all = np.log(Ds["rv"] / Ds["F0"])
    ms = _months(yw, Ds, "wy1")
    for a, b, r in ms[:: max(1, len(ms) // nm)]:
        m_ = yw.month(Ds, "wy1", a, b, np.asarray(RL.pool_of("CK", None, Ds["x"], a), int))
        Q, lam, e = m_["QT"], m_["lam"], e_all[m_["T"]]
        b0 = QM.fit_ln(Q, e, lam)
        for c in (-0.3, 0.7):
            d = QM.fit_ln(Q, e + c, lam) - b0
            assert np.abs(d - np.r_[c, np.zeros(Q.shape[1] - 1)]).max() <= 1e-10, "лемма: наклоны зависят от уровня цели (штраф на свободный член?)"


def a_finite(yw):
    """F > 0 и конечен у трёх рядов в нулевом мире, П1 и П2."""
    for kind in ("null", "p1", "p2"):
        for v in VARS:
            F = run_df(yw, world(kind), v)["F"].to_numpy()
            assert np.isfinite(F).all() and (F > 0).all(), "[%s] %s: F не конечен или ≤ 0" % (kind, v)
