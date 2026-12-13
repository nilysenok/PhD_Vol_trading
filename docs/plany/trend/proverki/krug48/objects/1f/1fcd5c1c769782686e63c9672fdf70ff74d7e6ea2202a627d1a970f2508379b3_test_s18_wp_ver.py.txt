"""W5-P, независимая проверка (проверяющий P, 16.11.2026, стадия 2): честный код проходит, подложенные ошибки — `test_s18_wp_mut.py` (вызывает те же `a_*`).
Миры — синтетика `wp_syn` / `wk_syn` на реальных календаре, F⁰ и состоянии; реальная RV t⁺ D_M в подгонку и потери не входит (`with_rv` заменяет её до любой подгонки).
`a_*` — проверки: AssertionError = дефект. Подмены в процессе — try/finally (класс № 43/52); копии модуля — в tmp_path."""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_model as M
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wk_walk as WK
from models_v2.s18 import wp_chk as C
from models_v2.s18 import wp_model as PM
from models_v2.s18 import wp_syn as S
from models_v2.s18 import wp_walk as W

ROOT = WKD.ROOT
DOC = ROOT / "docs/otchety/harj_struct/W5/P"
LAM = 1e-3
G_DECL = np.array([-0.09, 0.10, 0.05, 0.0, 0.08, -0.03, 0.04])          # CARD разд. 9 / wp_syn: объявленная квадратичная истина
OPT_TIGHT = dict(maxiter=5000, ftol=1e-15, gtol=1e-12)


@functools.lru_cache(None)
def base() -> dict:
    if not WKD.OUT.exists():
        pytest.skip("нет склада W3/K")
    return WK.load(st=WKD.load(WKD.OUT))


@functools.lru_cache(None)
def world(kind: str) -> dict:
    D = base()
    rv = {"quad": lambda: S.quadw(D, 0), "lin": lambda: S.linw(D, 0), "null": lambda: KS.null(D, 10)}[kind]()
    return KS.with_rv(D, rv)


def run(Ds, v, W_=W, pool=None):
    return W_.assemble(Ds, v, W_.walk(Ds, v, pool))


def lnA(parts, n):
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def month(Ds, var, k=0):
    v = W.spec(var)
    Z, mask = Ds["Z"][v["z"]], Ds["masks"][v["z"]]
    pos = YA.month_starts(Ds["x"]["d"])
    act = [i for i, a in enumerate(pos) if len(RL.pool_of("CK", None, Ds["x"], a)) >= RW.MIN_POOL]
    i = act[k]
    a, b = pos[i], (pos[i + 1] if i + 1 < len(pos) else len(Ds["F0"]))
    P = RL.pool_of("CK", None, Ds["x"], a)
    T, R = P[~mask[P]], np.arange(a, b)
    ok = ~mask[R]
    XT, XR = M.std(Z[T], Z[R[ok]])
    return dict(a=a, b=b, T=T, R=R, ok=ok, XT=XT, XR=XR)


def spiked(Ds, k):
    """Копия мира: в строке a+1 месяца k состояние ×1e3 (выброс за ±4 после стандартизации)."""
    a = month(Ds, "wp1", k)["a"]
    Z = {n: z.copy() for n, z in Ds["Z"].items()}
    Z["main"][a + 1] = Z["main"][a + 1] * 1e3 + 1e3
    return dict(Ds, Z=Z), a


def ref_point(Q, U, lam):
    def f(g):
        q, rg = U * np.exp(-(Q @ g)), np.r_[0.0, g[1:]]
        return np.mean(q + Q @ g) + lam * rg @ rg, Q.T @ (1 - q) / len(U) + 2 * lam * rg
    g0 = np.zeros(Q.shape[1])
    g0[0] = np.log(U.mean())
    return minimize(f, g0, jac=True, method="L-BFGS-B", options=OPT_TIGHT).x


def ref_dist(Xb, e, lam):
    def f(b):
        r = e - Xb @ b
        v, bb = np.mean(r * r), np.r_[0.0, b[1:]]
        return 0.5 * np.log(v) + 0.5 + lam * bb @ bb, -(Xb.T @ r) / (len(e) * v) + 2 * lam * bb
    b = minimize(f, np.linalg.lstsq(Xb, e, rcond=None)[0], jac=True, method="L-BFGS-B", options=OPT_TIGHT).x
    return b, 0.5 * np.log(np.mean((e - Xb @ b) ** 2))


def a_form(Ds, W_=W):
    ex = lambda X: np.hstack([X, X[:, 1:] ** 2])  # noqa: E731
    for k in (0, 20, 50):
        Dx, _ = spiked(Ds, k)
        m = month(Dx, "wp1", k)
        XT, XR = m["XT"], m["XR"]
        QT, QR = W_.design(XT, XR, "on")
        assert QT.shape[1] == 7 and QT.tobytes() == ex(XT).tobytes() and QR.tobytes() == ex(XR).tobytes(), "форма ≠ [1, z̃, z̃²] без взаимодействий"
        assert np.abs(XT[:, 1:]).max() <= 4 and np.abs(XR[:, 1:]).max() <= 4 and QR[:, 4:].max() <= 16, "z̃ не обрезан ±4 / z̃² > 16"
        assert W_.design(XT, XR[:1], "on")[1].tobytes() == QR[:1].tobytes(), "строка R зависит от других строк R"
        assert W_.design(XR, XR, "on")[0].tobytes() == QR.tobytes(), "T и R — разные построители"


def quad_x(X):
    return np.hstack([X, X[:, 1:] ** 2])


def a_view(Ds, W_=W):
    """P1 = ровно расчёт просмотра: боевой `wk_walk` ряда wk1a с подменой `fit_point`/`shape` на [X, X₁:²] (PROTOCOL п. 1), побитно."""
    ofp, osh = M.fit_point, M.shape
    M.fit_point = lambda X, U, lam=M.LAM: ofp(quad_x(X), U, lam)
    M.shape = lambda kind, p, X: quad_x(X) @ p if kind == "point" else osh(kind, p, X)
    try:
        pv = WK.walk(Ds, "wk1a")
    finally:
        M.fit_point, M.shape = ofp, osh
    pp = W_.walk(Ds, "wp1")
    for (a, b, r), (a2, b2, r2) in zip(pv, pp):
        assert (a, b, r["active"]) == (a2, b2, r2["active"])
        if r["active"]:
            assert r["lnA"].tobytes() == r2["lnA"].tobytes() and r["p"][:7].tobytes() == r2["p"][:7].tobytes(), "P1 ≠ расчёт просмотра (побитно)"


def a_fit_ref(Ds, W_=W):
    n = len(Ds["F0"])
    for var in ("wp1", "wp2"):
        act = [(a, b, r) for a, b, r in W_.walk(Ds, var) if r["active"]]
        assert n and len(act) == 75
        for k in (0, 37, 74):
            a, b, r = act[k]
            m = month(Ds, var, k)
            QT, _ = W_.design(m["XT"], m["XR"], "on")
            U = Ds["rv"][m["T"]] / Ds["F0"][m["T"]]
            if var == "wp1":
                ref, got = ref_point(QT, U, LAM), r["p"][:7]
            else:
                b_, s_ = ref_dist(QT, np.log(U), LAM)
                ref, got = np.r_[b_, s_], r["p"][:8]
            assert np.max(np.abs(got - ref)) < 2e-5, "%s месяц %d: параметры ≠ независимому решению (λ, штраф, оптимизатор)" % (var, k)


def a_p2(Ds, W_=W):
    seen, old = [], PM.fit_dist2
    PM.fit_dist2 = lambda Xb, Xs, e, lam=PM.LAM: (seen.append((Xb.copy(), Xs.copy())), old(Xb, Xs, e, lam))[1]
    try:
        parts = W_.walk(Ds, "wp2")
    finally:
        PM.fit_dist2 = old
    m = month(Ds, "wp1", 0)
    Q, _ = W.design(m["XT"], m["XR"], "on")
    Xb, Xs = seen[0]
    assert Xb.tobytes() == Q.tobytes(), "матрица среднего P2 ≠ матрице P1"
    assert Xs.shape == (len(Xb), 1) and (Xs == 1.0).all(), "σ P2 не постоянна"
    assert np.isfinite([r for _, _, r in parts if r["active"]][0]["p"][:8]).all()


def a_shape_known():
    h = PM.shape("dist2", (np.array([0.1, 0.2]), np.array([np.log(0.5)])), np.array([[1.0, 2.0]]), np.array([[1.0]]))
    assert abs(h[0] - 0.625) < 1e-14, "h = Xb·b + σ²/2: ждали 0,625, получено %r" % h[0]
    assert abs(PM.shape("point", np.array([0.1, 0.2]), np.array([[1.0, 2.0]]))[0] - 0.5) < 1e-14


def a_calibrate():
    lnA_, k, nc = M.calibrate(np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([-5.0, 0.5, 5.0]))
    k0 = np.log((1 + np.exp(-1.0)) / 2)
    assert abs(k - k0) < 1e-14 and np.allclose(lnA_, k0 + np.array([0.0, 0.5, 1.0]), atol=1e-14) and nc == 2, "k_T / обрезка h"


def a_clip(Ds, W_=W):
    Dx, a = spiked(Ds, 3)
    r = [r for a_, _, r in W_.walk(Dx, "wp1") if a_ == a][0]
    m = month(Dx, "wp1", 3)
    QT, QR = W_.design(m["XT"], m["XR"], "on")
    p, U = r["p"][:7], Dx["rv"][m["T"]] / Dx["F0"][m["T"]]
    hT, hR = QT @ p, QR @ p
    k = np.log(np.mean(U * np.exp(-hT)))
    assert r["nclip"] >= 1, "выброс не обрезан диапазоном T"
    assert abs(k - r["k"]) < 1e-12 and np.abs(r["lnA"][m["ok"]] - (k + np.clip(hR, hT.min(), hT.max()))).max() < 1e-12, "ln A ≠ k_T + clip(h)"


def a_solver_refusal():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(400, 3))
    Q = quad_x(M.std(Z, Z)[0])
    old = M.OPT["maxiter"]
    M.OPT["maxiter"] = 1
    try:
        try:
            M.fit_point(Q, np.exp(0.3 * rng.normal(size=400)))
        except SystemExit:
            return
        raise AssertionError("несошедшийся оптимизатор не отказан (fallback)")
    finally:
        M.OPT["maxiter"] = old


def a_nest(Ds, W_=W):
    n = len(Ds["F0"])
    ka, k1 = WK.walk(Ds, "wk1a"), WK.walk(Ds, "wk1")
    for v, ref, tol in (("lin", ka, 0.0), ("k1", k1, 0.0), ("zero", ka, 1e-12)):
        pa = W_.walk(Ds, v)
        assert np.abs(lnA(pa, n) - lnA(ref, n)).max() <= tol, "вложение %s: max |Δ ln A| > %g" % (v, tol)
        if tol == 0.0:
            assert all(r["sha"] == r2["sha"] and np.nan_to_num(r["p"], nan=-9e9).tobytes() == np.nan_to_num(r2["p"], nan=-9e9).tobytes() for (_, _, r), (_, _, r2) in zip(pa, ref))
    for v in W_.VARS:
        assert run(Ds, v, W_, pool=lambda a: np.array([], int))["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "пустой пул: F ≠ S-RCK (%s)" % v


def a_gates():
    gates = (DOC / "GATES.md").read_text()
    assert C.TOL_NEST0 == 1e-12 and "≤ 1e-12" in gates, "допуск вложения B3 ≠ объявленному"
    assert PM.LAM == M.LAM == LAM and M.OPT == dict(maxiter=1000, ftol=1e-12, gtol=1e-9), "λ / оптимизатор ≠ K"


def a_pit(Ds, W_=W):
    pos = YA.month_starts(Ds["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, Ds["x"], a)) >= RW.MIN_POOL]
    base_f = {v: run(Ds, v, W_)["F"].to_numpy() for v in W_.VARS}
    rng = np.random.default_rng(7)
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = Ds["d"][i]
        Cc = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        Cc["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        Cc["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in Cc["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in W_.VARS:
            assert run(Cc, v, W_)["F"].to_numpy()[: i + 1].tobytes() == base_f[v][: i + 1].tobytes(), "%s: будущее меняет прогноз ≤ d*" % v
        a = max(p for p in pos if p <= i)
        j = int(RL.pool_of("CK", None, Ds["x"], a)[np.argmax(Ds["tp"][RL.pool_of("CK", None, Ds["x"], a)])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        assert run(C2, "wp1", W_)["F"].to_numpy()[a: i + 1].tobytes() != base_f["wp1"][a: i + 1].tobytes(), "проверка PIT слепа"
    mut = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a)  # noqa: E731  «закрыто + 1»
    try:
        run(Ds, "wp1", W_, pool=mut)
    except SystemExit:
        return
    raise AssertionError("«закрыто + 1» не отказан")


def a_shift(Ds):
    st = WKD.load(WKD.OUT)
    zs = np.column_stack([st[c] for c in WKD.ZCOLS])
    src = Ds["pos"] - 252
    exp = np.full((len(src), 3), np.nan)
    exp[src >= 0] = zs[src[src >= 0]]
    assert np.array_equal(Ds["Z"]["shift"], exp, equal_nan=True), "P1e: не ровно −252 сессии склада / перенос / заполнение"
    assert np.isnan(Ds["Z"]["shift"][Ds["pos"] < 252]).all() and Ds["masks"]["shift"].sum() == 22
    f1, fe = run(Ds, "wp1")["F"].to_numpy(), run(Ds, "wp1e")
    a = (fe["active"] & ~fe["masked"]).to_numpy()
    assert np.mean(fe["F"].to_numpy()[a] != f1[a]) > 0.5, "P1e совпадает с P1 (контроль без эффекта)"


def a_p1s(Ds, W_=W):
    m = month(Ds, "wp1", 10)
    XT, XR = m["XT"], m["XR"]
    QT, QR = W_.design(XT, XR, "scale")
    sd = np.std(XT[:, 1:] ** 2, axis=0, ddof=1)
    assert QT[:, 4:].tobytes() == (XT[:, 1:] ** 2 / sd).tobytes() and QR[:, 4:].tobytes() == (XR[:, 1:] ** 2 / sd).tobytes(), "sd_T(z̃²), ddof 1, по T"
    assert W_.design(XT, XR * 0.5, "scale")[0].tobytes() == QT.tobytes(), "масштаб P1s зависит от R (будущее)"


def a_syn():
    D = base()
    assert np.array_equal(S.G_Q, G_DECL), "G_Q ≠ объявленной"
    ok, X = ~D["mask"], S.xq(D)
    for seed in (0, 1):
        eps = np.log(S.quadw(D, seed) / D["F0"])
        e = (eps - X @ G_DECL + 0.5 * 0.25)[ok]
        assert abs(e.mean()) < 0.05 and abs(e.std(ddof=1) - 0.5) < 0.04, "шум синтетики"
    g = np.linalg.lstsq(X[ok], np.log(S.quadw(D, 0) / D["F0"])[ok], rcond=None)[0]
    assert np.abs(g[1:] - G_DECL[1:]).max() < 0.1 and abs(g[0] - (G_DECL[0] - 0.125)) < 0.1, "истина не восстанавливается (знак / оракул)"
    D2 = dict(D, rv=D["rv"][::-1].copy())
    assert S.quadw(D2, 0).tobytes() == S.quadw(D, 0).tobytes() and S.quadw(D, 0).tobytes() != D["rv"].tobytes(), "синтетика зависит от реальной RV"


def a_const_form(Ds, W_=W):
    q = lambda df, a: KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a])  # noqa: E731
    d1, de = run(Ds, "wp1", W_), run(Ds, "wp1e", W_)
    a = (d1["active"] & ~d1["masked"] & ~de["masked"]).to_numpy()
    kd = WK.assemble(Ds, "wk1d", WK.walk(Ds, "wk1d"))
    d_form, d_ctrl = 100 * (q(d1, a) / q(kd, a) - 1), 100 * (q(de, a) / q(kd, a) - 1)
    assert d_form < -5.0 and d_ctrl > -0.5, "форма не отличается от уровня / контроль даёт выигрыш (%.2f, %.2f)" % (d_form, d_ctrl)


def scan_src(src: str, name: str) -> list:
    bad = [w for w in ("212582", "EXPLORE", "K_QUAD") if w in src]
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call) and "qlike" in ast.unparse(n.func).lower():
            bad.append("вызов QLIKE")
        if name == "wp_syn" and isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "rv":
            bad.append("чтение rv")
    return bad


def text_ok(text: str) -> bool:
    return "после просмотра" in text and "не независимое подтверждение" in text and "0,212582" in text


def exits(fn, pat: str):
    try:
        fn()
    except SystemExit as e:
        assert re.search(pat, str(e)), "сообщение отказа %r ≠ %r" % (str(e), pat)
        return
    raise AssertionError("нет отказа: " + pat)


def a_run(W_, tmp: Path):
    """`run`: регистрация — первой; повторная запись и ряды проверок отказаны до чтения склада (склад подменён на несуществующий; реальные цели не читаются)."""
    olds = (W_.OUT, W_.REG.require, W_.WKD.OUT)
    W_.OUT = tmp
    (tmp / "W5-P1.parquet").write_bytes(b"x")
    W_.WKD.OUT = tmp / "нет_склада"
    try:
        def stop(*a, **k):
            raise SystemExit("REQ-STOP")
        W_.REG.require = stop
        exits(lambda: W_.run("wp1"), "REQ-STOP")
        W_.REG.require = lambda *a, **k: None
        exits(lambda: W_.run("wp1"), "повторная запись")
        exits(lambda: W_.run("lin"), "не записываются")
    finally:
        W_.OUT, W_.REG.require, W_.WKD.OUT = olds


def mutant_module(tmp: Path, *pairs, name="wp_walk_mut"):
    src = (ROOT / "models_v2/s18/wp_walk.py").read_text()
    for a, b in pairs:
        assert a in src, a
        src = src.replace(a, b, 1)
    f = tmp / (name + ".py")
    f.write_text(src)
    spec = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ───────────── честный код ─────────────
def test_form_p1_is_view_form_and_one_builder():
    a_form(world("quad"))
    a_p1s(world("quad"))


def test_p1_equals_view_computation_bitwise():
    a_view(world("quad"))


def test_fits_equal_independent_solution_p1_p2():
    a_fit_ref(world("quad"))


def test_p2_same_matrix_as_p1_const_sigma_and_shape_known_answer():
    a_p2(world("quad"))
    a_shape_known()


def test_calibration_clip_known_answer_and_solver_refusal():
    a_calibrate()
    a_clip(world("quad"))
    a_solver_refusal()


def test_nesting_and_declared_tolerances():
    a_nest(world("quad"))
    a_gates()


def test_pit_on_battle_walk_all_series():
    a_pit(world("quad"))


def test_p1e_shift_252_no_carry_and_control_differs():
    a_shift(world("quad"))


def test_synthetic_truth_and_no_real_rv():
    a_syn()


def test_form_vs_level_and_control_in_quadratic_world():
    a_const_form(world("quad"))


def test_decomposition_identity_and_sign_in_loss_units():
    Ds, n = world("quad"), len(base()["F0"])
    d1 = run(Ds, "wp1")
    a = (d1["active"] & ~d1["masked"]).to_numpy()
    q = {v: KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]) for v, df in (("p1", d1), ("k1d", WK.assemble(Ds, "wk1d", WK.walk(Ds, "wk1d"))), ("k1a", WK.assemble(Ds, "wk1a", WK.walk(Ds, "wk1a"))))}
    q["s"] = KS.qlike(Ds["rv"][a], Ds["F0"][a])
    assert abs((q["p1"] - q["s"]) - ((q["k1d"] - q["s"]) + (q["p1"] - q["k1d"]))) < 1e-15 and n == 2198
    assert q["p1"] < q["k1a"], "квадратичный мир: Δ(P1 | K1a) должна быть отрицательной"


def test_run_refusals(tmp_path):
    a_run(W, tmp_path)


def test_sources_clean_of_view_number_explore_loss_and_real_rv():
    for nm in ("wp_model", "wp_walk", "wp_syn"):
        assert scan_src((ROOT / "models_v2/s18" / (nm + ".py")).read_text(), nm) == [], nm


def test_registration_text_and_rows():
    reg = json.loads((DOC / "REG.json").read_text())
    ids = [r["id"] for r in reg["rows"]]
    assert ids == ["W5-P1", "W5-P2", "W5-P1s", "W5-P1e"] and all(i.startswith("W5-") for i in ids)
    assert text_ok(reg["note"]) and text_ok((DOC / "CARD.md").read_text())
    roles = [r["role"] for r in reg["rows"]]
    assert roles.count("main") == 1 and all("kind" in r for r in reg["rows"] if r["role"] in ("abl", "ablx", "ctrl")) and reg["rows"][2]["vs"] == ["W5-P1"]


def test_no_candidate_status_after_b8_fail():
    rows = json.loads((DOC / "REG.json").read_text())["rows"]
    assert not any("кандидат на проверку" in r["status"] for r in rows)


def test_registry_has_no_w5_p_rows_before_registration_or_run_refused():
    ids = set(REG._read(REG.TRIALS)["id"])
    if not ids & {"W5-P1", "W5-P2", "W5-P1s", "W5-P1e"}:
        with pytest.raises(SystemExit):
            REG.require("P", "W5-P1")
