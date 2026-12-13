"""UE, Т-А (`due_rule`): известный ответ x, z, β̂ (независимый путь на чистом python), build = независимый путь выпуска, вложения, PIT, series_bad, структура.
Сценарии `chk_*(M)` принимают модуль — те же вызываются на мутантах в `test_s18_due_rule_mut.py`. Только синтетика (seeds 49400…49499)."""
from __future__ import annotations

import ast
import math

import numpy as np
import pandas as pd
import pytest
import s18_due_helpers as H

from models_v2.s18 import due_rule as R
from models_v2.s18 import r_loss as RL

IDS = H.IDS
COLS = ("F", "x", "z", "coef", "s_T", "cap_T", "z_max", "n_pool", "n_train", "active", "refit", "src", "k_d", "den")


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before, "тесты изменили боевые CHECKPOINT / ALL_TRIALS / выходы UE"


def close(a, b, rtol=1e-12):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=0, equal_nan=True)


def beq(a, b):
    a, b = np.ascontiguousarray(a, np.float64), np.ascontiguousarray(b, np.float64)
    assert a.shape == b.shape and np.array_equal(a.view(np.int64)[~np.isnan(a)], b.view(np.int64)[~np.isnan(b)]) and np.array_equal(np.isnan(a), np.isnan(b))


# ---------- x_d ----------
def hand_frame():
    s = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1])
    D = pd.date_range("2020-01-01", periods=11, freq="D")
    d, tp = D[:9].to_numpy("datetime64[ns]"), D[np.arange(9) + 1 + s].to_numpy("datetime64[ns]")
    rv = np.array([1.0, 2.0, 4.0, 6.0, np.nan, 1.5, 9.0, 1.0, 1.0])
    W9 = np.array([1.0, 4.0, 2.0, 1.0, 2.0, 0.5, 3.0, 1.0, 1.0])
    DRe = np.array([0.5, 3.0, 1.0, 3.0, 2.0, 1.5, 2.0, 1.0, 1.0])
    return d, tp, rv, W9, DRe


def chk_x(M):
    d, tp, rv, W9, DRe = hand_frame()
    r = M.xd(d, tp, rv, W9, DRe)
    nan = np.nan
    assert list(r["k"]) == [-1, 0, 1, 2, -1, 3, 4, 5, 6]
    close(r["den"], [nan, 1, 4, 2, nan, 3, 2, 1.5, 3], 0)       # прогнозы пары сессии, не строки i
    close(r["x"], [nan, 0, 0, math.log(2), nan, math.log(2), nan, 0, math.log(3)], 1e-15)
    for seed in (49401, 49402, 49403):
        D = H.world(seed, n=300, p_skip=0.05)
        r, e = M.xd(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"]), H.ref_x(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"])
        assert list(r["k"]) == list(e["k"]) and (e["k"] < 0).sum() > 5
        close(r["den"], e["den"], 0)
        close(r["x"], e["x"], 1e-13)
        close(r["rv_d"], e["rv_d"], 0)
        assert (np.nan_to_num(e["x"]) == 0).sum() > 20 and (np.nan_to_num(e["x"]) > 0).sum() > 20


def test_xd_known_answer_hand_and_random():
    chk_x(R)


def test_xd_refusals():
    d, tp, rv, W9, DRe = hand_frame()
    for bad in (dict(W9=np.where(np.arange(9) == 2, 0.0, W9)), dict(DRe=np.where(np.arange(9) == 3, np.nan, DRe)), dict(W9=W9[:-1])):
        H.must_refuse(lambda: R.xd(d, tp, rv, bad.get("W9", W9), bad.get("DRe", DRe)), str(list(bad)))
    H.must_refuse(lambda: R.xd(d, tp, np.where(np.arange(9) == 0, -1.0, rv), W9, DRe), "RV_d ≤ 0")


# ---------- z ----------
def chk_z(M):
    A = M.zx([0, 1, 2, 3, 4], [0, 2.5, 10])
    s = math.sqrt(2.5)
    assert A["m"] == 2.0 and abs(A["s"] - s) < 1e-15 and abs(A["cap"] - (2 + 4 * s)) < 1e-14 and abs(A["zmax"] - 4 / s) < 1e-15
    close(A["zT"], [v / s for v in range(5)], 1e-14)
    close(A["zR"], [0, 2.5 / s, 4 / s], 1e-14)                  # R выше max_T x → обрезка по диапазону пула; x = 0 → 0 (без центрирования)
    assert A["low_would_bind"] is False
    B = M.zx([0.0] * 19 + [10.0], [10.0, 0.0])                    # выброс: cap = m + 4 s, не всё x
    m, s = 0.5, math.sqrt((19 * 0.25 + 9.5 ** 2) / 19)
    assert abs(B["m"] - m) < 1e-15 and abs(B["cap"] - (m + 4 * s)) < 1e-12 and abs(B["zmax"] - (m + 4 * s) / s) < 1e-12 and B["zT"][-1] < 10 / s
    C = M.zx([1.0, 1.1, 1.0, 1.1, 1.0, 1.1], [0.0, 1.05])         # m − 4 s > 0: нижняя граница была бы действующей, но не применяется
    assert C["low_would_bind"] is True and C["zR"][0] == 0.0 and min(C["zT"]) > 0
    Z = M.zx([0.0] * 5, [0.0, 0.0])
    assert Z["s"] == 0.0 and not any(Z["zT"]) and not any(Z["zR"])
    rng = np.random.default_rng(49410)
    for _ in range(6):
        xT, xR = np.exp(rng.standard_normal(80) * 1.5) * (rng.random(80) < 0.6), np.exp(rng.standard_normal(15) * 2) * (rng.random(15) < 0.7)
        r, e = M.zx(xT, xR), H.ref_zx(list(xT), list(xR))
        close(r["zT"], e["zT"], 1e-12)
        close(r["zR"], e["zR"], 1e-12)
        assert abs(r["m"] - e["m"]) < 1e-13 and abs(r["s"] - e["s"]) < 1e-13 and r["low_would_bind"] == e["low"]
        assert min(r["zT"]) >= 0 and (np.asarray(r["zR"])[xR == 0] == 0).all()


def test_zx_known_answer_no_centering_upper_clip_pool_range():
    chk_z(R)


def test_zx_refusals():
    H.must_refuse(lambda: R.zx([1.0], [1.0]), "пул < 2")
    H.must_refuse(lambda: R.zx([1.0, np.nan], [1.0]), "x не конечен")


# ---------- β̂, ĉ ----------
def chk_fit(M):
    rng = np.random.default_rng(49411)
    for slope, noise in ((0.6, 0.3), (1.2, 0.5), (0.1, 0.4)):
        z = np.abs(rng.standard_normal(300)) * (rng.random(300) < 0.7)
        U = np.exp(slope * z + noise * rng.standard_normal(300))
        b, g = M.fit_beta(z, U), H.grad(M.fit_beta(z, U), list(z), list(U))
        assert b > 0 and abs(g) < 5e-12 and abs(b - H.ref_beta(list(z), list(U))) < 1e-9     # KKT (β̂ > 0): f′ = 0
    z = np.abs(rng.standard_normal(300))
    for slope in (-0.5, -2.0):                                     # U убывает с z → b̂ < 0 → β̂ = 0 ровно
        U = np.exp(slope * z + 0.2 * rng.standard_normal(300))
        assert M.fit_beta(z, U) == 0.0 and H.grad(0.0, list(z), list(U)) >= 0
    for lvl in (0.3, 1.0):
        U = np.exp(lvl + 0.3 * rng.standard_normal(300))
        c = M.fit_c(U)
        assert abs(H.grad(c, [1.0] * 300, list(U))) < 5e-12 and abs(c - H.ref_beta([1.0] * 300, list(U))) < 1e-9 and c > 0
    for lvl in (-0.3, -1.0):                                       # ĉ < 0 → 0
        U = np.exp(lvl + 0.1 * rng.standard_normal(300))
        assert M.fit_c(U) == 0.0 and H.grad(0.0, [1.0] * 300, list(U)) >= 0
    assert M.fit_c(np.ones(50)) == 0.0                              # U ≡ 1: f′(0) = 0
    c = M.fit_c(np.full(40, 2.0))                                   # λ_L = 0,25: f′(c) = 1 − 2e^{−c} + 0,5c = 0 — точка единственная
    assert abs(1 - 2 * math.exp(-c) + 0.5 * c) < 1e-11 and 0.4 < c < 0.6


def test_fit_kkt_own_derivative_and_nonnegative():
    chk_fit(R)


def test_fit_analytic_lambda_constant():
    assert R.LAM_L == 0.25 and R.ZCLIP == 4.0


# ---------- build ----------
def compare(fr, ref, D):
    """Ряды = независимый путь выпуска (CARD разд. 2–4); где src = RG — F побитно RG."""
    o, X = ref["o"], ref["x"]
    srcx = np.where(ref["upx"], "UE", "RG")
    src = {"UE-x": srcx, "UE-c": np.where(ref["upc"], "UE", "RG"), "UE-k": np.where(ref["upx"], np.where(ref["cap"], "cap", "UE"), "RG")}
    for i in IDS:
        f = fr[i]
        assert list(f.columns) == list(R.COLS)
        close(f["F"], ref["F"][i], 1e-9)
        assert list(f["src"]) == list(src[i]), i
        rg = f["src"].to_numpy(object) == "RG"
        beq(f["F"].to_numpy()[rg], D["RG"][rg])
        close(f["coef"], o["c"] if i == "UE-c" else o["beta"], 1e-9)
        for c, k in (("z", "z"), ("s_T", "s_T"), ("cap_T", "cap_T"), ("z_max", "z_max")):
            close(f[c], o[k], 1e-9)
        for c in ("n_pool", "n_train", "active"):
            assert list(f[c]) == list(o[c]), (i, c)
        assert (f["refit"].to_numpy("datetime64[ns]") == o["refit"]).all()
        close(f["x"], X["x"], 1e-13)
        close(f["den"], X["den"], 0)
        assert list(f["k_d"]) == list(X["k"])
        assert (f["d"].to_numpy("datetime64[ns]") == D["d"]).all() and (f["t_plus"].to_numpy("datetime64[ns]") == D["tp"]).all()
        beq(f["rv"], D["rv"])
        beq(f["W9"], D["W9"])
        beq(f["DRe"], D["DRe"])
        beq(f["RG"], D["RG"])


def chk_build(M):
    for seed, beta0, zero in ((49420, 0.4, False), (49421, -0.4, False), (49422, 0.0, True)):
        D = H.world(seed, beta0=beta0, zero_x=zero)
        ref, fr = H.ref_build(*H.args(D)), M.build(*H.args(D))
        compare(fr, ref, D)
        if seed == 49420:
            assert ref["upx"].sum() > 150 and ref["cap"].sum() > 30 and ref["upc"].sum() > 150 and (ref["x"]["k"] < 0).sum() > 20     # сценарий не пустой
            assert not fr["UE-x"]["active"].to_numpy()[:630].any() and (fr["UE-x"]["src"].to_numpy()[:630] == "RG").all()


def chk_boundary(M):
    """Пул ровно 630 → активен; 629 → нет (p_skip = 0: n_pool месяца с индексом a равен a)."""
    for a_start, active in ((630, True), (629, False)):
        st = str(pd.Timestamp("2011-10-01") - pd.Timedelta(days=a_start))
        D = H.world(49423, n=700, p_skip=0.0, start=st)
        fr, ref = M.build(*H.args(D)), H.ref_build(*H.args(D))
        f = fr["UE-x"]
        assert f["n_pool"].to_numpy()[a_start] == a_start and bool(f["active"].to_numpy()[a_start]) is active
        assert list(f["active"]) == list(ref["o"]["active"])


def test_build_equals_independent_path_three_worlds():
    chk_build(R)


def test_build_pool_threshold_630_boundary():
    chk_boundary(R)


# ---------- вложения и инварианты ----------
def chk_nest(M):
    D = H.world(49424)
    A = H.args(D)
    base = M.build(*A)
    assert (base["UE-x"]["src"] == "UE").sum() > 150
    def same_rg(f, ids=IDS):
        for i in ids:
            beq(f[i]["F"], D["RG"])
            assert (f[i]["src"] == "RG").all(), i
    same_rg(M.build(*A, beta_of=lambda z, u, a: 0.0), ("UE-x", "UE-k"))        # β̂ = 0 → ветка-копия (src RG), не RG·e⁰
    same_rg(M.build(*A, c_of=lambda u, a: 0.0), ("UE-c",))
    same_rg(M.build(*A, pool=lambda a: np.array([], int)))
    Dn = H.world(49421, beta0=-0.4)                                           # естественный β̂ = 0 и ĉ = 0
    fn = M.build(*H.args(Dn))
    for i in IDS:
        beq(fn[i]["F"], Dn["RG"])
        assert (fn[i]["src"] == "RG").all() and fn[i]["active"].any()
    Dz = H.world(49422, beta0=0.0, zero_x=True)                              # x ≡ 0
    fz = M.build(*H.args(Dz))
    assert (np.nan_to_num(fz["UE-x"]["x"].to_numpy()) == 0).all()
    for i in ("UE-x", "UE-k"):
        beq(fz[i]["F"], Dz["RG"])
        assert (fz[i]["src"] == "RG").all()


def chk_invariants(M):
    D = H.world(49425)
    fr = M.build(*H.args(D))
    x, c, k = fr["UE-x"], fr["UE-c"], fr["UE-k"]
    cmax = np.maximum(D["W9"], D["DRe"])
    up = (x["src"] == "UE").to_numpy()
    assert up.sum() > 100
    beq(k["F"].to_numpy()[~up], D["RG"][~up])
    beq(k["F"].to_numpy()[up], np.minimum(x["F"].to_numpy()[up], cmax[up]))
    assert (k["F"] <= x["F"]).all() and (x["F"] >= D["RG"]).all() and (c["F"] >= D["RG"]).all()
    assert ((k["src"] == "cap").to_numpy() == (up & (x["F"].to_numpy() > cmax))).all() and (k["src"] == "cap").sum() > 20
    for col in ("z", "coef", "s_T", "cap_T", "z_max", "n_pool", "n_train", "active", "refit"):
        pd.testing.assert_series_equal(x[col], k[col])                      # β̂ не переоценивается
    nox = ~np.isfinite(c["x"].to_numpy())
    assert nox.sum() > 20 and (c["src"].to_numpy()[nox] == "RG").all() and (x["src"].to_numpy()[nox] == "RG").all()
    assert (c["src"].to_numpy()[~c["active"].to_numpy()] == "RG").all()


def test_nest_beta_zero_x_zero_empty_pool_c_zero_bitwise_rg():
    chk_nest(R)


def test_invariants_uek_min_cap_uec_no_x_no_inactive():
    chk_invariants(R)


# ---------- PIT ----------
def chk_pit(M):
    D = H.world(49426)
    A = H.args(D)
    base = M.build(*A)
    ds = D["d"][1000]
    fut = D["d"] > ds
    Dc = {k: v.copy() for k, v in D.items()}
    Dc["rv"][D["tp"] > ds] *= 1.7                                           # RV с t⁺ > d*
    for k in ("W9", "DRe", "RG"):
        Dc[k][fut] *= 1.3                                                   # прогнозы строк d > d* (копии RG остаются копиями)
    cor = M.build(*H.args(Dc))
    past = D["d"] <= ds
    for i in IDS:
        for col in COLS:
            a, b = base[i][col].to_numpy()[past], cor[i][col].to_numpy()[past]
            assert (a == b).all() or (a.dtype.kind == "f" and np.array_equal(a, b, equal_nan=True)), (i, col)
    assert not np.array_equal(base["UE-x"]["F"].to_numpy()[fut], cor["UE-x"]["F"].to_numpy()[fut])   # порча не пуста
    i0 = 1000
    k0 = int(base["UE-x"]["k_d"].iloc[i0])
    assert k0 >= 0
    D2 = {k: v.copy() for k, v in D.items()}
    D2["rv"][k0] *= 3.0                                                     # RV_{d*} — RV пары с t⁺ = d*
    c2 = M.build(*H.args(D2))
    assert c2["UE-x"]["x"].iloc[i0] != base["UE-x"]["x"].iloc[i0]
    for i in IDS:
        for col in COLS:
            a, b = base[i][col].to_numpy()[:i0], c2[i][col].to_numpy()[:i0]
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), (i, col)
    x = M.xd(*A[:5])["x"]
    xdf = pd.DataFrame({"d": D["d"], "t_plus": D["tp"]})
    H.must_refuse(lambda: M.walk(xdf, D["tp"], x, D["rv"] / D["RG"], pool=lambda a: np.arange(0, a + 1)), "пул с t⁺ > D")
    H.must_refuse(lambda: M.walk(xdf, D["tp"], x, D["rv"] / D["RG"], pool=lambda a: RL.pool_of("CK", None, xdf, min(a + 1, len(x) - 1))), "закрыто + 1")


def test_pit_future_corruption_does_not_change_past_and_pool_guard():
    chk_pit(R)


# ---------- series_bad, real_bad, структура ----------
def chk_series(M):
    D = H.world(49427)
    fr = M.build(*H.args(D))
    ref = dict(d=D["d"], tp=D["tp"], rv=D["rv"], W9=D["W9"], DRe=D["DRe"], RG=D["RG"])
    assert M.series_bad(fr, ref) == []
    up = np.flatnonzero((fr["UE-x"]["src"] == "UE").to_numpy())
    cap = np.flatnonzero((fr["UE-k"]["src"] == "cap").to_numpy())
    rgrow = int(np.flatnonzero((fr["UE-x"]["src"] == "RG").to_numpy())[100])

    def t(fn):
        f = {i: fr[i].copy() for i in IDS}
        fn(f)
        return M.series_bad(f, ref)
    def put(i, col, row, v):
        return lambda f: f[i].__setitem__(col, f[i][col].where(np.arange(len(f[i])) != row, v))
    tamp = {"ulp": put("UE-x", "F", up[3], np.nextafter(fr["UE-x"]["F"].iloc[up[3]], 99.0)), "rg_row": put("UE-x", "F", rgrow, fr["UE-x"]["F"].iloc[rgrow] * (1 + 1e-9)),
            "src_flip": put("UE-c", "src", up[2], "RG"), "rv": put("UE-k", "rv", 5, fr["UE-k"]["rv"].iloc[5] * (1 + 1e-9)), "x": put("UE-c", "x", 300, 5.0),
            "uek_nocap": put("UE-k", "F", cap[1], fr["UE-x"]["F"].iloc[cap[1]]), "coef": put("UE-k", "coef", up[4], fr["UE-k"]["coef"].iloc[up[4]] * 1.01),
            "den": put("UE-x", "den", 700, 9.0)}
    for name, fn in tamp.items():
        assert t(fn), "series_bad не поймал: " + name
    assert t(lambda f: f.__setitem__("UE-x", f["UE-x"][list(reversed(R.COLS))]))
    assert t(lambda f: f.pop("UE-k"))
    assert M.real_bad(fr)


def test_series_bad_catches_tampering_and_real_bad_flags_synthetic():
    chk_series(R)


def test_structure_imports_main_guard_size():
    for mod in ("due_rule", "due_reg"):
        src = (H.S18 / (mod + ".py")).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert len(src.splitlines()) <= 500 and 'if __name__ == "__main__":' in src
        top = [(getattr(n, "module", "") or "") + "." + a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
        for bad in ("due_syn", "due_eval", "due_doc", "dre_dx", "dre_orc", "drg_syn", "drg_eval", "wdr_walk", "wk_syn"):
            assert not any(bad in x for x in top), (mod, bad)
    assert R.main([]) == 2 and R.main(["--x"]) == 2 and R.main(["--run", "--check"]) == 2
    from models_v2.s18 import due_reg as REG
    assert REG.main([]) == 2 and REG.main(["--x"]) == 2 and REG.main(["--dry-run", "--write"]) == 2
