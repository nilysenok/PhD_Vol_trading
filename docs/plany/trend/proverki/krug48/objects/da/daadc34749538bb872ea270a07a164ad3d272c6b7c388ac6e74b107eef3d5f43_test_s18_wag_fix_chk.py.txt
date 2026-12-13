"""W12-AG `wag-pos-fix-1`, тестировщик: проверки условий владельца (1)–(4) на модуле `w` (честном или мутанте); бросают AssertionError. Тестов в файле нет.
(1) причинность: `chk_pit`, `chk_level_pit`; (2) неподвижная точка: `chk_fixed`; (3) ряды, даты, один Y: `chk_level_eq`, `chk_nest`, `chk_series`; (4) ḡ на конечном F: `chk_q`, `chk_gonly`."""
import numpy as np
import pandas as pd

import test_s18_wag_fix_common as H


def d_tp():
    Fr = H.frame0()
    return np.asarray(Fr["d"]), Fr["tp"]


def chk_pit(w, idx: int = 1000, how: str = "x7") -> None:
    """Порча Z пар t⁺ > D (×7 или перестановка) не меняет F*, π*, β* дней ≤ D и Y пар t⁺ ≤ D побитно; на хвосте после D F меняется (порча дошла до слоёв)."""
    d, tp = d_tp()
    c, z = H.c_star_ind(), w.z_of(H.SEED)
    D = d[idx]
    m, late = d <= D, tp > D
    z2 = z.copy()
    z2[late] = z2[late] * 7.0 if how == "x7" else np.random.default_rng(H.SEED2).permutation(z2[late])
    ref = H.honest_gen() if w is H.real() else w.generate(c, z)
    g = w.generate(c, z2)
    for k in ("F", "pi", "beta"):
        assert np.array_equal(g[k][m], ref[k][m]), "будущие Z меняют %s дней ≤ D" % k
    assert np.array_equal(g["Y"][tp <= D], ref["Y"][tp <= D]), "Y пар t⁺ ≤ D изменён"
    tail = d > D + np.timedelta64(400, "D")
    assert not np.array_equal(g["F"][tail], ref["F"][tail]), "порча не дошла до хвоста — проверка слепа"


def chk_level_pit(w, a_ix: int = 1500) -> None:
    """Уровень мира F⁰_w, π⁰_w, β⁰_w и тензоры lnF0, pi0 на d ≤ D не зависят от Y пар t⁺ > D (`frame_w`)."""
    d, tp = d_tp()
    Y = H.honest_gen()["Y"]
    D = d[a_ix]
    m, late = d <= D, tp > np.datetime64(D)
    Y2 = Y.copy()
    Y2[late] *= np.random.default_rng(H.SEED2).uniform(0.2, 5.0, int(late.sum()))
    A, B = w.frame_w(Y), w.frame_w(Y2)
    for k in ("F0", "pi0", "beta0"):
        assert np.array_equal(A[k][m], B[k][m]), "уровень мира: %s зависит от будущих Y" % k
    assert np.array_equal(A["T"]["lnF0"].numpy()[m], B["T"]["lnF0"].numpy()[m])
    assert np.array_equal(A["T"]["pi0"].numpy()[m], B["T"]["pi0"].numpy()[m])
    assert not np.array_equal(A["F0"][~m][-300:], B["F0"][~m][-300:]), "порча не дошла до уровня после D — проверка слепа"


def chk_fixed(w) -> None:
    c = H.c_star_ind()
    g = w.generate(c, w.z_of(H.SEED))
    assert g["iters"] <= 400 and np.isfinite(g["F"]).all() and (g["F"] > 0).all()
    assert np.array_equal(g["Y"], g["F"] * g["z"])
    assert np.array_equal(H.lay_ind(g["Y"], c)["F"].to_numpy(float), g["F"]), "𝓛(Y, C*).F ≠ F*"


def chk_level_eq(w) -> None:
    """Кадр мира: F⁰_w, π⁰_w ≡ 𝓛(Y, C_R) побитно (numpy и тензоры) на синтетическом Y."""
    Y = H.honest_gen()["Y"]
    L = H.lay_ind(Y, H.frame0()["CR"])
    Fw = w.frame_w(Y)
    assert np.array_equal(Fw["F0"], L["F"].to_numpy(float)) and np.array_equal(Fw["pi0"], L["pi"].to_numpy(float))
    assert np.array_equal(Fw["T"]["lnF0"].numpy(), np.log(L["F"].to_numpy(float)))
    assert np.array_equal(Fw["T"]["pi0"].numpy(), L["pi"].to_numpy(float))


def chk_nest(w) -> None:
    """На реальной RV кадр мира ≡ S-RCK (F, π, lnF0, pi0) побитно — обёртка тождественна вне синтетики."""
    from models_v2.s18 import wag_walk as W
    rck = pd.read_parquet(W.RCK, columns=["F", "pi"])
    Fw = w.frame_w(W.real_rv())
    assert np.array_equal(Fw["F0"], rck["F"].to_numpy(float)) and np.array_equal(Fw["pi0"], rck["pi"].to_numpy(float))
    assert np.array_equal(Fw["T"]["lnF0"].numpy(), np.log(rck["F"].to_numpy(float)))
    assert np.array_equal(Fw["T"]["pi0"].numpy(), rck["pi"].to_numpy(float))


def chk_series(w, rep) -> None:
    """Ряды оценки = независимый 𝓛 побитно (один Y, один код слоёв), одни активные даты ≥ 2020-08-03."""
    s, df, gen = w.series(rep), rep["dfs"]["ag1"], rep["gen"]
    Y, cr = gen["Y"], H.frame0()["CR"]
    assert np.array_equal(s["Y"], Y) and np.array_equal(df["rv"].to_numpy(float), Y)
    a = np.asarray(H.frame0()["d"] >= H.ACT0)
    assert np.array_equal(s["act"], a) and int(a.sum()) == 1549 and np.array_equal(df["active"].to_numpy(bool), a)
    assert np.array_equal(s["F_e"], H.lay_ind(Y, cr)["F"].to_numpy(float)), "база F_e ≠ 𝓛(Y, C_R)"
    assert np.array_equal(s["F_AG"], H.lay_ind(Y, cr * np.exp(df["dH"].to_numpy(float)))["F"].to_numpy(float)), "выпуск F_AG ≠ 𝓛(Y, C_R·e^ΔH)"
    assert np.array_equal(s["F_star"], H.lay_ind(Y, H.c_star_ind())["F"].to_numpy(float)), "оракул F* ≠ 𝓛(Y, C*)"
    assert not np.array_equal(s["F_AG"], s["F_fr"]), "F_AG совпал с F_fr — различимость потеряна"


def chk_q(w, rep) -> None:
    """QLIKE и ḡ повтора — на конечном F (после слоёв) на активных датах, независимый пересчёт."""
    Y, cr, a = rep["gen"]["Y"], H.frame0()["CR"], np.asarray(H.frame0()["d"] >= H.ACT0)
    dh = rep["dfs"]["ag1"]["dH"].to_numpy(float)
    ind = {"F_e": H.lay_ind(Y, cr)["F"].to_numpy(float), "F_AG": H.lay_ind(Y, cr * np.exp(dh))["F"].to_numpy(float), "F_star": H.lay_ind(Y, H.c_star_ind())["F"].to_numpy(float)}
    q = w.q_rep(rep)
    for k, f in ind.items():
        assert abs(q["q"][k] - H.qlike_ind(Y[a], f[a])) <= 1e-12, "QLIKE %s" % k
    g_ind = H.qlike_ind(Y[a], ind["F_e"][a]) - H.qlike_ind(Y[a], ind["F_star"][a])
    assert abs(w.g_rep(q) - g_ind) <= 1e-12 and g_ind > 0, "ḡ не на конечном F"
    fr = rep["dfs"]["ag1"]["F_fr"].to_numpy(float)
    assert abs(q["q"]["F_fr"] - H.qlike_ind(Y[a], fr[a])) <= 1e-12


def chk_gonly(w) -> None:
    """Настроечный путь `g_only` (генерация + база, без прохода) = независимые q(F_e), q(F*) на конечном F."""
    Y, F, cr = H.honest_gen()["Y"], H.honest_gen()["F"], H.frame0()["CR"]
    a = np.asarray(H.frame0()["d"] >= H.ACT0)
    go = w.g_only("pos", H.SEED)
    qe = H.qlike_ind(Y[a], H.lay_ind(Y, cr)["F"].to_numpy(float)[a])
    qs = H.qlike_ind(Y[a], H.lay_ind(Y, H.c_star_ind())["F"].to_numpy(float)[a])
    assert abs(go["q"]["F_e"] - qe) <= 1e-12 and abs(go["q"]["F_star"] - qs) <= 1e-12, "g_only: не на конечном F"
    assert abs(w.g_rep(go) - (qe - qs)) <= 1e-12
    assert np.array_equal(F, H.lay_ind(Y, H.c_star_ind())["F"].to_numpy(float))
