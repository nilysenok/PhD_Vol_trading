"""W15-HW, помесячный проход (`whw_walk`): вложение в W9 побитно, свойство уровня (mean_T A = 1 после обрезки, применённый множитель), PIT («закрыто + 1», нормировка, s),
матрица зависимости рядов от целей, леммы 1–2, части выпуска Fl + Fs = F, маска, выравнивание входа φ по сессии d. Мутанты HW-W* — копии `whw_walk` (и привязки `HM`, `M`) в tmp.
Только синтетика над W9; seeds 85400…85406."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest
import s18_whw_helpers as H

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import wk_model as WKM

VARS = ("hw1", "hwd", "hwp")
TGT = {"hw1": {"yl", "ys"}, "hwd": {"y"}, "hwp": {"ylp", "ysp"}}        # объявлено в CARD / REG.json, не из кода


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def a_nest(S):
    Ds = H.world("eff")
    W = Ds["F0"]
    for v in VARS:
        p0, d0 = H.run(S, Ds, v, pool=lambda a: np.zeros(0, int))
        assert d0["F"].to_numpy().tobytes() == W.tobytes(), v                       # пустой пул ⇒ F = W9 побитно
        p1, d1 = H.run(S, Ds, v, slopes=False)
        assert d1["F"].to_numpy().tobytes() == W.tobytes(), v                       # нулевые наклоны (нейтральная точка) ⇒ F = W9 побитно
        p2, d2 = H.run(S, Ds, v)
        assert not S.sum_bad(d2) and np.isfinite(d2["F"]).all() and (d2["F"] > 0).all()
        assert d2["F"].to_numpy().tobytes() != W.tobytes()                          # проверка не тавтологична: поправка действует
    assert float(np.abs(H.run(S, Ds, "hw1")[1]["lnA"] - H.run(S, Ds, "hwd")[1]["lnA"]).max()) > 1e-3     # HW1 ≠ HWd в мире с эффектом


def a_active(S):
    p = S.walk(H.world("null"), "hw1")
    act = [r for _, _, r in p if r["active"]]
    assert len(act) == 75 and all(r["n"] >= 630 for r in act) and all(r["n"] < 630 for _, _, r in p if not r["active"])
    first = next(a for a, _, r in p if r["active"])
    assert str(np.datetime64(H.D()["d"][first], "D")) == "2020-08-03"


def a_level(S):
    """Применённый множитель: ln A_R = clip(L_R; min_T, max_T) − ln mean_T e^{L_T} (независимый расчёт); mean_T e^{L_T − m} = 1; обрезанных строк T нет."""
    for wn in ("null", "eff"):
        Ds = H.world(wn)
        for v in VARS:
            parts = S.walk(Ds, v)
            assert not S.prop_bad(parts)
            for _, _, r in parts:
                if not r["active"] or not len(r["mo"]["LR"]):
                    continue
                LT, LR, m = r["mo"]["LT"], r["mo"]["LR"], r["mo"]["m"]
                ref = np.clip(LR, LT.min(), LT.max()) - np.log(np.mean(np.exp(LT)))
                assert np.allclose(r["mo"]["lnR"], ref, rtol=0, atol=1e-12), (wn, v)
                assert abs(float(np.mean(np.exp(LT - m))) - 1.0) <= 1e-12 and abs(m - np.log(np.mean(np.exp(LT)))) <= 1e-12


def a_deps(S):
    """Ряд зависит от целей ровно из своего списка; строки маски в обучение не входят; F в маске = W9 копией."""
    Ds = H.world("eff")
    base = {v: H.run(S, Ds, v)[1]["F"].to_numpy() for v in VARS}
    rng = np.random.default_rng(85406)
    for fld in ("yl", "ys", "y", "ylp", "ysp"):
        Y = {k: x.copy() for k, x in Ds["Y"].items()}
        Y[fld] = Y[fld] * np.exp(rng.normal(0, 0.5, len(Y[fld])))
        C = dict(Ds, Y=Y)
        for v in VARS:
            ch = H.run(S, C, v)[1]["F"].to_numpy().tobytes() != base[v].tobytes()
            assert ch == (fld in TGT[v]), (fld, v, ch)
    mk = Ds["mask"]
    Y = {k: x.copy() for k, x in Ds["Y"].items()}
    for k in Y:
        Y[k][mk] *= 40.0
    for v in VARS:
        df = H.run(S, dict(Ds, Y=Y), v)[1]
        assert df["F"].to_numpy().tobytes() == base[v].tobytes(), v                  # строка маски не входит в T
        assert df["F"].to_numpy()[mk].tobytes() == Ds["F0"][mk].tobytes()            # в маске F = W9 копией
    C = dict(Ds, Z=Ds["Z"] + 0.05)
    assert all(H.run(S, C, v)[1]["F"].to_numpy().tobytes() != base[v].tobytes() for v in VARS)   # проверка не слепа к входу φ


def a_pit(S):
    Ds = H.world("eff", H.SEEDS["pit"])
    base = {v: H.run(S, Ds, v)[1] for v in VARS}
    cols = ["F", "lnA", "s", "m", "n_pool", "n_train"] + ["p%d" % i for i in range(4)]
    pos, rng = YA.month_starts(H.D()["x"]["d"]), np.random.default_rng(H.SEEDS["pit"])
    ac = H.acts()
    for i in (ac[10] + 5, ac[40] + 3, ac[70] + 9):
        ds = H.D()["d"][i]
        a = max(p for p in pos if p <= i)
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C = dict(Ds, Y={k: x.copy() for k, x in Ds["Y"].items()}, F0=Ds["F0"].copy(), Z=Ds["Z"].copy())
        for k in C["Y"]:
            C["Y"][k][ft] *= np.exp(rng.normal(0, 1.5, int(ft.sum())))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, int(fd.sum())))
        C["Z"][fd] += rng.normal(0, 0.2, C["Z"][fd].shape)
        for v in VARS:
            df = H.run(S, C, v)[1]
            for c in cols:
                assert _eq(df[c].to_numpy()[: i + 1], base[v][c].to_numpy()[: i + 1]), (v, c, i)
        P = RL.pool_of("CK", None, H.D()["x"], a)
        j = int(P[np.argmax(H.D()["tp"][P])])
        for v, fld in (("hw1", "yl"), ("hw1", "ys"), ("hwd", "y"), ("hwp", "ylp"), ("hwp", "ysp")):
            for row, must in ((a, False), (j, True)):        # пара дня D (t⁺ > D) не влияет; последняя пара пула — влияет (проверка не слепа)
                Y = {k: x.copy() for k, x in Ds["Y"].items()}
                Y[fld][row] *= 50.0
                ch = H.run(S, dict(Ds, Y=Y), v)[1]["F"].to_numpy()[a: i + 1].tobytes() != base[v]["F"].to_numpy()[a: i + 1].tobytes()
                assert ch == must, (v, fld, "пара пула" if must else "пара дня D («закрыто + 1»)", i)


def a_guard(S):
    Ds = H.world("null")
    a = H.acts()[5]
    assert H.caught(S.walk, Ds, "hw1", lambda x: np.append(RL.pool_of("CK", None, Ds["x"], x), a))      # пара с t⁺ > D в пуле — отказ


def a_lemmas(S):
    Ds = H.world("eff", H.SEEDS["lemma"])
    for v in ("hw1", "hwp"):
        d1 = float(np.abs(H.run(S, Ds, v)[1]["lnA"] - H.run(S, Ds, v, s_fix=0.3)[1]["lnA"]).max())
        assert d1 <= 1e-10, ("лемма 1 (s сокращается)", v, d1)
    y = Ds["Y"]["y"]
    Dp = dict(Ds, Y=dict(Ds["Y"], yl=0.37 * y, ys=0.63 * y))
    d2 = float(np.abs(H.run(S, Dp, "hw1")[1]["lnA"] - H.run(S, Dp, "hwd")[1]["lnA"]).max())
    assert d2 <= 1e-9, ("лемма 2 (пропорциональные цели ⇒ HW1 = HWd)", d2)


def a_share(S):
    """Столбец s = Σ_T Y_L / (Σ_T Y_L + Σ_T Y_S) на T (независимый расчёт на одном месяце)."""
    Ds = H.world("eff")
    parts = S.walk(Ds, "hw1")
    a, _, r = next(p for p in parts if p[2]["active"] and p[0] == H.acts()[7])
    P = RL.pool_of("CK", None, Ds["x"], a)
    T = P[~Ds["mask"][P]]
    s = Ds["Y"]["yl"][T].sum() / (Ds["Y"]["yl"][T].sum() + Ds["Y"]["ys"][T].sum())
    assert abs(r["s"] - s) <= 1e-15 and r["nT"] == len(T)


def _ref_grad(b, X, y, base, lam=0.25):
    h = X @ b
    g = X.T @ (1.0 - y * np.exp(-h) / base) / len(y)
    g[1:] += 2.0 * lam * b[1:]
    return g


def a_params(S):
    """Столбцы p0…p3 = коэффициенты частей, стационарные по независимому градиенту: часть k — цель Y_k, база s_k·W9, X = [1, z̃_φ] (z̃ по T, ddof 1, обрезка ±ZCLIP)."""
    Ds = H.world("eff")
    parts = S.walk(Ds, "hw1")
    for a0 in (H.acts()[7], H.acts()[50]):
        a, b, r = next(p for p in parts if p[0] == a0)
        P = RL.pool_of("CK", None, Ds["x"], a)
        T = P[~Ds["mask"][P]]
        zt, zr = Ds["Z"][T, 0], Ds["Z"][np.arange(a, b)[~Ds["mask"][a:b]], 0]
        mu, sd = zt.mean(), zt.std(ddof=1)
        X = np.column_stack([np.ones(len(T)), np.clip((zt - mu) / sd, -WKM.ZCLIP, WKM.ZCLIP)])
        s = Ds["Y"]["yl"][T].sum() / (Ds["Y"]["yl"][T].sum() + Ds["Y"]["ys"][T].sum())
        for k, (fld, sk) in enumerate((("yl", s), ("ys", 1.0 - s))):
            bk = r["p"][2 * k: 2 * k + 2]
            assert np.max(np.abs(_ref_grad(bk, X, Ds["Y"][fld][T], sk * Ds["F0"][T]))) <= 1e-9, (a0, fld)
        assert len(zr) == len(r["mo"]["LR"])


def a_parts(S):
    Ds = H.world("eff")
    df = H.run(S, Ds, "hw1")[1]
    ok = np.isfinite(df["Fl"].to_numpy()) & (df["active"] & ~df["masked"]).to_numpy()
    assert (np.abs(df["Fl"] + df["Fs"] - df["F"])[ok] <= 1e-12 * df["F"][ok]).all() and not S.sum_bad(df)
    share = (df["Fl"] / df["F"]).to_numpy()[ok]
    assert float(np.corrcoef(share, Ds["Z"][ok.nonzero()[0], 0])[0, 1]) > 0.3          # мир EFF: g_L = +β z ⇒ доля F_L растёт с φ (метки частей не перепутаны)
    bad = df.copy()
    bad.loc[bad.index[ok][3], "Fs"] *= 1.01
    assert S.sum_bad(bad)                                                              # детектор суммы не слеп


def a_frame(S):
    """Реальный вход φ_d (на d) и цели (на t⁺) склада — выравнивание строк (без подгонки): читаются только поля склада."""
    F = S.frame(targets=True, store=H.WD.SCR_STORE)
    st = H.WD.load(H.WD.SCR_STORE).set_index("date")
    pd_, pt = st.index.get_indexer(pd.DatetimeIndex(F["d"])), st.index.get_indexer(pd.DatetimeIndex(F["tp"]))
    assert F["Z"].tobytes() == st[["phi"]].to_numpy(float)[pd_].tobytes()
    for k, c in (("yl", "el"), ("ys", "es"), ("y", "rv"), ("ylp", "elp"), ("ysp", "esp")):
        assert F["Y"][k].tobytes() == st[c].to_numpy(float)[pt].tobytes(), k
    assert (F["tp"] > F["d"]).all()
    assert F["Z"].tobytes() != st[["phi"]].to_numpy(float)[pt].tobytes()              # вход не со строки t⁺ (проверка не слепа)


CHECKS = (a_nest, a_active, a_level, a_deps, a_pit, a_guard, a_lemmas, a_share, a_params, a_parts)
POOL = '    pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))'
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
FIN2 = "    lnR, m, nclip = HM.final(LT, LR)"
FRZ = '    Z = st[["phi"]].to_numpy(float)[pd_]'
MUTS = {
    "HW-W1_zakryto_plus_1_i_storozh_snyat": ([(POOL, '    pool = pool or (lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a))'), (GUARD, "if False:")], (a_pit,)),
    "HW-W2_storozh_snyat": ([(GUARD, "if False:")], (a_guard,)),
    "HW-W3_k_T_primenyon": ([(FIN2, FIN2 + "\n    lnR = lnR + 0.01")], (a_level,)),
    "HW-W4_bez_normirovki": ([(FIN2, FIN2 + "\n    lnR = lnR + m")], (a_level,)),
    "HW-W5_nejtralnaya_tochka_ne_W9": ([("slopes=slopes) for k, y in zip(sh, ys)]", "slopes=True) for k, y in zip(sh, ys)]")], (a_nest,)),
    "HW-W6_dolya_s_vlyaet_na_vypusk": ([("HM.fit(XT, y, k * W9T,", "HM.fit(XT, y, W9T,")], (a_lemmas,)),
    "HW-W7_s_po_vsej_vyborke": ([('s = float(ys[0].sum() / (ys[0].sum() + ys[1].sum())) if s_fix is None else float(s_fix)',
                                  's = float(D["Y"]["yl"].sum() / (D["Y"]["yl"].sum() + D["Y"]["ys"].sum())) if s_fix is None else float(s_fix)')], (a_pit, a_share)),
    "HW-W8_chasti_pereputany": ([("            Fl[Rk] = fs[0]\n            Fs[Rk] = fs[1] if len(fs) > 1 else 0.0", "            Fs[Rk] = fs[0]\n            Fl[Rk] = fs[1] if len(fs) > 1 else 0.0")], (a_parts,)),
    "HW-W9_Fs_otbroshena": ([("            Fs[Rk] = fs[1] if len(fs) > 1 else 0.0", "            Fs[Rk] = 0.0")], (a_parts,)),
    "HW-W10_hwp_na_neperestavlennyh": ([('"hwp": dict(id="W15-HWp", tgt=("ylp", "ysp"))', '"hwp": dict(id="W15-HWp", tgt=("yl", "ys"))')], (a_deps,)),
    "HW-W11_hwd_na_yl": ([('"hwd": dict(id="W15-HWd", tgt=("y",))', '"hwd": dict(id="W15-HWd", tgt=("yl",))')], (a_deps,)),
    "HW-W12_vklyuchenie_ponizheno": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= RW.MIN_POOL - 150")], (a_active,)),
    "HW-W13_maska_ne_isklyuchena_iz_T": ([("    T = P[~mask[P]]", "    T = P")], (a_deps,)),
    "HW-W14_np_roll_vhoda": ([(FRZ, '    Z = np.roll(st[["phi"]].to_numpy(float)[pd_], 1, axis=0)')], (a_frame,)),
    "HW-W15_vhod_phi_na_sessii_d_plus_1": ([(FRZ, '    Z = st[["phi"]].to_numpy(float)[pt]')], (a_frame,)),
    "HW-W16_cel_na_d": ([("(st[c].to_numpy(float)[pt] if targets else nan.copy())", "(st[c].to_numpy(float)[pd_] if targets else nan.copy())")], (a_frame,)),
    "HW-W17_ylp_iz_yl": ([('"ylp": "elp"', '"ylp": "el"')], (a_frame,)),
    "HW-W18_yl_ys_pereputany_v_sklade": ([('"yl": "el", "ys": "es"', '"yl": "es", "ys": "el"')], (a_frame,)),
    "HW-W19_hw1_celi_pereputany": ([('"hw1": dict(id="W15-HW1", tgt=("yl", "ys"))', '"hw1": dict(id="W15-HW1", tgt=("ys", "yl"))')], (a_share, a_parts)),
    "HW-W20_doli_ne_dopolnyayut_do_1": ([("        sh = [s, 1.0 - s]", "        sh = [s, s]")], (a_params,)),     # на F, Fl, Fs неотличим (лемма 1: s_k сокращается) — только коэффициенты p2, p3 иные
}


def leaky_std(base_m):
    """Нормировка по всей выборке: среднее и sd по строкам обучения и по R (будущие дни месяца)."""
    def std(ZT, ZR):
        Z = np.vstack([ZT, ZR])
        mu, sd = Z.mean(0), Z.std(0, ddof=1)
        f = lambda A: np.hstack([np.ones((len(A), 1)), np.clip((A - mu) / sd, -base_m.ZCLIP, base_m.ZCLIP)])  # noqa: E731
        return f(ZT), f(ZR)
    return types.SimpleNamespace(**{**vars(base_m), "std": std})


def test_control_copy_is_clean(tmp_path):
    S = H.walk_copy(tmp_path, [(GUARD, GUARD)], tag="ctl")
    for c in CHECKS:
        c(S)


def test_real_module_passes():
    for c in CHECKS:
        c(H.SW)


@pytest.mark.skipif(not H.HAS_STORE, reason="нет склада scratchpad автора")
def test_frame_alignment_real_module():
    a_frame(H.SW)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    if checks == (a_frame,) and not H.HAS_STORE:
        pytest.skip("нет склада scratchpad автора")
    S = H.walk_copy(tmp_path, pairs, tag="m")
    assert any(H.caught(c, S) for c in checks), mid


def test_mutant_standardization_on_whole_sample_is_caught(tmp_path):
    S = H.walk_copy(tmp_path, [(GUARD, GUARD)], tag="n")
    S.M = leaky_std(WKM)
    assert H.caught(a_pit, S)


def test_mutant_standardization_control_stub_is_clean(tmp_path):
    S = H.walk_copy(tmp_path, [(GUARD, GUARD)], tag="n2")
    S.M = types.SimpleNamespace(**vars(WKM))                          # контроль стенда: обёртка без утечки проходит
    a_pit(S)
