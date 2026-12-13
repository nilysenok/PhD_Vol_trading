"""W11-Z, проверки тестировщика: вложение, опора F_A, контроль сдвига, независимая цель, старты, уровень, маска. Seeds: 72900 нуль, 72901 перераспределение, 72903 масштаб (синтетика над F_A)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import test_s18_wz_ver as V
from models_v2.s18 import ws_walk as SW0
from test_s18_wz_ver import D0, _expect_refuse, lme, ref, run_df, world

KEY = {"wz1": "main", "wz1e": "shift"}


def _same(parts, ref_parts) -> bool:
    return len(parts) == len(ref_parts) and all((r["p"].tobytes() == q["p"].tobytes() and r["lnA"].tobytes() == q["lnA"].tobytes()) if q["active"] else not r["active"]
                                                 for (_, _, r), (_, _, q) in zip(parts, ref_parts))


def shift_frame(D):
    return dict(D, Z=dict(D["Z"], main=D["Z"]["shift"]), masks=dict(D["masks"], main=D["masks"]["shift"]))


def a_nest(zw):
    """`wz_walk.walk` = реальный `ws_walk.walk(over_a, "ws1c")` побитно (θ, ln A); контроль = тот же вызов на кадре с ключами main → shift (свой кадр, не `frame_for`); F = F_A·exp(ln A) на активных строках."""
    for kind in ("null", "red"):
        Ds = world(kind)
        assert _same(zw.walk(Ds, "wz1"), SW0.walk(Ds, "ws1c")), "[%s] wz1 ≠ ws_walk.walk(ws1c) над over_a" % kind
        assert _same(zw.walk(Ds, "wz1e"), SW0.walk(shift_frame(Ds), "ws1c")), "[%s] wz1e ≠ ws1c на состоянии shift" % kind
        assert not _same(zw.walk(Ds, "wz1"), zw.walk(Ds, "wz1e")), "[%s] контроль совпал с основным рядом" % kind


def a_base(zw):
    """Опора — F_A (W1-A1), не S-RCK: F0 кадра ≠ FR, цель U = RV/F_A (по `ws_walk.walk` над кадром), колонка F_A = F0, F = F_A·exp(ln A) на активных строках вне маски; кадр не `over_a` — отказ."""
    Ds = world("red")
    assert not np.array_equal(Ds["F0"], Ds["FR"]) and (Ds["F0"] == Ds["FR"]).sum() == 649
    df = run_df(zw, Ds, "wz1")
    assert df["F_A"].to_numpy().tobytes() == Ds["F0"][: len(df)].tobytes(), "колонка F_A ≠ опора W1-A1"
    act = (df["active"] & ~df["masked"]).to_numpy()
    assert act.sum() > 1000 and np.allclose(df["F"].to_numpy()[act], (df["F_A"] * np.exp(df["lnA"])).to_numpy()[act], rtol=1e-15, atol=0), "F ≠ F_A·exp(ln A)"
    for bad in ({k: v for k, v in Ds.items() if k not in ("FR", "lnT")}, {k: v for k, v in Ds.items() if k != "FR"}):
        _expect_refuse(lambda: zw.walk(bad, "wz1"), "кадр без over_a")


def a_shift_frame(zw):
    """Контроль: источник = позиция − 252 сессии без переноса; `frame_for` подменяет только ключи main, исходный кадр цел; z контроля побитно = Z[shift]."""
    D = D0()
    assert (D["src"] == D["pos"] - 252).all() and (D["src"] >= 0).all(), "сдвиг не ровно 252"
    z0, m0 = D["Z"]["main"].copy(), D["masks"]["main"].copy()
    f = zw.frame_for(D, "wz1e")
    assert np.array_equal(f["Z"]["main"], D["Z"]["shift"], equal_nan=True) and np.array_equal(f["masks"]["main"], D["masks"]["shift"]), "frame_for не подставляет Z[shift] и маску K1e"
    assert D["Z"]["main"].tobytes() == z0.tobytes() and D["masks"]["main"].tobytes() == m0.tobytes(), "исходный кадр изменён"
    assert int(D["masks"]["shift"].sum()) == 22 and zw.frame_for(D, "wz1")["Z"]["main"] is D["Z"]["main"]


def a_indep(zw, kinds=(("red", "wz1"), ("scale", "wz1"), ("red", "wz1e"))):
    """Обёртка = независимая цель и минимизатор: β ≤ 1e-5, ln A_R ≤ 1e-5, J(β обёртки) ≤ J(β независимого) + 1e-10; те же активные месяцы; числа обрезанных строк R равны; свободный член = 0."""
    nclip = 0
    for kind, v in kinds:
        Ds, R = world(kind), ref(kind, KEY[v])
        parts = zw.walk(Ds, v)
        assert sorted(a for a, _, r in parts if r["active"]) == sorted(R), "[%s] %s: активные месяцы ≠ независимому счёту" % (kind, v)
        for a, b, r in parts:
            if not r["active"]:
                continue
            e = R[a]
            nclip += r["nclip"]
            assert r["p"][0] == 0.0 and np.abs(r["p"][1:7] - e["beta"]).max() <= 1e-5, "[%s] %s месяц %d: β ≠ независимому" % (kind, v, a)
            ok = ~Ds["masks"][KEY[v]][a:b]
            assert len(e["lnAR"]) == int(ok.sum()) and np.abs(r["lnA"][ok] - e["lnAR"]).max(initial=0.0) <= 1e-5, "[%s] %s месяц %d: ln A ≠ независимой формуле" % (kind, v, a)
            assert V.my_J(r["p"][1:7], e["X1T"], e["U"]) <= e["J"] + 1e-10, "[%s] %s месяц %d: цель обёртки выше независимого минимума" % (kind, v, a)
            assert r["nclip"] == e["nclip"], "[%s] %s месяц %d: число обрезанных строк" % (kind, v, a)
    assert nclip > 0, "стенд без обрезанных строк R — проверка границ слепа"


def spy_fit(zw, fn):
    """Вызывает fn() с перехватом `SM.fit_c` прохода: [(X1, U, lam1, starts)] по месяцам."""
    sm, calls = zw.SW.SM, []
    orig = sm.fit_c

    def f(X1, U, lam1, starts):
        calls.append((np.array(X1), np.array(U), np.array(lam1), [np.array(s) for s in starts]))
        return orig(X1, U, lam1, starts)
    sm.fit_c = f
    try:
        out = fn()
    finally:
        sm.fit_c = orig
    return out, calls


def a_starts(zw):
    """Входы обучения: X₁, U = RV/F_A, λ = (0,25×3; 0,5×3) = независимые; старты — [наклоны Q1 над F_A того же месяца, 0]; выбор — минимум цели (ничья ≤ 1e-12 — первый), цели стартов = независимая цель + mean ln U + 1."""
    Ds, R = world("red"), ref("red")
    parts, calls = spy_fit(zw, lambda: zw.walk(Ds, "wz1"))
    act = [(a, r) for a, _, r in parts if r["active"]]
    assert len(calls) == len(act) == len(R), "число вызовов обучения ≠ числу активных месяцев"
    for (X1, U, lam1, starts), (a, r) in zip(calls, act):
        e = R[a]
        assert np.abs(X1 - e["X1T"]).max() <= 1e-12 and np.abs(U - e["U"]).max() <= 1e-12, "месяц %d: X₁ или U ≠ независимым (U = RV/F_A)" % a
        assert np.array_equal(lam1, V.LAM1), "месяц %d: λ ≠ (0,25×3; 0,5×3)" % a
        assert len(starts) == 2 and np.abs(starts[0] - e["q1"]).max() <= 1e-5 and not starts[1].any(), "месяц %d: старты ≠ [Q1 над F_A, 0]" % a
        f = r["fit"]["f"]
        assert len(f) == 2 and r["fit"]["start"] == (0 if f[0] <= f[1] + 1e-12 else 1) and f[r["fit"]["start"]] <= min(f) + 1e-12, "месяц %d: выбор старта не минимум цели" % a
        c = float(np.mean(np.log(U))) + 1.0
        assert abs(f[r["fit"]["start"]] - (e["J"] + c)) <= 1e-9, "месяц %d: цель обучения ≠ независимой" % a


def a_select(zw):
    """Правило выбора старта `fit_c` на подложенных целях стартов (подмена `_polish`): минимум цели; ничья в пределах 1e-12 — первый; seeds 72910."""
    sm, rng = zw.SW.SM, np.random.default_rng(72910)
    X1, U = rng.normal(size=(300, 6)), np.exp(rng.normal(-0.1, 0.4, 300))
    orig, cases = sm._polish, [([5.0, 3.0], 1), ([3.0, 5.0], 0), ([3.0, 3.0 + 5e-13], 0), ([3.0 + 5e-13, 3.0], 0), ([3.0, 3.0 - 2e-12], 1), ([3.0 - 2e-12, 3.0], 0)]
    try:
        for fs, want in cases:
            cnt = [0]

            def pol(b, fo, fs=fs, cnt=cnt):
                cnt[0] += 1
                return np.asarray(b, float), fs[cnt[0] - 1], 0.0
            sm._polish = pol
            _, info = sm.fit_c(X1, U, V.LAM1, starts=(np.zeros(6), np.zeros(6)))
            assert info["start"] == want and info["f"] == fs, "цели стартов %s: выбран %d, ожидается %d" % (fs, info["start"], want)
    finally:
        sm._polish = orig


def a_level(zw):
    """mean_T A = 1 по своей формуле на каждом активном месяце; ln A_R = clip(h_R; min_T h, max_T h) − ln mean_T e^{h_T} из β обёртки (≤ 1e-12): k_T не применён, границы — по h_T."""
    for kind, v in (("null", "wz1"), ("red", "wz1"), ("red", "wz1e")):
        Ds, R = world(kind), ref(kind, KEY[v])
        for a, b, r in zw.walk(Ds, v):
            if not r["active"]:
                continue
            e, bt = R[a], r["p"][1:7]
            hT, hR = e["X1T"] @ bt, e["X1R"] @ bt
            assert abs(float(np.mean(np.exp(hT - lme(hT)))) - 1.0) <= 1e-12 and abs(r["lev"]["dA_T"]) <= 1e-12, "[%s] %s месяц %d: mean_T A ≠ 1" % (kind, v, a)
            own = np.clip(hR, hT.min(), hT.max()) - lme(hT)
            ok = ~Ds["masks"][KEY[v]][a:b]
            assert np.abs(r["lnA"][ok] - own).max(initial=0.0) <= 1e-12, "[%s] %s месяц %d: ln A ≠ clip(h) − ln mean e^h" % (kind, v, a)
            assert np.abs(r["lnA"][~ok]).max(initial=0.0) == 0.0, "строка маски получила поправку"


def a_mask_finite(zw):
    """До включения и в маске F = F_A побитно; активные строки вне маски — F_A·exp(ln A); F > 0 и конечен у обоих рядов; маска main — 1 строка, shift — 22."""
    Ds = world("red")
    for v, nm in (("wz1", 1), ("wz1e", 22)):
        df = run_df(zw, Ds, v)
        F, FA = df["F"].to_numpy(), Ds["F0"]
        free = (~df["active"] | df["masked"]).to_numpy()
        assert free.sum() > 640 and F[free].tobytes() == FA[free].tobytes(), "%s: до включения или в маске F ≠ F_A" % v
        assert int(df["masked"].sum()) == nm and not df.loc[df["masked"], "lnA"].any(), "%s: маска" % v
        assert np.isfinite(F).all() and (F > 0).all(), "%s: F не конечен или ≤ 0" % v


def a_empty_pool(zw):
    Ds = world("null")
    for v in ("wz1", "wz1e"):
        df = run_df(zw, Ds, v, pool=lambda a: np.array([], int))
        assert df["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: пустой пул — F ≠ F_A" % v


def a_assemble_cols(zw):
    df = run_df(zw, world("red"), "wz1")
    assert [c for c in zw.EXTRA] == ["fit_start", "fit_spread", "fit_grad", "f_s0", "f_s1"] and all(c in df.columns for c in zw.EXTRA + ["F_A"])
    a0 = df["active"].to_numpy()
    assert set(df.loc[a0, "fit_start"]) <= {0.0, 1.0} and df.loc[~a0, "fit_start"].isna().all() and (df.loc[a0, "fit_grad"] <= 1e-10).all()
    assert isinstance(df, pd.DataFrame) and len(df) == len(D0()["d"])


CHECKS = (a_nest, a_base, a_shift_frame, a_indep, a_starts, a_select, a_level, a_mask_finite, a_empty_pool, a_assemble_cols)


def test_select_rule_min_tie_first():
    a_select(V.ZW)


def test_nest():
    a_nest(V.ZW)


def test_base_FA_not_srck():
    a_base(V.ZW)


def test_shift_control_frame():
    a_shift_frame(V.ZW)


def test_indep_objective_and_minimizer():
    a_indep(V.ZW)


def test_starts_q1_over_FA_and_zero_min_choice():
    a_starts(V.ZW)


def test_level_normalisation_formula():
    a_level(V.ZW)


def test_mask_before_inclusion_and_finite():
    a_mask_finite(V.ZW)


def test_empty_pool_equals_FA():
    a_empty_pool(V.ZW)


def test_assemble_columns():
    a_assemble_cols(V.ZW)
