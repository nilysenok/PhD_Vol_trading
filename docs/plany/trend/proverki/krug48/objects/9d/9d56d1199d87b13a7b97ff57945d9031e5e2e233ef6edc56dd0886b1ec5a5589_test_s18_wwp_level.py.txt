"""W15-WP, тестировщик: ворота свойства уровня (mean_T A = 1, nclip) и показатели уровня из ПРИМЕНЁННОГО множителя (дефект D1, `mutations.md` № 205; образец — `test_s18_wdr_level_gate.py`).
Рабочие пути: `run` и `check()` вызывают `SW._prop_bad(D, walk(...))`; `--pre` level (`wwp_chk.k_level`) — тот же `_prop_bad`.
Мутанты — копии `wwp_walk` с заменой строки применения `lnA[okR], m, nclip = SM.final(hT, hR)`: (а) clip(h − mean_T h); (б) «k_T применён» (θ задан, не оптимум — на оптимуме эквивалентен);
(в) вариант D1: применён неверный множитель (а), а показатели уровня `lev` — из `SM.prop(hT)` (функция hT, не применённый ln A) — ворота слепы, ловит независимая формула ln A.
Seeds: 86010 (мир эффекта)."""
from __future__ import annotations

import numpy as np

import s18_wwp_helpers as H
import test_s18_wwp_walk as TW
from models_v2.s18 import wwp_walk as PW

guard = H.guard
ANCHOR = "lnA[okR], m, nclip = SM.final(hT, hR)"
MUT_A = (ANCHOR, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")
MUT_K = (ANCHOR, "lnA[okR], m, nclip = SM.final(hT, hR)\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT")
LEV_OLD = "lev=dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT,"
LEV_D1 = "lev=dict(m=m, dA_T=SM.prop(hT)[0], nclip_T=SM.prop(hT)[1],"
FORCED = lambda X, e, a: np.array([0.3, 0.2])  # noqa: E731


def gate(W, Ds, **kw):
    return W.SW._prop_bad(Ds, W.walk(Ds, "wwp1", **kw))


def test_honest_gate_clean_and_levels_reported_from_applied():
    Ds = TW.eff_world()
    assert gate(PW, Ds) == [] and gate(PW, Ds, th_of=FORCED) == [], "честный путь: ворота пусты и на оптимуме, и при заданном θ"
    for a, b, r in PW.walk(Ds, "wwp1", th_of=FORCED):
        if r["active"]:
            m = TW.my_month(Ds, a, b)
            h = 0.3 + 0.2 * m["zt"]      # m = ln mean_T e^{h} с θ₀ = 0,3
            assert abs(r["lev"]["m"] - TW.lme(h)) < 1e-12 and abs(r["lev"]["dA_T"]) < 1e-12 and r["lev"]["nclip_T"] == 0, "показатели уровня не из применённого множителя"
            assert abs(r["lev"]["mlnA_R"] - float(np.mean(r["lnA"][~Ds["mask"][a:b]]))) < 1e-12 if (~Ds["mask"][a:b]).any() else True, "mlnA_R ≠ среднему применённого ln A"


def test_mutant_a_clip_h_minus_mean_gate_and_formula_catch(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [MUT_A])
    Ds = TW.eff_world(W)
    assert gate(W, Ds), "ворота mean_T A = 1 не видят мутанта (а)"
    assert H.is_caught(TW.chk_applied_forced, W, Ds), "независимая формула не видит мутанта (а)"


def test_mutant_b_kT_applied_forced_theta_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [MUT_K])
    Ds = TW.eff_world(W)
    assert gate(W, Ds, th_of=FORCED), "ворота mean_T A = 1 не видят «k_T применён» (θ задан)"
    assert H.is_caught(TW.chk_applied_forced, W, Ds), "независимая формула не видит «k_T применён»"


def test_mutant_c_d1_levels_not_from_applied_blind_gate_but_formula_catches(tmp_path):
    """№ 205 (D1): применён неверный множитель (а), но dA_T, nclip_T — из SM.prop(hT): ворота чисты (слепы), независимая сверка применённого ln A — нет."""
    W = H.mutant(tmp_path, "wwp_walk", [MUT_A, (LEV_OLD, LEV_D1)])
    Ds = TW.eff_world(W)
    assert gate(W, Ds) == [], "ожидалась слепота ворот у D1-мутанта (иначе тест не различает источник показателей)"
    assert H.is_caught(TW.chk_applied_forced, W, Ds), "D1: применённый множитель неверен, ворота слепы — независимая формула не поймала"
    assert H.is_caught(TW.chk_indep, W, Ds), "D1: независимое решение месяца не поймало"


def test_pre_level_blind_to_clip_h_minus_mean(tmp_path):
    C = H.mutant(tmp_path, "wwp_chk", [])
    C.PW = H.mutant(tmp_path, "wwp_walk", [MUT_A], "w")
    C._C.clear()
    bad = C.k_level()
    assert any("[" in b and "mean_T A" in b for b in bad), "`--pre` level не видит мутанта (а) в рабочем пути: %s" % bad[:2]
