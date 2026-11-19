"""W15-HW, тестировщик: ворота свойства уровня в рабочем пути берут показатели из применённого множителя (класс № 205, дефект D1 листа BD: ворота считали показатели
заново, а не из применённого множителя). Мутанты — копии `whw_walk` в tmp_path, правится только строка `lnR, m, nclip = HM.final(LT, LR)` в `_applied`:
(а) нормировка clip(h − mean_T h); (k) «k_T применён» (`M.calibrate`).
Ворота: рабочий путь (`prop_bad` + `sum_bad`, как `run` до записи и `--check`), `--pre` (`whw_chk` level / nest / lemma).
Отдельно: мутант «показатели уровня не из применённого множителя» (в `_month` свойство считается независимой формулой от L_T, а `_applied` испорчен) — такой мутант
пишет свойство 1,0 при неверном выпуске; его ловит только независимая сверка выпуска (`a_level` в test_s18_whw_walk), ворота автора слепы (раскрыто в GATES_T.md).
Только синтетика над W9, seeds тестов 85400…85499 (мир эффекта 85401); реальные цели не читаются."""
from __future__ import annotations

import pytest
import s18_whw_helpers as H
import test_s18_whw_walk as TW

from models_v2.s18 import whw_chk as CK

FIN2 = "    lnR, m, nclip = HM.final(LT, LR)"
IND = "    lnT, _, ncT = _applied(LT, LT, ys)"
MUTS = {
    "a_clip_h_minus_mean": "    hc = LT.mean()\n    lnR, m, nclip = np.clip(LR - hc, (LT - hc).min(), (LT - hc).max()), hc, 0",
    "kT_primenen": "    lnR, m, nclip = M.calibrate(LT, ys[0], LR)",
}


def _gates(S) -> dict:
    Ds = H.world("eff")
    parts = S.walk(Ds, "hw1")
    run_gate = S.prop_bad(parts) + S.sum_bad(S.assemble(Ds, "hw1", parts))       # то же, что `run` до записи и `--check` до регистрации
    old, CK.SW = CK.SW, S
    try:
        pre = {"level": CK.k_level(), "nest": CK.k_nest(), "lemma": CK.k_lemma()}
    finally:
        CK.SW = old
    return {"run_check": run_gate, **pre}


def test_honest_gates_clean():
    g = _gates(H.SW)
    assert not any(g.values()), g


@pytest.mark.parametrize("mid", list(MUTS))
def test_run_and_check_gates_see_applied_multiplier_mutant(mid, tmp_path):
    S = H.walk_copy(tmp_path, [(FIN2, MUTS[mid])], tag="g")
    g = _gates(S)
    assert g["run_check"], "ворота `run` / `--check` (prop_bad + sum_bad) не видят мутанта %s: %s" % (mid, {k: len(v) for k, v in g.items()})


@pytest.mark.parametrize("mid", list(MUTS))
def test_pre_sees_applied_multiplier_mutant(mid, tmp_path):
    """`--pre`: k_T в строке применения видят level / nest / lemma; нормировку (а) видит level (мутанты порядка операций и свойство из применённого множителя)."""
    S = H.walk_copy(tmp_path, [(FIN2, MUTS[mid])], tag="p")
    g = _gates(S)
    assert g["level"] or g["nest"] or g["lemma"], "`--pre` не видит мутанта %s: %s" % (mid, {k: len(v) for k, v in g.items()})


@pytest.mark.parametrize("mid", list(MUTS))
def test_independent_level_check_sees_indicators_not_from_applied(mid, tmp_path):
    """№ 205 в чистом виде: `_applied` испорчен, а показатели уровня `_month` считаются независимой формулой — ворота показывают 0, выпуск неверен."""
    S = H.walk_copy(tmp_path, [(FIN2, MUTS[mid]), (IND, "    lnT, ncT = LT - np.log(np.mean(np.exp(LT))), 0")], tag="i")
    Ds = H.world("eff")
    parts = S.walk(Ds, "hw1")
    assert not S.prop_bad(parts), "стенд: показатели должны быть чистыми при испорченном выпуске"
    assert H.caught(TW.a_level, S), "независимая сверка выпуска не видит мутанта %s" % mid
