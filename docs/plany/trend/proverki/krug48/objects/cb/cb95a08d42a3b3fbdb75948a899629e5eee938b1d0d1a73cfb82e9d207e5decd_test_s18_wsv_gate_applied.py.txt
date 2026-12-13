"""W15-SV, тестировщик: ворота свойства уровня в рабочем пути видят подмену строки применения множителя (класс дефекта D1 листа BD: ворота считали показатели заново через
`SV.final(hT, hT)`, а не из применённого множителя). Мутанты — копии `wsv_walk` в tmp_path, правится только строка `lnR, m, nclip = SV.final(LT, LR)`:
(а) нормировка clip(h − mean_T h); (k) «k_T применён» (`M.calibrate`). Ворота рабочего пути: `run` до записи и `--check` на синтетике (`prop_bad` + `sum_bad`), `--pre` (`wsv_chk` level / nest / lemma).
Только синтетика над W9, seeds тестов 85300…85399 (мир эффекта 85301); реальные цели не читаются."""
from __future__ import annotations

import pytest
import s18_wsv_helpers as H

from models_v2.s18 import wsv_chk as CK

FIN2 = "    lnR, m, nclip = SV.final(LT, LR)"
MUTS = {
    "a_clip_h_minus_mean": "    hc = LT.mean()\n    lnR, m, nclip = np.clip(LR - hc, (LT - hc).min(), (LT - hc).max()), hc, 0",
    "kT_primenen": "    lnR, m, nclip = M.calibrate(LT, ys[0], LR)",
}


def _gates(S) -> dict:
    Ds = H.world("eff")
    parts = S.walk(Ds, "sv1")
    run_gate = S.prop_bad(parts) + S.sum_bad(S.assemble(Ds, "sv1", parts))       # то же, что `run` до записи и `--check` до регистрации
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
    """`--pre`: k_T в строке применения видят nest (нейтральная точка ≠ W9) и лемма 1; нормировку (а) не видит никто."""
    S = H.walk_copy(tmp_path, [(FIN2, MUTS[mid])], tag="p")
    g = _gates(S)
    assert g["level"] or g["nest"] or g["lemma"], "`--pre` не видит мутанта %s: %s" % (mid, {k: len(v) for k, v in g.items()})
