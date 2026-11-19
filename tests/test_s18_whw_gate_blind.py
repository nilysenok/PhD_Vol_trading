"""W15-HW, тестировщик: раскрытие границы ворот (не дефект кода). Мутант № 205 «показатели уровня не из применённого множителя» + порча `_applied`:
(а) нормировка clip(h − mean_T h) — НИ ОДНО ворота автора (`prop_bad`, `--pre` level / nest / lemma) его не видит (показатели 0, нейтральная точка и лемма не затронуты);
(k) k_T применён — видят nest и lemma (`--pre`), но не `prop_bad`. Честный код берёт показатели из `_applied` (проверено в test_s18_whw_gate_applied), поэтому мутант
возможен только при правке разметки ворот; ловит его независимая сверка выпуска (`a_level` в test_s18_whw_walk). Тест фиксирует это ограничение, чтобы его не забыли."""
from __future__ import annotations

import s18_whw_helpers as H
import test_s18_whw_gate_applied as G


def _seen(mid, tmp_path) -> dict:
    S = H.walk_copy(tmp_path, [(G.FIN2, G.MUTS[mid]), (G.IND, "    lnT, ncT = LT - np.log(np.mean(np.exp(LT))), 0")], tag="bl")
    return {k: bool(v) for k, v in G._gates(S).items()}


def test_gates_blind_to_a_when_indicators_not_from_applied(tmp_path):
    assert not any(_seen("a_clip_h_minus_mean", tmp_path).values())


def test_gates_see_kt_only_by_nest_and_lemma_when_indicators_not_from_applied(tmp_path):
    g = _seen("kT_primenen", tmp_path)
    assert not g["run_check"] and not g["level"] and g["nest"] and g["lemma"], g
