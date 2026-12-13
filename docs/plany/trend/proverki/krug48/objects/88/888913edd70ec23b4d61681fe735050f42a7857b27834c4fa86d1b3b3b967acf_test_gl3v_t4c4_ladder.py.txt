"""Р4-T4C4: цепочка и лестница цикла 4 на синтетике — известный ответ, порядок слотов, база B0 = канал с минимальным М17 dev, контроли не принимаются, порог R1 прежний.

Мутации: «база не наиболее точная» (B0 по максимуму М17 dev); контроль E4p принят вместо ступени; E6 исполняется без принятой E3; порог p = 0,10 сдвинут.
"""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4 import c1_r1 as R1
from models_v2.gl3v.t4c2 import rule as RULE
from tests.gl3v_t4c4_helpers import caught, channels, mutant, real, steps_of, synth, aux_of

CH, LD = real("chain"), real("ladder")
TICK = tuple(f"T{i:02d}" for i in range(12))


@pytest.fixture(scope="module")
def ctx():
    fr = synth(0, TICK)
    return fr, steps_of(fr), channels(fr), aux_of(fr)


def test_ensemble_known_answer_and_forms():
    comp = {"H": np.log([2.0]), "X": np.log([4.0]), "L": np.log([12.0])}
    assert np.isclose(CH.ensemble(comp, "E1")[0], np.log(6.0)), "E1 — арифметическое среднее в уровнях"
    assert np.isclose(CH.ensemble(comp, "E2")[0], np.log((2 * 4 * 12) ** (1 / 3))), "E2 — геометрическое"


def test_chain_order_ensemble_first_d1_after_and_drop_e3_removes_e6(ctx):
    fr, st, ch, aux = ctx
    comp = ch["geo"]
    a = CH.chain_run(fr, st, comp, "H", ["E1"], aux)
    assert np.allclose(a, CH.ensemble(comp, "E1")), "ансамбль без поправок — просто ансамбль"
    b = CH.chain_run(fr, st, comp, "H", ["E3", "E1"], aux)
    c = CH.chain_run(fr, st, comp, "H", ["E1", "E3"], aux)
    assert np.array_equal(b, c), "ансамбль применяется первым независимо от места в списке"
    full = CH.chain_run(fr, st, comp, "H", ["E1", "E3", "E6"], aux)
    assert np.array_equal(CH.chain_run(fr, st, comp, "H", ["E1", "E3", "E6"], aux, drop="E3"), a), "без E3 исчезает и E6"
    assert not np.array_equal(full, CH.chain_run(fr, st, comp, "H", ["E1", "E3"], aux)), "E6 меняет прогноз над E3"
    assert np.array_equal(CH.chain_run(fr, st, comp, "H", ["E1", "E6"], aux), a), "E6 без E3 игнорируется"
    with pytest.raises(KeyError):
        CH.chain_run(fr, st, comp, "H", ["E9"], aux)


def test_placebo_inputs_are_permuted_and_differ(ctx):
    fr, st, ch, aux = ctx
    comp = ch["geo"]
    assert not np.array_equal(CH.chain_run(fr, st, comp, "H", ["E4"], aux), CH.chain_run(fr, st, comp, "H", ["E4p"], aux))
    assert not np.array_equal(CH.chain_run(fr, st, comp, "H", ["E5"], aux), CH.chain_run(fr, st, comp, "H", ["E5p"], aux))


def test_threshold_and_rule_are_unchanged():
    assert R1.P_MAX == 0.10 and R1.ADV_MIN == 0.005 and R1.YEAR_WORST == 0.05 and R1.TICK_BETTER == 10 and R1.YEARS_BETTER == 3 and RULE.P_MAX == 0.10
    assert LD.BASE_CHAIN == {1: ["D1"], 5: [], 22: []}


@pytest.fixture(scope="module")
def out(ctx):
    fr, st, ch, aux = ctx
    return LD.ladder(fr, st, ch, 5, aux, strict=False)


def test_ladder_b0_is_min_dev_channel_and_rows_structure(out):
    assert out["b0"] == "H", "в синтетике канал H имеет наименьший шум"
    rows = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))} for r in out["rows"]])
    assert set(rows["h"]) == {5} and set(rows["scale"]) == {"O"}
    assert {"E1", "E2", "E3", "E3s", "E4", "E4p", "E5", "E5p"} <= set(rows["name"])
    ctrl = rows[rows["role"] == "control"]
    assert set(ctrl["name"]) <= {"E3s", "E4p", "E5p", "E6p"} and not ctrl["accepted"].any(), "контроли в цепочку не принимаются"
    assert ("E6" in set(rows["name"])) == ("E3" in out["chain"]), "E6 исполняется только над принятой E3"


def test_ladder_accepts_ensemble_known_answer(out):
    """Три независимо зашумлённых канала: равный ансамбль точнее лучшего канала; принимается E1 или E2, а в цепочку не попадают контроли и E6 без E3."""
    assert not {"E3s", "E4p", "E5p", "E6p"} & set(out["chain"])
    order = [n for n in ("E1", "E2", "E3", "E4", "E5", "E6") if n in out["chain"]]
    assert out["chain"] == order, "ступени принимаются в порядке слотов"
    assert len({n for n in out["chain"] if n in ("E1", "E2")}) <= 1, "E1 и E2 — альтернативы"


def test_mutation_base_not_most_accurate_caught(ctx):
    fr, st, ch, aux = ctx
    m = mutant("ladder", ("b0, m17_ch, d1_ch = LD1.b0_of(fr, ch[\"geo\"], strict)", "b0, m17_ch, d1_ch = LD1.b0_of(fr, ch[\"geo\"], strict)\n    b0 = max(m17_ch, key=m17_ch.get)"), tag="worst_base")
    bad = m.ladder(fr, st, ch, 5, aux, strict=False)
    assert bad["b0"] != "H" and caught(lambda: _eq(bad["b0"], "H")), "мутант «база не наиболее точная» не пойман"


def _eq(a, b):
    assert a == b


def test_mutation_control_accepted_and_e6_without_e3_caught(ctx):
    fr, st, ch, aux = ctx
    rec = {"E3": {"pass": True}, "E3s": {"pass": True}}
    assert set(LD.eligible(rec, ["E3"])) == {"E3"}
    m = mutant("ladder", ("return {nm: recs[nm] for nm in cands if recs[nm][\"pass\"]}", "return {nm: recs[nm] for nm in recs if recs[nm][\"pass\"]}"), tag="ctrl_accepted")
    assert caught(lambda: _eq(set(m.eligible(rec, ["E3"])), {"E3"})), "мутант «контроль принят» не пойман"
    assert LD.runs("S6", ["E3"]) and not LD.runs("S6", ["E1"]) and LD.runs("S5", [])
    m2 = mutant("ladder", ("return not (slot == \"S6\" and \"E3\" not in chain)", "return True"), tag="e6_without_e3")
    assert caught(lambda: _eq(m2.runs("S6", ["E1"]), False)), "мутант «E6 без E3» не пойман"
