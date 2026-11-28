"""Р4-T4C3: цепочка и лестница цикла 3 на синтетике: порядок слотов, неизменные пороги R1, цепочка с нуля = лестница побитно, PIT цепочки, A5 без A4, A3 по форме смеси, к2, перечень id.

Пороги правила (в) снижены под 3 бумаги (`thresholds_for_few_tickers`) — вход, не код.
"""
import numpy as np
import pytest

from tests.gl3v_t4c2_stage_helpers import thresholds_for_few_tickers
from tests.gl3v_t4c3_helpers import T1, caught, channels, closed_plus_one, perturbed, real, steps_of, synth

C, LD, FN, REG = real("chain"), real("ladder"), real("final"), real("reg")
FULL = ["A2", "A4", "A5", "A6"]


@pytest.fixture(scope="module")
def ctx():
    fr = synth(0)
    return dict(fr=fr, f2=perturbed(fr), ch=channels(fr), ch2=channels(perturbed(fr)), steps=steps_of(fr), r=fr["r"].to_numpy(float), r2=perturbed(fr)["r"].to_numpy(float))


@pytest.fixture(scope="module")
def lad(ctx):
    mp = pytest.MonkeyPatch()
    thresholds_for_few_tickers(mp)
    try:
        yield LD.ladder(ctx["fr"], ctx["steps"], ctx["ch"], 5, ctx["r"], strict=False)
    finally:
        mp.undo()


def test_r1_thresholds_and_p_unchanged():
    from models_v2.gl3v.t4c2 import rule as R
    assert (R.ADV_MIN, R.YEARS_BETTER, R.YEAR_WORST, R.TICK_BETTER, R.P_MAX) == (0.005, 3, 0.05, 10, 0.10), "порог p = 0,10 и правило R1 менять нельзя (Ж-314 п. 9.4)"


def test_ids_are_19_per_horizon_38_total_and_do_not_clash_with_cycle_2():
    assert len(REG.ids(5)) == len(REG.ids(22)) == 19 and len(set(REG.ids(5) + REG.ids(22))) == 38
    assert all(i.startswith("T4C3H") for i in REG.ids(5) + REG.ids(22))
    assert not any(i.startswith(("T4C2.", "T4C2H1.", "T4C2H22.")) for i in REG.ids(5) + REG.ids(22))
    assert REG.full_ids(5, []) == [] and len(REG.full_ids(5, ["A2"])) == 4 and len(REG.full_ids(22, FULL)) == 6


def test_slot_order_and_controls_match_card():
    assert [s for s, _ in LD.SLOTS] == ["A", "A3", "A4", "A5", "A6"]
    assert LD.CTRL["A1"] == ["A1e"] and LD.CTRL["A2"] == ["A2e"] and LD.CTRL["A4"] == ["A4s"] and LD.CTRL["A5"] == ["A5n"] and LD.CTRL["A6"] == ["A6p"]
    assert LD.VALID_CTRL == {"A1e", "A2e"}, "плацебо A4s, A5n, A6p не принимаются"


def test_chain_run_empty_is_b0_and_a5_needs_a4(ctx):
    fr, ch, st = ctx["fr"], ctx["ch"]["geo"], ctx["steps"]
    assert np.array_equal(C.chain_run(fr, st, ch, "H", [], ctx["r"]), ch["H"])
    assert np.array_equal(C.chain_run(fr, st, ch, "H", ["A5"], ctx["r"]), ch["H"]), "A5 без A4 игнорируется"
    a = C.chain_run(fr, st, ch, "H", ["A2", "A4"], ctx["r"])
    assert not np.array_equal(a, C.chain_run(fr, st, ch, "H", ["A2"], ctx["r"]))
    assert np.array_equal(C.chain_run(fr, st, ch, "H", ["A2", "A4", "A5"], ctx["r"], drop="A4"), C.chain_run(fr, st, ch, "H", ["A2"], ctx["r"])), "drop A4 уносит A5"
    assert np.array_equal(C.chain_run(fr, st, ch, "H", ["A2", "A4", "A5n"], ctx["r"]), a), "A5n = A4 без S"


def test_a3_form_follows_previous_blend(ctx):
    fr, ch, st = ctx["fr"], ctx["ch"]["geo"], ctx["steps"]
    assert C.form_of([]) == "geo" and C.form_of(["A1e", "A3a"]) == "arith"
    assert C.form_of(["A1"]) == "arith" and C.form_of(["A2"]) == "geo" and C.form_of(["A1", "A2"]) == "geo"
    a1 = C.chain_run(fr, st, ch, "H", ["A1", "A3a"], ctx["r"])
    a2 = C.chain_run(fr, st, ch, "H", ["A2", "A3a"], ctx["r"])
    assert not np.allclose(a1, a2), "A3 над A1 — арифметическая форма, над A2 — геометрическая"


def test_chain_pit_honest_and_closed_plus_one_caught(ctx):
    fr, f2, st = ctx["fr"], ctx["f2"], ctx["steps"]
    rows = (fr["date"] < T1).to_numpy()
    a = C.chain_run(fr, st, ctx["ch"]["geo"], "H", FULL, ctx["r"])
    b = C.chain_run(f2, st, ctx["ch2"]["geo"], "H", FULL, ctx["r2"])
    assert np.array_equal(a[rows], b[rows]), "цепочка: будущее меняет прогноз прошлого"

    def leak():
        a1 = C.chain_run(fr, closed_plus_one(fr, st), ctx["ch"]["geo"], "H", FULL, ctx["r"])
        b1 = C.chain_run(f2, closed_plus_one(f2, st), ctx["ch2"]["geo"], "H", FULL, ctx["r2"])
        assert np.array_equal(a1[rows], b1[rows])
    assert caught(leak), "цепочка: «закрыто + 1» не поймано"


def test_ladder_rows_chain_equals_chain_run_and_a5_skipped_without_a4(ctx, lad):
    names = {r["name"] for r in lad["rows"]}
    assert {"A1", "A2", "A1e", "A2e", "A3a", "A3b", "A3c", "A4", "A4s", "A6", "A6p"} <= names
    if "A4" not in lad["chain"]:
        assert "A5" not in names, "A5 исполняется только при принятой A4"
    again = C.chain_run(ctx["fr"], ctx["steps"], ctx["ch"]["geo"], lad["b0"], lad["chain"], ctx["r"])
    assert np.array_equal(again, lad["final"]["geo"]), "цепочка с нуля ≠ итог лестницы"
    assert all(r["scale"] == "O" and r["h"] == 5 for r in lad["rows"])
    acc = [r["name"] for r in lad["rows"] if r["accepted"]]
    assert acc == lad["chain"], "принятые строки лестницы = цепочка"


def test_ladder_b0_by_m17_dev_not_d1(ctx, lad):
    assert lad["b0"] in "HXL" and set(lad["m17_ch"]) == set("HXL")


def test_c2k_is_19_block_permutations_of_regime_and_known_chain(ctx):
    fr, st, ch = ctx["fr"], ctx["steps"], ctx["ch"]["geo"]
    f = FN.scores(fr, C.chain_run(fr, st, ch, "H", ["A6"], ctx["r"]), strict=False)
    c2 = FN.c2k(fr, st, ch, "H", ["A6"], ctx["r"], f, strict=False)
    assert len(c2["m17_perm"]) == 19 and 0.05 <= c2["p"] <= 1.0 and c2["n_le"] == sum(x <= f["m17"] for x in c2["m17_perm"])
    assert len(set(np.round(c2["m17_perm"], 12))) > 1, "перестановки обязаны давать разные ряды"
