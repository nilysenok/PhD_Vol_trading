"""Р3-T4S: лестница цикла 2 на синтетике — порядок слотов, пропуск N, цепочка с нуля = лестница побитно, PIT цепочки, B0 по М17, к2, F_min.

Мутации (копии в scratchpad R3T4S): слот N не пропускается без R; chain_run не исключает N1 при исключённой R; B0 по D1 вместо М17;
перестановка src не доходит до разрывов R (к2 не отличим от F); G1 без терциля.
Пороги правила (в) снижены под 3 бумаги (`thresholds_for_few_tickers`) — вход, не код.
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c2_helpers import caught, mutant, real
from tests.gl3v_t4c2_stage_helpers import channels, perturbed_states, state_frame, thresholds_for_few_tickers

C, LD, FN = real("chain"), real("ladder"), real("final")
T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")
CHAIN = ["P1", "X1", "R2", "N1", "D1", "G1"]


@pytest.fixture(scope="module")
def ctx():
    fr = state_frame(0)
    f2 = perturbed_states(fr, T0, T1)
    rng = np.random.default_rng(9)
    top = rng.random(len(fr)) < 0.33
    return dict(fr=fr, f2=f2, ch=channels(fr), ch2=channels(f2), steps=real("blend").steps_of(fr), top=top,
                top2=np.where((fr["date"] >= T1).to_numpy(), rng.random(len(fr)) < 0.5, top))  # терциль строк до T1 — прежний


@pytest.fixture(scope="module")
def lad(ctx):
    mp = pytest.MonkeyPatch()
    thresholds_for_few_tickers(mp)
    try:
        yield LD.ladder(ctx["fr"], ctx["steps"], ctx["ch"], 5, "C", ctx["top"], strict=False)
    finally:
        mp.undo()


def test_skip_rule_for_slot_n():
    assert LD._skip("N", ["P1"]) and LD._skip("N", ["R1", "W1"]) and LD._skip("N", ["R2", "W1s"])
    assert not LD._skip("N", ["R1"]) and not LD._skip("N", ["P1", "X1", "R2"]) and not LD._skip("D", [])
    mut = mutant("ladder", ("or not any(x in C.R_NAMES for x in chain)", ""), tag="n_without_r")

    def check(m):
        assert m._skip("N", ["P1"])
    assert caught(check, mut), "слот N без принятой R (мутант) не пойман"


def test_slot_order_is_p9_and_ids_match_card():
    assert [s for s, _ in C.SLOTS] == ["P", "X", "R", "W", "N", "D", "G"]
    reg_ids = {i.split(".", 1)[1] for i in real("reg").ids()}
    used = {n for _, c in C.SLOTS for n in c} | {k for v in C.CTRL.values() for k in v}
    assert used <= reg_ids, f"ступени вне карточки: {used - reg_ids}"
    assert set(C.COMPLEX) >= used


def test_ladder_rows_chain_order_and_chain_run_reproduces_final(ctx, lad):
    names = [r["name"] for r in lad["rows"]]
    assert names[0] == "P1" and "P1e" in names and lad["chain"], "лестница ничего не приняла: синтетика должна быть информативной"
    order = [s for s, _ in C.SLOTS]
    idx = [order.index(next(s for s, c in C.SLOTS if x in c or x in sum((C.CTRL.get(k, []) for k in c), []))) for x in lad["chain"]]
    assert idx == sorted(idx), "цепочка не в порядке слотов п. 9"
    assert all({"adv", "adv_d1", "m17_alt", "d1_alt", "sign_diverge", "reason", "slot", "chain_after"} <= set(r) for r in lad["rows"])
    again = C.chain_run(ctx["fr"], ctx["steps"], ctx["ch"]["geo"], lad["b0"], lad["chain"], ctx["top"])
    assert np.array_equal(again, lad["final"]["geo"]), "цепочка с нуля ≠ результату лестницы"


def test_n_is_over_accepted_r_and_not_computed_without_r(ctx, lad):
    has_r = any(x in C.R_NAMES for x in lad["chain"])
    n_rows = [r for r in lad["rows"] if r["name"] in ("N1", "N1n")]
    assert bool(n_rows) == (has_r and "W1" not in lad["chain"]), "слот N посчитан без принятой R или при принятой W"
    for r in n_rows:
        assert r["over"] in C.R_NAMES


def test_slot_n_runs_over_accepted_r_n1n_equals_base(ctx, monkeypatch):
    thresholds_for_few_tickers(monkeypatch)
    out = LD.ladder(ctx["fr"], ctx["steps"], ctx["ch"], 5, "C", None, slots=("P", "R", "N"), strict=False)
    acc_r = [x for x in out["chain"] if x in C.R_NAMES]
    assert acc_r, "R не принята на синтетике с информативным ln RV_d"
    by = {r["name"]: r for r in out["rows"]}
    assert by["N1"]["over"] == acc_r[0] and by["N1n"]["over"] == acc_r[0]
    assert np.array_equal(out["res"]["geo"]["N1n"], out["res"]["geo"][acc_r[0]]), "N1n (без S) ≠ принятой R"
    assert by["N1n"]["adv"] == 0.0, "контроль N1n должен совпадать с базой"
    assert not by["N1n"]["accepted"], "N1n — не принимаемый контроль"


def test_chain_pit_future_does_not_change_past(ctx):
    rows = (ctx["fr"]["date"] < T1).to_numpy()
    a = C.chain_run(ctx["fr"], ctx["steps"], ctx["ch"]["geo"], "H", CHAIN, ctx["top"])
    b = C.chain_run(ctx["f2"], ctx["steps"], ctx["ch2"]["geo"], "H", CHAIN, ctx["top2"])
    assert np.array_equal(a[rows], b[rows]), "будущее изменило прогнозы прошлого в цепочке"
    assert not np.array_equal(a[~rows], b[~rows])


def test_drop_r_drops_dependent_n1_and_mutation_caught(ctx):
    a = C.chain_run(ctx["fr"], ctx["steps"], ctx["ch"]["geo"], "H", ["R1", "N1"], None, drop="R1")
    assert np.array_equal(a, ctx["ch"]["geo"]["H"]), "N1 без R должна выпасть"

    def check(m):
        x = m.chain_run(ctx["fr"], ctx["steps"], ctx["ch"]["geo"], "H", ["R1", "N1"], None, drop="R1")
        assert np.array_equal(x, ctx["ch"]["geo"]["H"])
    mut = mutant("chain", ("            if r_name is None:\n                continue\n", "            if r_name is None:\n                r_name, pre_r = 'R1', base\n"), tag="n1_kept")
    assert caught(check, mut), "N1 при исключённой R (мутант) не поймана"


def test_b0_by_m17_not_d1_known_answer(ctx):
    fr = ctx["fr"]
    lt = np.log(fr["y"].to_numpy())
    chg = {"H": lt + 0.3, "X": lt + 0.31, "L": lt + 0.5}
    b0, mm, d1 = LD.b0_of(fr, chg, strict=False)
    assert b0 == "H" and mm["H"] < mm["X"] < mm["L"] and d1["H"] < d1["L"]
    mut = mutant("ladder", ('return str(mm.idxmin()), {k', 'return str(d1.idxmin()), {k'), tag="b0_d1")
    # на случае, где M17 и D1 дают разные лидеры, мутант обязан отличаться: перевесить одну бумагу
    d = fr.copy()
    small = d["ticker"] == "CCC"
    keep = ~small | (np.arange(len(d)) % 40 == 0)
    d = d[keep].reset_index(drop=True)
    lt = np.log(d["y"].to_numpy())
    bad = (d["ticker"] == "CCC").to_numpy()
    chg2 = {"H": lt + np.where(bad, 1.0, 0.1), "X": lt + 0.3, "L": lt + 0.31}
    h_m, _, _ = LD.b0_of(d, chg2, strict=False)
    h_mut, _, _ = mut.b0_of(d, chg2, strict=False)
    assert h_m != h_mut, "мутант B0 по D1 не отличим на контрпримере"


def test_c2k_permutes_gaps_of_r_and_mutation_ignoring_src_caught(ctx):
    fr, steps, ch = ctx["fr"], ctx["steps"], ctx["ch"]["geo"]
    f_lf = C.chain_run(fr, steps, ch, "H", ["R1"], None)
    f_s = FN.scores(fr, f_lf, strict=False)
    c2 = FN.c2k(fr, steps, ch, "H", ["R1"], None, f_s, strict=False)
    assert len(c2["m17_perm"]) == 19 and 0.05 <= c2["p"] <= 1.0 and 0 <= c2["n_le"] <= 19
    assert any(abs(x - f_s["m17"]) > 1e-12 for x in c2["m17_perm"]), "перестановка не меняет прогноз R (src не доходит до разрывов)"
    assert c2["p"] == (1 + c2["n_le"]) / 20

    def first_perm_score(f):
        src = FN.FIN.block_perm(fr, 1)
        fp = fr.copy()
        for c in FN.frame2.STATE_COLS + ["rvc", "ln_rv0"]:
            fp[c] = fr[c].to_numpy()[src]
        lf = real("rstage").build("R1", fp, steps, ch["H"], ch["X"], ch["L"], src=src)[0]
        return FN.scores(fr, lf, strict=False)["m17"]

    def check(m):
        assert abs(m["m17_perm"][0] - first_perm_score(None)) < 1e-12, "прогон к2 не использует перестановку разрывов R по src"
    check(c2)
    mut = mutant("final", ("None if top is None else top[src], src=src)", "None if top is None else top[src])"), tag="c2_no_src")
    c2m = mut.c2k(fr, steps, ch, "H", ["R1"], None, f_s, strict=False)
    assert caught(check, c2m), "к2 без src у разрывов R (мутант) не пойман"


def test_f_min_removes_most_complex_first_within_tie(monkeypatch):
    table = {("P1", "X1", "R2", "D1"): 1.000, ("P1", "X1", "R2"): 1.002, ("P1", "X1"): 1.0029, ("P1",): 1.05, ("P1", "R2", "D1"): 1.1}
    monkeypatch.setattr(FN.C, "chain_run", lambda fr, steps, ch, b0, chain, top=None, **k: tuple(chain))
    monkeypatch.setattr(FN, "scores", lambda fr, lf, strict=True: {"m17": table.get(lf, 9.0), "d1": 0.0})
    keep = FN.f_min(None, None, None, "H", ["P1", "X1", "R2", "D1"], None, {"m17": 1.000, "d1": 0.0})
    assert keep == ["P1", "X1"], keep  # D1 (4) и R2 (4) уходят первыми: 1,002 ≤ 1,003, 1,0029 ≤ 1,003; P1 остаётся (1,05)
