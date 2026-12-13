"""K8-4 (Р6-ARH8, автор кодера): контроль к2 цикла 8 — 19 перестановок блоками по 22 сессии бумаги, seed 1…19, без `np.roll`, ядро и B0 не трогаются. Синтетика."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c7 import feat_h1 as FE
from models_v2.gl3v.t4c8 import run_calc as RC, run_perm as RP, run_steps as ST
from tests.test_gl3v_t4c8_d_run import make_ctx

SRC = {1: ("llin", lambda c: c["llin"] - c["lf0"]), 5: ("ll", lambda c: c["ll"] - c["lf0"]), 22: ("lx", lambda c: c["lx"])}


def test_constants_19_permutations_blocks_of_22_seeds_1_to_19():
    assert RP.N_PERM == 19 and RP.BLOCK == 22


def test_no_np_roll_anywhere_in_the_permutation_path():
    for obj in (RP, ST, FE.perm_block, FE.perm_index):
        assert "roll(" not in inspect.getsource(obj)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_only_the_tested_information_is_permuted_core_and_b0_untouched(h):
    ctx = make_ctx(h) if h != 5 else _ctx5()
    col, name = ctx["col"], SRC[h][0]
    pc = RP.permuted_col(ctx, col, 3)
    for k in col:
        if k != name:
            assert np.array_equal(pc[k], col[k]), f"{k} изменён"
    assert not np.array_equal(pc[name], col[name])
    s_old, s_new = SRC[h][1](col), SRC[h][1](pc)
    for t in np.unique(ctx["tk"]):
        i = ctx["tk"] == t
        assert np.allclose(np.sort(s_old[i]), np.sort(s_new[i]), rtol=0, atol=1e-12)     # значения те же внутри бумаги (ln F⁰ + A − ln F⁰ — с точностью до ulp)


def _ctx5():
    c = make_ctx(1)
    return dict(c, h=5, col={k: c["col"][k] for k in ("lb0", "lf0")} | {"ll": c["col"]["lx"] if "lx" in c["col"] else c["col"]["lgbm"]})


def test_blocks_are_whole_22_session_blocks_in_other_order_not_a_rotation():
    ctx = make_ctx(1)
    src = SRC[1][1](ctx["col"])
    for seed in range(1, 20):
        new = SRC[1][1](RP.permuted_col(ctx, ctx["col"], seed))
        for t in np.unique(ctx["tk"]):
            i = np.flatnonzero(ctx["tk"] == t)
            a, b = src[i], new[i]
            starts, origin, pos = list(range(0, len(i), 22)), [], 0
            while pos < len(b):                                                   # последний (короткий) блок источника может встать куда угодно
                hit = [j for j in starts if j not in origin and np.allclose(a[j:j + 22], b[pos:pos + len(a[j:j + 22])], rtol=0, atol=1e-12)
                       and pos + len(a[j:j + 22]) <= len(b)]
                assert hit, f"seed {seed}: позиция {pos} не начало целого блока источника"
                origin.append(hit[0])
                pos += len(a[hit[0]:hit[0] + 22])
            assert sorted(origin) == starts                                       # каждый блок источника ровно один раз
            rot = [starts[(k + starts.index(origin[0])) % len(starts)] for k in range(len(starts))]
            assert origin != rot, "перестановка — циклический сдвиг (np.roll)"


@pytest.mark.parametrize("h", [5, 22])
def test_compute_h5_h22_paths_and_check_clean(h):
    from models_v2.gl3v.t4c8 import run_io as IO
    ctx = make_ctx(h)
    u = RC.compute(ctx, strict=False, with_c2=False, log=lambda *_: None)
    assert {1: 0, 5: {"ANC-L", "ANC-Ly", "ANC-Lp", "P5½", "P5½p", "ANC-Lк"}, 22: {"P22", "P22p", "M22", "M22p"}}[h] <= set(u["series"])
    assert u["f_name"] in u["series"] and np.array_equal(u["series"]["F"], u["series"][u["f_name"]])
    assert IO.check_unit(u, h) == []
    if h == 5:
        assert u["simplify"] or u["s1"]                                         # улучшение или цепочка (42)


def test_h22_informative_x_is_accepted_s2_runs_k2_19_and_check_clean(tmp_path):
    from models_v2.gl3v.t4c8 import run_io as IO
    ctx = make_ctx(22, nt=17)                                                     # 17 бумаг: правило R1 (в) требует ≥ 10 бумаг из 17, строгая М17
    rng = np.random.default_rng(1)
    ly = np.log(ctx["y"])
    ll = ly + 0.8 * rng.normal(0, 1, len(ly))                                     # X знает цель, L (= B0) — шумный
    ctx["col"] = {**ctx["col"], "lx": ly - 0.3 * rng.normal(0, 1, len(ly)), "ll": ll, "lb0": ll}
    u = RC.compute(ctx, strict=True, log=lambda *_: None)
    assert u["accepted"] and u["s1"] in ("P22", "M22") and "HK22" in u["series"] and "HK22p" in u["series"]
    assert len(u["c2"]["m17_perm"]) == 19 and u["c2"]["seeds"] == list(range(1, 20))
    assert IO.check_unit(u, 22) == []
    assert "то же" not in IO.write_unit(tmp_path / "u.pkl", u)


def test_seed_fixed_deterministic_and_distinct():
    ctx = make_ctx(1)
    a, b, c = (RP.permuted_col(ctx, ctx["col"], s)["llin"] for s in (4, 4, 5))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_c2k_runs_19_permutations_of_the_accepted_chain_and_p_formula():
    ctx = make_ctx(1)
    ser = RC.chain_of(ctx, ctx["col"], "HH", "HH")
    f = FN.scores(ctx["key"], ser["HH"], False)
    calls = []

    def chain(c, col, s1, ff):
        calls.append(col["llin"].copy())
        return RC.chain_of(c, col, s1, ff)

    c2 = RP.c2k(ctx, ctx["col"], "HH", "HH", f, False, chain)
    assert len(calls) == 19 and len(c2["m17_perm"]) == len(c2["d1_perm"]) == 19 and c2["seeds"] == list(range(1, 20))
    assert len({c.tobytes() for c in calls}) == 19
    n = sum(x <= f["m17"] for x in c2["m17_perm"])
    assert c2["p"] == pytest.approx((1 + n) / 20) and c2["block"] == 22
    assert Path(RP.__file__).name == "run_perm.py"
