"""T2-T: переподбор HP X4b (`t2.spec.lhs_cube`, `t2.search`): куб LHS-40 с фиксированным seed (М-9), диапазоны и H0 карточки,
отсечение 40 → 15 → 6 по блокам в хронологическом порядке (М-8), seed модели поиска, запись таблицы HP один раз."""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

from tests.gl3v_t2_helpers import caught, fast_env, make_ctx, mutant, real, synth_panel

CARD_RANGES = (("max_depth", "int", 3, 8), ("learning_rate", "log", 0.02, 0.10), ("subsample", "lin", 0.5, 1.0),
               ("colsample_bytree", "lin", 0.4, 0.9), ("min_child_weight", "log", 1.0, 60.0), ("reg_alpha", "log", 1e-3, 5.0),
               ("reg_lambda", "log", 1e-2, 10.0))
CARD_H0 = {"max_depth": 6, "learning_rate": 0.04, "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 20, "reg_alpha": 0.1,
           "reg_lambda": 1.0, "gamma": 0.0}


def check_cube(S, mp=None) -> None:
    assert S.RANGES == CARD_RANGES and S.H0 == CARD_H0, "диапазоны куба и H0 — как в карточке 3.1"
    a, b, c = S.lhs_cube(42), S.lhs_cube(42), S.lhs_cube(43)
    assert len(a) == 40 and a == b, "куб seed 42 не воспроизводим (seed не зафиксирован)"
    assert a != c, "куб seed 43 (X4b-R) совпадает с кубом seed 42"
    assert {p["max_depth"] for p in a} == set(range(3, 9)), "глубина: целые 3…8 включительно"
    for name, kind, lo, hi in CARD_RANGES:
        v = np.array([p[name] for p in a], dtype=float)
        assert (v >= lo).all() and (v <= hi).all(), f"{name} вне диапазона"
        if kind != "int":  # решётка: по одной точке в каждой из 40 страт шкалы (LHS)
            u = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if kind == "log" else (v - lo) / (hi - lo)
            assert len(set(np.floor(u * 40).astype(int))) == 40, f"{name}: не латинский гиперкуб"
    assert all(p["gamma"] == 0.0 for p in a)


def test_cube_honest():
    check_cube(real("spec"))


CUBE_MUT = [("seed_dropped", ("LatinHypercube(d=len(RANGES), seed=seed)", "LatinHypercube(d=len(RANGES))")),
            ("depth_upper_excluded", ("hi - lo + 1", "hi - lo")), ("lr_range", ('("learning_rate", "log", 0.02, 0.10)', '("learning_rate", "log", 0.02, 0.20)')),
            ("h0_depth", ('H0 = {"max_depth": 6,', 'H0 = {"max_depth": 8,'))]


@pytest.mark.parametrize("tag,repl", CUBE_MUT, ids=[m[0] for m in CUBE_MUT])
def test_cube_mutants_caught(tag, repl):
    assert caught(check_cube, mutant("spec", repl, tag="cube_" + tag)), f"мутант {tag} не пойман"


BL = [2016, 2017, 2018]
L = np.random.default_rng(7).uniform(0.3, 1.0, size=(40, 3))


def check_search_year(Sr, mp) -> None:
    seen = []

    def fake(ctx, sp, hp, b, memo, key):
        seen.append((key, b))
        memo[(key, b)] = float(L[key, BL.index(b)])
        return memo[(key, b)]

    mp.setattr(Sr, "point_loss", fake)
    ctx = types.SimpleNamespace(blocks=lambda Y: BL)
    r = Sr.search_year(ctx, None, 2019, [{"i": k} for k in range(40)])
    s1 = np.argsort(L[:, 0])[:15]
    s2 = s1[np.argsort(L[s1, :2].mean(axis=1))[:6]]
    best = int(s2[np.argmin(L[s2].mean(axis=1))])
    assert r["i"] == best and np.isclose(r["mean_loss"], L[best].mean()) and r["loss_blocks"] == list(L[best]), "победитель отсечения 40→15→6"
    by = {b: {k for k, bb in seen if bb == b} for b in BL}
    assert by[2016] == set(range(40)) and by[2017] == set(s1) and by[2018] == set(s2), "блоки в хронологическом порядке: 40 / 15 / 6 точек"
    r1 = Sr.search_year(types.SimpleNamespace(blocks=lambda Y: BL[:1]), None, 2017, [{"i": k} for k in range(40)])
    assert r1["i"] == int(np.argmin(L[:, 0])) and r1["loss_blocks"] == [L[r1["i"], 0]], "Y = 2017: один блок"


def test_search_honest(monkeypatch):
    check_search_year(real("search"), monkeypatch)


SR_MUT = [("keep_10_not_6", ("KEEP = (15, 6)", "KEEP = (15, 10)")),
          ("latest_blocks_first", ("used = bl[: min(r + 1, len(bl))]", "used = bl[len(bl) - min(r + 1, len(bl)):]")),
          ("final_without_last_block", ("for bb in bl])) for i in alive}", "for bb in bl[:-1]])) for i in alive}")),
          ("winner_is_max", ("best = min(alive, key=lambda i: (full[i], i))", "best = max(alive, key=lambda i: (full[i], i))"))]


@pytest.mark.parametrize("tag,repl", SR_MUT, ids=[m[0] for m in SR_MUT])
def test_search_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_search_year, mutant("search", repl, tag="sr_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_point_loss(Sr, mp, tmp) -> None:
    """Потеря точки — ES-подгонка на блоке с seed 42 (SEARCH_SEED) независимо от seed куба; повтор берётся из памяти."""
    fast_env(mp, tmp)
    cx = make_ctx(mp, synth_panel(6), h=5)
    st, calls = real("steps"), []
    f = st.fit_es
    mp.setattr(st, "fit_es", lambda X, y, tr, va, hp, seed, cap: (calls.append((seed, tr.max(), va.min())), f(X, y, tr, va, hp, seed, cap))[1])
    memo = {}
    a = Sr.point_loss(cx, real("spec").Spec(), {"max_depth": 3}, 2018, memo, 0)
    assert Sr.point_loss(cx, real("spec").Spec(), {"max_depth": 3}, 2018, memo, 0) == a and len(calls) == 1 and calls[0][0] == 42
    tr, va = cx.block(2018, np.ones(cx.n, dtype=bool))
    assert calls[0][1:] == (tr.max(), va.min()) and a > 0


def test_point_loss_honest(monkeypatch, tmp_path):
    check_point_loss(real("search"), monkeypatch, tmp_path)


def test_point_loss_seed_mutant_caught(monkeypatch, tmp_path):
    assert caught(check_point_loss, mutant("search", ("SEARCH_SEED = 42", "SEARCH_SEED = 43"), tag="sr_seed43"), monkeypatch, tmp_path)


def check_run(Sr, mp, tmp) -> None:
    """X4b/X4b-R: кубы seed 42/43; таблица пишется один раз (повторный запуск её не пересчитывает и не перезаписывает)."""
    fast_env(mp, tmp)
    cubes = []
    SP = real("spec")

    def fake(ctx, sp, Y, cube):
        cubes.append(cube)
        return {"i": 0, "hp": cube[0], "mean_loss": 1.0, "loss_blocks": [1.0], "n_fits": 1, "h0_loss": None}

    mp.setattr(Sr, "search_year", fake)
    mp.setattr(Sr, "h0_loss", lambda ctx, sp, Y: 2.0)
    ctx = types.SimpleNamespace(h=5)
    t42 = Sr.run(ctx, None, "T2-X4b", 42)
    t43 = Sr.run(ctx, None, "T2-X4b-R", 43)
    assert cubes[0] == SP.lhs_cube(42) and cubes[5] == SP.lhs_cube(43), "X4b — куб seed 42, X4b-R — куб seed 43"
    f = real("steps").hp_table_path("T2-X4b", 5)
    before = f.read_text()
    n = len(cubes)
    assert Sr.run(ctx, None, "T2-X4b", 42) == json.loads(before) and len(cubes) == n and f.read_text() == before, "повторный запуск пересчитал/перезаписал таблицу HP"
    assert t42["2017"]["h0_loss"] == 2.0 and t43["2017"]["hp"] != t42["2017"]["hp"]


def test_run_honest(monkeypatch, tmp_path):
    check_run(real("search"), monkeypatch, tmp_path)


@pytest.mark.parametrize("tag,repl", [("same_cube_for_R", ("lhs_cube(cube_seed)", "lhs_cube(42)")), ("overwrite_allowed", ("if p.exists():", "if False:"))])
def test_run_mutants_caught(tag, repl, monkeypatch, tmp_path):
    assert caught(check_run, mutant("search", repl, tag="run_" + tag), monkeypatch, tmp_path), f"мутант {tag} не пойман"
