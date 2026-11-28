"""Р5-T4C6R: проводка счёта цикла 6 на реальных dev-входах (только форма: QLIKE кандидатов не считается) — контекст из файлов цикла 5, ступени = готовым функциям, контроли и к2 по правилам карточек."""
from __future__ import annotations

import inspect
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c6 import h1_walk as W1, h5_ag as AG, h5_rb as RB, h5_run as R5, h22_sb as SB, run as RUN, run_in as RI, run_steps as ST


@pytest.fixture(scope="module")
def c1():
    return RI.load(1)


@pytest.fixture(scope="module")
def c5():
    return RI.load(5)


@pytest.fixture(scope="module")
def c22():
    return RI.load(22)


def test_dev_contexts_are_the_c5_b0_sorted_and_before_2022(c1, c5, c22):
    for h, c, n in ((1, c1, 60), (5, c5, 60), (22, c22, 59)):
        u = pickle.load(open(RI.c5_unit(h), "rb"))
        assert np.array_equal(c["b0"], u["series"]["B0"]) and c["key"]["tp"].max() <= pd.Timestamp("2021-12-31") and len(c["steps"]) == n
        assert c["key"].sort_values(["date", "ticker"], kind="stable").index.equals(c["key"].index) and c["scope"] == "dev"
        assert np.array_equal(c["c1k"], u["series"]["C1k"])


def test_run_does_not_read_fix_manifests():
    for mod in (RI, RUN):
        src = inspect.getsource(mod)
        assert "FIX_h" not in src.replace("FIX_h<h>", "") and "hrun" not in src and "check_versions" not in src and "fix_path" not in src


def test_h1_steps_are_the_ready_functions_and_k2_uses_perm_names(c1):
    lf = c1["b0"]
    fr = RI.RI5.frame(c1["key"], lf)
    n1 = ST.apply(c1, "N1", lf)
    assert np.array_equal(n1, W1.run_step("N1", fr, c1["feat"], lf, steps=c1["steps"])[0])
    k = ST.apply(c1, "N1", lf, seed=3)
    assert np.array_equal(k, W1.run_step("N1k", fr, c1["feat"], lf, steps=c1["steps"], seed=3)[0]) and not np.array_equal(k, n1)
    assert not np.array_equal(ST.apply(c1, "N1p", lf), n1) and not np.array_equal(ST.apply(c1, "G2", n1), n1)
    with pytest.raises(KeyError):
        ST.apply(c1, "K1", lf)


def test_h22_level_not_permuted_in_k2_and_sb_permuted(c22):
    lf = c22["b0"]
    zy = ST.apply(c22, "ZY", lf)
    assert np.array_equal(ST.apply(c22, "ZY", lf, seed=4), zy), "Ȳ — уровень, не момент: к2 его не переставляет"
    assert np.array_equal(ST.apply(c22, "ZYpool", lf, seed=4), ST.apply(c22, "ZYpool", lf))
    sb, sbk, sbp = ST.apply(c22, "SB", lf), ST.apply(c22, "SB", lf, seed=4), ST.apply(c22, "SBp", lf)
    assert not np.array_equal(sb, sbk) and not np.array_equal(sb, sbp)
    assert np.array_equal(sbk, SB.sb_walk(c22["key"], c22["steps"], lf, SB.perm_b(c22["key"], c22["b"], seed=4))[0])
    assert np.array_equal(sbp, SB.sb_walk(c22["key"], c22["steps"], lf, SB.shift_b(c22["key"], c22["b"]), require=False)[0])
    assert SB.condition(c22["b"])[1] and not ST.permutable("ZY") and ST.permutable("SB") and ST.permutable("RB:no3")


def test_h5_steps_are_ready_functions_ag0_differs_and_ablation_drops_columns(c5):
    lf = c5["b0"]
    fr = RI.RI5.frame(c5["key"], lf)
    p = c5["panel"]
    assert np.array_equal(ST.apply(c5, "RBlin", lf), RB.run_rblin(fr, R5.rb_matrix(fr, p))[0])
    ag, ag0 = ST.apply(c5, "AG", lf), ST.apply(c5, "AG0", lf)
    assert not np.array_equal(ag, ag0) and np.array_equal(ag, AG.walk_ag(fr, R5.ag_lnit(fr, p, c5["s1"], c5["imp"]))[0])
    assert np.array_equal(ag0, AG.walk_ag(fr, R5.ag_lnit(fr, p, c5["s1"], None))[0])
    X = R5.rb_matrix(fr, p)
    assert np.array_equal(ST.apply(c5, "RB:no3", lf), RB.run_rb(fr, np.delete(X, [2], axis=1))[0])
    assert np.array_equal(ST.apply(c5, "RB:no67", lf), RB.run_rb(fr, X[:, :5])[0])
    assert not np.array_equal(ST.apply(c5, "RB:no67", lf), ST.apply(c5, "RB", lf))
    assert np.array_equal(ST.apply(c5, "RBp", lf), RB.run_rb(fr, R5.rb_matrix(fr, p, "shift"))[0]), "RBp — бустинг RB на сдвинутых признаках"
