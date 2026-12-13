"""T3-T: контроль к2 (блочная перестановка признаков, MT3-12): блоки по 22 строки целиком, внутри бумаги, без np.roll
через границу, перестановка применена к X (не к цели) и действительно разрушает привязку."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from tests.gl3v_t3_helpers import caught, mutant, patch_params, real, world

E = real("eng")
H = 5


def check_perm(mod):
    pr = world(H)[0]
    prev = None
    for k in (1, 2, 7):
        out = mod.perm_rows(pr, k)
        assert out.shape == (len(pr),) and not np.array_equal(out, np.arange(len(pr))), f"k={k}: перестановка тождественна (без перестановки)"
        assert np.array_equal(mod.perm_rows(pr, k), out), "перестановка не воспроизводима по seed"
        assert prev is None or not np.array_equal(prev, out), "seeds 1…19 обязаны давать разные перестановки"
        prev = out
        for t, ix in pr.groupby("ticker").indices.items():
            ix = np.sort(ix)
            got = out[ix]
            assert np.array_equal(np.sort(got), ix), f"{t}: строки другой бумаги или потеря строк (граница бумаги, np.roll)"
            for s in range(0, len(ix), 22):
                blk = ix[s:s + 22]
                pos = int(np.flatnonzero(got == blk[0])[0])
                assert np.array_equal(got[pos:pos + len(blk)], blk), f"{t}: блок {s // 22} разорван (блоки по 22 целиком)"
    return True


def test_perm_rows_blocks_whole_inside_ticker():
    assert check_perm(E)


PERM_MUT = {
    "no_permutation": ("order = rng.permutation(len(blocks))", "order = np.arange(len(blocks))"),
    "np_roll": ("out[ix] = new[: len(ix)]", "out[ix] = np.roll(ix, 22)"),
    "across_tickers": ('for _, ix in pr.groupby("ticker").indices.items():', "for _, ix in [(0, np.arange(len(pr)))]:"),
    "block_1": ("def perm_rows(pr: pd.DataFrame, k: int, block: int = 22)", "def perm_rows(pr: pd.DataFrame, k: int, block: int = 1)"),
    "seed_const": ("rng = np.random.default_rng(k)", "rng = np.random.default_rng(1)"),
}


@pytest.mark.parametrize("tag", sorted(PERM_MUT))
def test_perm_mutant_caught(tag):
    assert caught(check_perm, mutant("eng", PERM_MUT[tag], tag=f"perm_{tag}")), f"мутант {tag} не пойман"


def _d1(fc_a, fc_b):
    L = evalq.align({"a": fc_a, "b": fc_b})
    return evalq.d1(L, ["a", "b"], years=[2019])


def check_run_perm(mod, monkeypatch):
    patch_params(monkeypatch, n=300)
    w = world(H, signal=1.0)
    monkeypatch.setattr(mod, "matrix", lambda h, feat: w)
    base = mod.run("x", mod.mk(), H, 42, years=(2019,), save=False)["fc"]
    perm = mod.run("x", mod.mk(perm=3), H, 42, years=(2019,), save=False)["fc"]
    assert not np.array_equal(base["f"].to_numpy(), perm["f"].to_numpy()), "perm=3 дал тот же прогноз: перестановка не применена"
    d = _d1(base, perm)
    assert d["b"] > 1.2 * d["a"], f"перестановка не разрушает привязку: D1 {d['a']:.4f} → {d['b']:.4f}"
    assert (base["date"].to_numpy() == perm["date"].to_numpy()).all() and np.allclose(base["rv"], perm["rv"]), "факт rv/ключи теста не должны меняться"
    return True


def test_run_applies_permutation_to_features_and_destroys_link(monkeypatch):
    assert check_run_perm(E, monkeypatch)
    mod = mutant("eng", ('X = X[perm_rows(pr, int(spec["perm"]))]', "X = X"), tag="perm_ignored_in_run")
    assert caught(check_run_perm, mod, monkeypatch)
