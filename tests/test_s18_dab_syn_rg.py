"""AB, Т-Б (не автор): A-RG (CARD разд. 8) — вне S, при (â, b̂) = (0, 0) и при ĉ = 0 ряды AB-j, AB-a, AB-b, AB-c равны RG^syn побитно; AB-c на S с ĉ ≠ 0 — RG·exp(ĉ) побитно.
`rg_bad` на подложенных рядах (известный ответ: честный набор пуст; каждое нарушение называется), мутанты ослабления проверки; независимый пересчёт на реализациях w0 и wab (массивы `build`, без новых расчётов).
Реальная колонка rv не читается; seeds 49900…49999."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn as SY

guard = S.guard
IDS = ("AB-j", "AB-a", "AB-b", "AB-c")
SM = np.array([0, 0, 1, 1, 1, 1, 0, 0], bool)                         # S: строки 2…5; строки 6, 7 — вне S, но с ненулевой оценкой месяца
RG = np.arange(1.0, 9.0)
EST = dict(a=np.array([0, 0, .5, .5, 0, 0, .3, .3]), b=np.array([0, 0, .4, .4, 0, 0, .4, .4]), c=np.array([0, 0, .05, .05, 0, 0, .05, .05]))


def honest() -> dict:
    z, up = np.zeros(8), lambda m: np.where(m, 1.1, 1.0)                # noqa: E731
    est = {"AB-j": (EST["a"], EST["b"], z), "AB-a": (EST["a"], z, z), "AB-b": (z, EST["b"], z), "AB-c": (z, z, EST["c"])}
    on = {"AB-j": SM & ((EST["a"] != 0) | (EST["b"] != 0)), "AB-a": SM & (EST["a"] != 0), "AB-b": SM & (EST["b"] != 0)}
    fr = {}
    for i in IDS:
        a, b, c = est[i]
        F = RG * up(on[i]) if i != "AB-c" else np.where(SM & (c != 0), RG * np.exp(c), RG)
        fr[i] = pd.DataFrame(dict(F=F, a_hat=a, b_hat=b, c_hat=c))
    return fr


def corrupt(case: str) -> dict:
    fr = honest()
    k, row, f = {"j_non_S": ("AB-j", 6, 1.01), "j_zero_estimate": ("AB-j", 4, 1.01), "a_zero_estimate": ("AB-a", 4, 1.01), "b_zero_estimate": ("AB-b", 4, 1.01),
                 "b_non_S_nonzero_estimate": ("AB-b", 6, 1.01), "c_zero_estimate": ("AB-c", 5, 1.01), "c_wrong_value": ("AB-c", 2, 1.001), "c_outside_S": ("AB-c", 6, np.exp(0.05))}[case]
    fr[k].loc[row, "F"] = fr[k].loc[row, "F"] * f
    return fr


CASES = ["j_non_S", "j_zero_estimate", "a_zero_estimate", "b_zero_estimate", "b_non_S_nonzero_estimate", "c_zero_estimate", "c_wrong_value", "c_outside_S"]


def scen_rg(M) -> None:
    assert M.rg_bad(honest(), RG, SM) == [], "честный набор рядов: нарушений нет"
    for case in CASES:
        bad = M.rg_bad(corrupt(case), RG, SM)
        ident = {"j": "AB-j", "a": "AB-a", "b": "AB-b", "c": "AB-c"}[case[0]]
        assert bad and any(x.startswith(ident) for x in bad), "%s: нарушение A-RG не названо: %s" % (case, bad)


def test_rg_bad_known_answers():
    scen_rg(SY)


@pytest.mark.parametrize("tag, pairs", [
    ("j_zero_estimate_not_checked", [('"AB-j": ~S | ((h["AB-j"]["a"] == 0) & (h["AB-j"]["b"] == 0))', '"AB-j": ~S')]),
    ("c_value_not_checked", [('    return out + ([] if _feq(F["AB-c"][m], (RG * np.exp(h["AB-c"]["c"]))[m]) else ["AB-c на S ≠ RG·exp(ĉ)"])', "    return out")]),
    ("a_keyed_on_b", [('"AB-a": ~S | (h["AB-a"]["a"] == 0)', '"AB-a": ~S | (h["AB-a"]["b"] == 0)')]),
    ("outside_S_not_checked", [('"AB-b": ~S | (h["AB-b"]["b"] == 0)', '"AB-b": (h["AB-b"]["b"] == 0)')]),
])
def test_rg_bad_mutants_caught(tag, pairs):
    S.caught(scen_rg, pairs, "rg_" + tag)


@pytest.mark.parametrize("kind, seed", [("w0", "ev0"), ("wab", "evab")])
def test_a_rg_on_realization_independent_recount(kind, seed):
    """Реализации w0 и wab: A-RG пуст, независимый пересчёт по массивам `build`: строки src = RG равны RG^syn побитно, src = AB — только на S и при ненулевой оценке; AB-c — RG·exp(ĉ) побитно."""
    D = S.frame()
    rec, keep = S.evaluated(kind, S.SEEDS[seed])
    assert rec["rg"] == []
    fr, RGs = keep["P"]["fr"], keep["P"]["RG"]
    for i in IDS:
        f = fr[i]
        F, ab = f["F"].to_numpy(np.float64), f["src"].to_numpy(object) == "AB"
        assert np.array_equal(F[~ab], RGs[~ab]), "%s: строки src = RG не равны RG^syn побитно" % i
        assert not (ab & ~D["S"]).any(), "%s: строка src = AB вне S" % i
        est = np.abs(f[["a_hat", "b_hat", "c_hat"]].to_numpy(float)).sum(1)
        assert (est[ab] > 0).all() and not (D["S"] & (est == 0) & ab).any()
        assert np.array_equal(F[(est == 0) | ~D["S"]], RGs[(est == 0) | ~D["S"]]), "%s: вне S или при нулевой оценке F ≠ RG^syn" % i
        if i == "AB-c":
            assert np.array_equal(F[ab], (RGs * np.exp(f["c_hat"].to_numpy(float)))[ab])
    z = lambda i, k: np.all(fr[i][k].to_numpy(float) == 0)                         # noqa: E731
    assert z("AB-a", "b_hat") and z("AB-b", "a_hat") and all(z(i, "c_hat") for i in IDS[:3]) and z("AB-c", "a_hat") and z("AB-c", "b_hat")
    assert set(fr["AB-j"]["kkt"]) <= {"grad", "kink", "bound", "-"}
