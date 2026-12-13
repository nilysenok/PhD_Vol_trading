"""T3-T: деление D/P, блок ES (№ 99), очистка по t⁺ (MT3-01…03), esy=2. Известные ответы — по формулам карточки, разд. 3."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t3_helpers import caught, mutant, real, world

E = real("eng")
H = 5
YEARS = range(2017, 2022)
SPECS = {"D": {"split": "D", "esy": 1}, "P": {"split": "P", "esy": 1},
         "D2": {"split": "D", "esy": 2}, "P2": {"split": "P", "esy": 2}}


def _expected(pr, Y, kind):
    yr, tp, end = pr["date"].dt.year, pr["tp"], lambda y: pd.Timestamp(y, 12, 31)
    if kind == "D":
        return pr.index[yr < Y - 1], pr.index[yr == Y - 1]
    if kind == "P":
        return pr.index[tp <= end(Y - 2)], pr.index[(yr == Y - 1) & (tp <= end(Y - 1))]
    raise KeyError(kind)


def check_split(mod, w, kinds=("D", "P", "D2", "P2")):
    """Состав fit/ES/test по правилам карточки: ES-блок вне fit (№ 99), t⁺ ≤ границы, год Y только в тесте."""
    pr = w[0]
    for Y in YEARS:
        for kind in kinds:
            spec = mod.mk(**SPECS[kind])
            fit, es, test, ref = mod.make_split(pr, Y, spec)
            tag = f"{kind} Y={Y}"
            assert not set(fit) & set(es), f"{tag}: ES-блок пересекается с fit (№ 99)"
            assert not (set(fit) | set(es)) & set(test), f"{tag}: тест в fit/ES"
            assert (pr.loc[test, "date"].dt.year == Y).all() and len(test) == (pr["date"].dt.year == Y).sum(), f"{tag}: тест ≠ год Y"
            assert pr.loc[es, "date"].max() < pd.Timestamp(Y, 1, 1), f"{tag}: ES видит год Y"
            assert pr.loc[fit, "date"].max() < pr.loc[es, "date"].min(), f"{tag}: fit не раньше ES"
            if kind[0] == "P":
                k = 2 if (kind == "P2" and Y > 2017) else 1  # короткий fit 2017 — как k=1
                assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 1 - k, 12, 31), f"{tag}: в fit цель позже границы (MT3-03)"
                assert pr.loc[es, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31), f"{tag}: в ES цель позже 31.12.(Y-1) (MT3-02)"
                assert pr.loc[ref, "tp"].max() <= pd.Timestamp(Y - 1, 12, 31)
    return True


def test_split_composition_known_answer():
    w = world(H)
    pr = w[0]
    assert check_split(E, w)
    for Y in YEARS:
        for kind in ("D", "P"):
            ef, ee = _expected(pr, Y, kind)
            fit, es, _, _ = E.make_split(pr, Y, E.mk(**SPECS[kind]))
            assert np.array_equal(np.sort(fit), ef.to_numpy()) and np.array_equal(np.sort(es), ee.to_numpy()), (kind, Y)


def test_p_split_drops_exactly_the_tail_pairs():
    """Очистка: в P-ES теряются ровно пары года Y−1 с t⁺ в Y (по h строк на бумагу), в fit — пары года Y−2 с t⁺ в Y−1."""
    pr = world(H)[0]
    for Y in YEARS:
        _, es_d, _, _ = E.make_split(pr, Y, E.mk(split="D"))
        _, es_p, _, _ = E.make_split(pr, Y, E.mk(split="P"))
        lost = pr.loc[sorted(set(es_d) - set(es_p))]
        assert len(lost) == H * pr["ticker"].nunique(), f"Y={Y}: очищено {len(lost)} пар вместо h·бумаг"
        assert (lost["tp"].dt.year == Y).all()


def test_esy2_known_answer_and_short_fit_fallback():
    pr = world(H)[0]
    f1, e1, _, _ = E.make_split(pr, 2017, E.mk(esy=1))
    f2, e2, _, _ = E.make_split(pr, 2017, E.mk(esy=2))  # fit до 2015 включительно <1,5 года → как S1a
    assert np.array_equal(f1, f2) and np.array_equal(e1, e2)
    fit, es, _, _ = E.make_split(pr, 2019, E.mk(esy=2))
    yr = pr["date"].dt.year
    assert np.array_equal(np.sort(fit), pr.index[yr < 2017].to_numpy())
    assert np.array_equal(np.sort(es), pr.index[(yr == 2017) | (yr == 2018)].to_numpy())


MUT = {
    "es_in_fit_D": [("fit, es = st.train, st.val", "fit, es = np.concatenate([st.train, st.val]), st.val")],
    "es_tp_after_Y": [("& (tp <= pd.Timestamp(Y - 1, 12, 31))].to_numpy()", "& (tp <= pd.Timestamp(Y, 12, 31))].to_numpy()"),
                      ("    assert not set(fit) & set(es) and set(es) <= set(ref) and tp[fit].max() <= pd.Timestamp(Y - 1 - k, 12, 31)",
                       "    pass")],
    "fit_tail_not_purged": [('fit = wf.split(pr, Y, skip_years=k, mode="purged").train', 'fit = wf.split(pr, Y, skip_years=0, mode="purged").train'),
                            ("    assert not set(fit) & set(es) and set(es) <= set(ref) and tp[fit].max() <= pd.Timestamp(Y - 1 - k, 12, 31)",
                             "    pass")],
    "test_ge_Y": [("test = pr.index[yr == Y].to_numpy()", "test = pr.index[yr >= Y].to_numpy()")],
    "esy2_overlap": [("f2 = pr.index[yr < Y - 2].to_numpy()", "f2 = pr.index[yr < Y - 1].to_numpy()")],
    "short_fit_no_fallback": [("pr.loc[f2, \"date\"].nunique() >= MIN_FIT_DAYS", "True")],
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_mutant_caught(tag):
    mod = mutant("eng", *MUT[tag], tag=tag)

    def run():
        check_split(mod, world(H))
        _esy2_fallback_on(mod)

    assert caught(run), f"мутант {tag} не пойман"


def _esy2_fallback_on(mod):
    pr = world(H)[0]
    f1, e1, _, _ = mod.make_split(pr, 2017, mod.mk(esy=1))
    f2, e2, _, _ = mod.make_split(pr, 2017, mod.mk(esy=2))
    assert np.array_equal(f1, f2) and np.array_equal(e1, e2), "короткий fit: esy=2 должно равняться S1a"
