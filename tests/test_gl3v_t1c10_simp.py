"""T1 цикл 10: рекомендация по (43) (параметры → компоненты → М17), регистрация списков пар, мутант сортировки ловится."""
from __future__ import annotations

from models_v2.gl3v.t1c10 import c10_h5 as H5, c10_spec as S, c10_tables as TB
from tests.gl3v_t1c10_helpers import mutant


def st(name, params, comps, m17, passed=True):
    return {"cand": name, "params": params, "components": comps, "m17_simple": m17, "passed": passed}


def test_recommend22_picks_fewest_parameters_then_components_then_m17():
    s = [st("J1a", 21, 1, 0.93), st("J1b", 21, 2, 0.92), st("X", 22, 1, 0.80, passed=False)]
    assert TB.recommend(s)["cand"] == "J1a"
    assert TB.recommend([st("J1a", 21, 1, 0.93, passed=False)]) is None
    assert TB.recommend([st("A", 21, 1, 0.95), st("B", 21, 1, 0.93)])["cand"] == "B"


def test_mutant_recommend22_by_m17_only_is_caught():
    s = [st("J1a", 21, 1, 0.95), st("J1b", 22, 1, 0.90)]
    bad = mutant(TB.recommend, "(s[\"params\"], s[\"components\"], s[\"m17_simple\"])", "s[\"m17_simple\"]")
    assert TB.recommend(s)["cand"] == "J1a" and bad(s)["cand"] == "J1b"


def test_recommend5_always_contains_cjfe_as_fallback():
    cj = {"params": 21, "m17_simple": 0.64}
    assert H5.recommend([], cj)["cand"] == "Cjfe"
    assert H5.recommend([st("E1", 20, 2, 0.65)], cj)["cand"] == "E1"
    assert H5.recommend([st("K1", 22, 1, 0.60)], cj)["cand"] == "Cjfe"  # K1 сложнее по параметрам


def test_pair_lists_are_declared_and_counted():
    items = S.dev_items()
    assert len(items) == 29 and len({i for i, _, _ in items}) == 29
    assert S.kl_ids("E1", S.KLS)[0] == "T1-C10-E1.KL0" and len(S.kl_ids("E1", S.KLS)) == 6
    assert S.full_id("RS1") == "T1-C10-FRS1"
