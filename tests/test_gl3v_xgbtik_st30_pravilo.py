"""st30 (К9-Л3): правило допуска и выбора кругов 8 и 9 — известные ответы на синтетике (одна конструкция на h5 и h22, допуск по целям, «нет допущенных», ничья 0,1 %)."""
from __future__ import annotations

from models_v2.gl3v.xgbtik import st30_pravilo as R

GOALS = {("full", 1): 0.390, ("test2019", 1): 0.270, ("full", 5): 0.930, ("test2019", 5): 0.385, ("full_plus", 5): 0.700,
         ("full", 22): 1.100, ("test2019", 22): 0.459, ("full_plus", 22): 0.855}
REF = {1: 0.29, 5: 0.38, 22: 0.52}  # dev самой HAR-J K14


def row(h, stupen, forma, gruppa, konstr, dev, full_a=0.3, t19=0.2, full_b=None, rol="vybor"):
    return {"h": h, "stupen": stupen, "forma": forma, "gruppa": gruppa, "konstr": konstr, "dev": dev, "full_a": full_a, "full_b": full_a if full_b is None else full_b, "t19": t19, "rol": rol}


def two_groups() -> list:
    """h5: kp лучше по dev (0,39 против 0,40), h22: k лучше (0,60 против 0,62); среднее отношение к K14: k 1,1032, kp 1,1093 — одна группа k на оба горизонта."""
    return [row(5, "T12_25kv100", "T2v", "k", "v100", 0.40, 0.6, 0.30), row(5, "T12_25kv100", "T2b", "k", "v100", 0.41, 0.6, 0.30),
            row(5, "T12_25kpv100", "T2v", "kp", "v100", 0.39, 0.6, 0.30), row(22, "T12_25kv100", "T2a", "k", "v100", 0.60, 0.8, 0.40),
            row(22, "T12_25kpv100", "T2a", "kp", "v100", 0.62, 0.8, 0.40), row(1, "T12_25k12", "T2c30", "k", "12", 0.30), row(1, "T12_25kp12", "T2c30", "kp", "12", 0.29)]


def pick(rows, krug=8, goals=GOALS):
    out = R.choose(rows, krug, goals, REF)
    return {h: (v["row"]["stupen"], v["row"]["forma"], v["status"]) if v["row"] else None for h, v in out.items()}


def test_dopusk_checks_each_goal_in_reading_a():
    ok = row(5, "S", "f", "k", "v100", 0.4, full_a=0.69, t19=0.384)
    assert R.dopusk(ok, GOALS)[0]
    assert not R.dopusk({**ok, "full_a": 0.71}, GOALS)[0]  # дополнительная цель 0,700
    assert not R.dopusk({**ok, "t19": 0.386}, GOALS)[0]
    assert not R.dopusk(row(1, "S", "f", "k", "12", 0.3, full_a=0.391), GOALS)[0]
    assert R.dopusk(row(5, "S", "f", "k", "v100", 0.4, full_a=0.70, t19=0.385), GOALS)[0]  # граница включена
    assert R.dopusk(row(5, "S", "f", "k", "v100", 0.4, full_a=0.69, t19=0.2, full_b=0.9), GOALS)[0]  # чтение Б не участвует


def test_one_construction_on_h5_and_h22_form_per_horizon():
    got = pick(two_groups())
    assert got[5] == ("T12_25kv100", "T2v", "допущена") and got[22] == ("T12_25kv100", "T2a", "допущена")  # k на обоих, хотя на h5 по dev лучше kp
    assert got[1] == ("T12_25kp12", "T2c30", "допущена")  # h1: kp лучше k на 3 % — не ничья


def test_only_group_admitted_on_both_horizons_is_taken():
    rows = two_groups()
    rows[2] = {**rows[2], "t19": 0.40}  # kp на h5 не допущена
    got = pick(rows)
    assert got[5][0] == got[22][0] == "T12_25kv100"
    rows = [r for r in two_groups() if not (r["gruppa"] == "k" and r["h"] == 22)]  # у k на h22 нет пары — берётся kp
    assert pick(rows)[5][0] == pick(rows)[22][0] == "T12_25kpv100"


def test_tie_within_tenth_percent_prefers_k_at_h1_and_in_group():
    rows = two_groups()
    rows[5], rows[6] = row(1, "T12_25k12", "T2c30", "k", "12", 0.30), row(1, "T12_25kp12", "T2c30", "kp", "12", 0.29971)  # kp лучше на 0,097 %
    assert pick(rows)[1][0] == "T12_25k12"
    rows[6] = row(1, "T12_25kp12", "T2c30", "kp", "12", 0.2995)  # на 0,17 % — уже не ничья
    assert pick(rows)[1][0] == "T12_25kp12"


def test_no_admitted_pair_gives_best_by_dev_with_flag():
    rows = [{**r, "full_a": 5.0} for r in two_groups()]
    out = R.choose(rows, 8, GOALS, REF)
    assert [out[h]["status"] for h in (1, 5, 22)] == [R.NOT_TAKEN] * 3
    assert out[1]["row"]["stupen"] == "T12_25kp12" and out[5]["row"]["dev"] == 0.40 and out[22]["row"]["dev"] == 0.60  # лучшая по dev выбранной группы


def test_only_vybor_role_is_chosen():
    rows = two_groups() + [row(5, "T25ku25", "T2c15", "k", "u25", 0.30, rol="ryadom"), row(5, "T25k_0", "exp", "k", "0", 0.20, rol="spravka")]
    assert pick(rows)[5][0] == "T12_25kv100"


def test_round9_h1_follows_construction_of_h5_h22_within_tie():
    rows = [row(5, "T12_26szv100", "T2c30", "k·q", "v100", 0.40, 0.6, 0.3), row(5, "T12_26szv100", "T2c30", "g·c", "v100", 0.41, 0.6, 0.3),
            row(22, "T12_26szv100", "T2c30", "k·q", "v100", 0.60, 0.8, 0.4), row(22, "T12_26szv100", "T2c30", "g·c", "v100", 0.61, 0.8, 0.4),
            row(1, "T12_26sz12", "T2c30", "g·c", "12", 0.30), row(1, "T12_26szv100", "T2c30", "k·q", "v100", 0.30029)]  # v100 хуже на 0,097 %: та же конструкция и сочетание, что на h5 / h22
    got = pick(rows, 9)
    assert got[1][:2] == ("T12_26szv100", "T2c30") and got[5][0] == "T12_26szv100"
    rows[5] = row(1, "T12_26szv100", "T2c30", "k·q", "v100", 0.3040)  # на 1,3 % хуже — не ничья
    assert pick(rows, 9)[1][0] == "T12_26sz12"


def test_unknown_round_has_no_rule():
    import pytest
    with pytest.raises(KeyError):
        R.choose(two_groups(), 7, GOALS, REF)
