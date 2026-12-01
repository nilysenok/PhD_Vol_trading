"""UPR11: ворота (138) и правило выбора на известных ответах; мутанты: «ворота full выключены», «выбор по full», «потеря без допуска», «сокращение без роста»."""
from __future__ import annotations

import pytest

from models_v2.gl3v.upr11 import gates, spec as S

BASE_CX = {"params": 9, "estimates": 45, "reest": 5, "window": 22}


def cx(params=9, reest=5, window=22) -> dict:
    return {"params": params, "estimates": params * reest, "reest": reest, "window": window}


def cand(cid: str, params: int, reest: int, m17_dev: float, loss: float = 0.5, window: int = 22) -> dict:
    c = cx(params, reest, window)
    cuts = gates.cuts_pct(c, BASE_CX)
    return {"id": cid, "cx": c, "m17_dev": m17_dev, "cuts_pct": cuts, "verdict": gates.verdict_dev(loss, cuts)}


# ---- ворота (1), (3) ----------------------------------------------------------------------------------------------------------------------------------------------
def test_loss_gate_boundary_is_three_percent_inclusive():
    assert gates.gate_loss(3.0) and gates.gate_loss(-1.0) and not gates.gate_loss(3.0001)


def test_real_cut_known_answers():
    assert gates.real_cut(gates.cuts_pct(cx(8, 5), BASE_CX))  # параметры 9 → 8: −11,1 %
    assert not gates.real_cut(gates.cuts_pct(cx(9, 5), BASE_CX))  # ничего не изменилось
    assert not gates.real_cut(gates.cuts_pct(cx(8, 5, 22), {**BASE_CX, "window": 20}))  # окно выросло на 10 % — рост больше допуска
    assert gates.real_cut(gates.cuts_pct(cx(9, 5, 5), BASE_CX))  # окно 22 → 5: реальное сокращение по мере «окно»
    assert gates.real_cut(gates.cuts_pct(cx(9, 3), BASE_CX))  # переоценок 5 → 3


def test_verdict_dev_reasons():
    ok = gates.verdict_dev(1.0, gates.cuts_pct(cx(8, 5), BASE_CX))
    assert ok["passed"] and not ok["why"]
    bad = gates.verdict_dev(3.5, gates.cuts_pct(cx(9, 5), BASE_CX))
    assert not bad["passed"] and len(bad["why"]) == 2


def test_mutation_loss_gate_without_limit_is_caught(monkeypatch):
    assert not gates.verdict_dev(10.0, gates.cuts_pct(cx(8, 5), BASE_CX))["passed"]
    monkeypatch.setattr(gates, "gate_loss", lambda x: True)
    assert gates.verdict_dev(10.0, gates.cuts_pct(cx(8, 5), BASE_CX))["passed"]  # мутант действует; честный тест выше падает на нём


# ---- выбор и ворота full ------------------------------------------------------------------------------------------------------------------------------------------
def pool() -> list:
    """X: меньше оценок (35), full 0,60 — не проходит цель 0,50; Y: 40 оценок, full 0,45 — проходит; Z: 40 оценок, но М17 dev хуже; W: не допущена (потеря 5 %)."""
    return [cand("X", 7, 5, 0.300), cand("Y", 8, 5, 0.302), cand("Z", 8, 5, 0.310), cand("W", 5, 3, 0.290, loss=5.0)]


FULL = {"X": 0.60, "Y": 0.45, "Z": 0.40, "W": 0.10}
TARGET = 0.50


def test_choose_takes_fewest_estimates_then_goes_by_full_gate_only():
    r = gates.choose(pool(), lambda c: FULL[c["id"]], TARGET)
    assert r["winner"] == "Y" and [t["id"] for t in r["tried"]] == ["X", "Y"]  # X отвергнута воротами full, Y принята; Z и W full не считался


def test_choose_ties_by_m17_dev_and_full_not_computed_after_winner():
    seen = []
    r = gates.choose([cand("B", 8, 5, 0.31), cand("A", 8, 5, 0.30)], lambda c: seen.append(c["id"]) or 0.1, TARGET)
    assert r["winner"] == "A" and seen == ["A"]


def test_choose_none_when_every_admitted_fails_full():
    r = gates.choose(pool(), lambda c: 0.9, TARGET)
    assert r["winner"] is None and [t["id"] for t in r["tried"]] == ["X", "Y", "Z"]  # W не допущена на dev — full ей не считается


def test_mutation_full_gate_disabled_is_caught(monkeypatch):
    honest = gates.choose(pool(), lambda c: FULL[c["id"]], TARGET)["winner"]
    monkeypatch.setattr(gates, "full_ok", lambda m, t: True)
    mutant = gates.choose(pool(), lambda c: FULL[c["id"]], TARGET)["winner"]
    assert honest == "Y" and mutant == "X" and honest != mutant  # отличие результата — признак, по которому тест ловит мутанта


def test_mutation_selection_by_full_is_caught(monkeypatch):
    honest = gates.choose(pool(), lambda c: FULL[c["id"]], TARGET)["winner"]
    full_map = {"X": 0.60, "Y": 0.45, "Z": 0.40}
    monkeypatch.setattr(gates, "rank_key", lambda c: (full_map[c["id"]],))  # порядок по full вместо dev
    mutant = gates.choose(pool(), lambda c: FULL[c["id"]], TARGET)["winner"]
    assert honest == "Y" and mutant == "Z" and honest != mutant


def test_rank_key_does_not_read_full():
    c = cand("Q", 8, 5, 0.3)
    assert "m17_full" not in c and gates.rank_key(c) == (40, 0.3)  # ключ строится без полей full: мутант, читающий m17_full, упал бы с KeyError


def test_full_computed_only_for_admitted_ones_in_order():
    seen = []
    gates.choose(pool(), lambda c: seen.append(c["id"]) or 0.9, TARGET)
    assert seen == ["X", "Y", "Z"]


def test_targets_are_owner_numbers():
    assert S.TARGET == {"HJ1": 0.480, "HJ5": 0.740} and S.LOSS_MAX_PCT == 3.0


# ---- лестница и меры -----------------------------------------------------------------------------------------------------------------------------------------------
def test_every_step_keeps_jump_and_axes_are_declared():
    for cell, steps in S.CAND.items():
        for k, (ax, _, up) in steps.items():
            assert S.cfg_of(cell, [k]).jump is True and "jump" not in up and ax in "RWPS", (cell, k)
        for ax in S.COMBO_AXES[cell]:
            assert any(v[0] == ax for v in steps.values())


def test_complexity_known_answers_base_and_steps():
    c1, c5 = S.complexity(S.BASE["HJ1"], "KL0"), S.complexity(S.BASE["HJ5"], "KL1")
    assert (c1["params"], c1["reest"], c1["estimates"], c1["window"]) == (5, 3, 15, 22)
    assert (c5["params"], c5["reest"], c5["estimates"], c5["window"], c5["per_ticker"]) == (9, 5, 45, 22, 6)
    assert S.complexity(S.cfg_of("HJ1", ["R3"]), "KL0")["reest"] == 2 and S.complexity(S.cfg_of("HJ1", ["R9"]), "KL0")["reest"] == 1
    assert S.complexity(S.cfg_of("HJ1", ["DJ"]), "KL0")["params"] == 4 and S.complexity(S.cfg_of("HJ1", ["DJ"]), "KL0")["window"] == 1
    assert S.complexity(S.cfg_of("HJ5", ["P1"]), "KL1")["params"] == 4 and S.complexity(S.cfg_of("HJ5", ["S1"]), "KL0")["params"] == 5


def test_series_file_names_carry_window():
    assert S.series_path("HJ1", "R3", "dev").name == "UPR11.HJ1.R3.dev.parquet" and ".full." in S.series_path("HJ5", "P3", "full").name


@pytest.mark.parametrize("cell", ["HJ1", "HJ5"])
def test_kls_of_sigma_inside_has_no_calibration_layer(cell):
    assert S.kls_of(S.BASE["HJ1"]) == ("KL0",) and "KL1" in S.kls_of(S.BASE["HJ5"])
