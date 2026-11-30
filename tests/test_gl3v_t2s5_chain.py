"""T2S5: порядок лестниц (50), сочетание K_m (отказ — без измерения с наибольшей одиночной потерей), S1 последним поверх вершины, простейшая по (43), спецификации ступеней по карточке, группы входов h1."""
from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import calc, lad, spec as S


def case(tmp_path, h: int):
    return replace(S.CASES[h], decisions=tmp_path / f"d{h}.json")


def put(C, **acc):
    """acc: id → принята (bool) или (принята, потеря %); решения пишутся в временный файл."""
    for k, v in acc.items():
        a, loss = v if isinstance(v, tuple) else (v, 0.0)
        cfg = C.cfg_of(k) if k in C.cand else (lad.cfg_of(C, k) if k.startswith("K") else C.base_cfg)  # решение сочетания хранит его спецификацию, как `decide`
        reg.save_decision(C.decisions, {"id": k, "accepted": a, "ni": {"loss_pct": loss, "upper90_pct": loss}, "cfg": asdict(cfg)})


def st(C):
    return {r["id"]: r["status"] for r in lad.status(C)}


def test_start_due_steps_are_firsts_of_independent_ladders(tmp_path):
    for h, due in ((1, ["F202", "G80", "D4"]), (5, ["F7", "T300", "R2"]), (22, ["D2", "T40", "R3"])):
        assert lad.next_ids(case(tmp_path, h)) == due


def test_ladder_goes_until_first_refusal_and_stops_only_its_dimension(tmp_path):
    C = case(tmp_path, 1)
    put(C, F202=True, F122=False)
    s = st(C)
    assert s["F23"] == "после остановки не считался" and s["F8"] == "после остановки не считался" and s["G80"] == "к счёту" and s["D4"] == "к счёту"
    assert st(case(tmp_path, 5))["F4"] == "ждёт решения предыдущего"


def test_ladder_specs_change_exactly_one_thing_from_base_and_match_card():
    for h in S.HS:
        b = S.BASE_CFG[h]
        for k, (dim, _, ch) in S.CAND[h].items():
            diff = [f for f in b.__dict__ if getattr(S.CASES[h].cfg_of(k), f) != getattr(b, f)]
            assert len(diff) == 1 and diff[0] in ch, (h, k, diff)
    assert [S.CAND[1][k][0] for k in S.CAND[1]] == ["FEAT"] * 4 + ["TREES"] * 3 + ["DEPTH"] * 2
    assert [S.CASES[5].cfg_of(k).cap for k in ("T300", "T200", "T150")] == [300, 200, 150] and S.CASES[22].cfg_of("D2").depth == 2
    assert S.CASES[1].cfg_of("G30").fixed == 30 and S.CASES[22].cfg_of("R3").refit == 3 and S.CASES[5].cfg_of("R3").refit == 3


def test_base_is_recommended_spec_and_not_changed_by_ladder_state(tmp_path):
    b = {h: S.BASE_CFG[h] for h in S.HS}
    assert (b[1].cols, b[1].depth, b[1].fixed, b[1].refit) == ("ALL", 8, 120, 1) and (b[5].cols, b[5].depth, b[5].cap, b[5].refit) == ("F8", 1, 1000, 1) and (b[22].cols, b[22].depth, b[22].cap, b[22].refit) == ("F1", 3, 51, 2)
    C = case(tmp_path, 5)
    put(C, F7=True)
    assert lad.cfg_of(C, "T300").cols == "F8"  # лестницы независимы от вершин других измерений: ступень строится от базы


def test_combo_all_tips_then_drops_dimension_with_largest_single_loss(tmp_path):
    C = case(tmp_path, 5)
    put(C, F7=(True, 0.1), F4=(False, 2.0), T300=(True, 0.4), T200=(False, 3.0), R2=(True, 0.3), R3=(False, 1.0))
    d = lad.dec(C)
    assert lad.tips(C, d) == {"FEAT": "F7", "TREES": "T300", "REFIT": "R2"}
    nc = lad.next_combo(C, d)
    c = lad.cfg_of(C, "K3")
    assert nc["id"] == "K3" and (c.cols, c.cap, c.refit) == ("F7", 300, 2)
    put(C, K3=False)
    nc = lad.next_combo(C, lad.dec(C))
    assert nc["id"] == "K2" and set(nc["tips"]) == {"FEAT", "REFIT"}  # без TREES: у T300 наибольшая одиночная потеря 0,4
    put(C, K2=False)
    assert lad.next_combo(C, lad.dec(C)) is None  # m < 2: остаются одиночные вершины


def test_combo_not_planned_while_ladders_pending_or_fewer_than_two_tips(tmp_path):
    C = case(tmp_path, 22)
    put(C, D2=True)
    assert lad.next_combo(C, lad.dec(C)) is None
    put(C, T40=False, R3=False)
    assert st(C)["K"].startswith("не требуется") and st(C)["S1"] == "к счёту"


def test_s1_is_last_one_seed_on_vertex_and_from_base_when_nothing_accepted(tmp_path, monkeypatch):
    C = case(tmp_path, 5)
    put(C, F7=(True, 0.1), F4=False, T300=(True, 0.4), T200=False, R2=False)
    assert st(C)["S1"] == "ждёт решения предыдущего"  # K2 ещё не решено
    put(C, K2=True)
    c = lad.cfg_of(C, "S1")
    assert c.seeds == (42,) and (c.cols, c.cap) == ("F7", 300) and lad.vertex(C, lad.dec(C)) == "K2"
    D = case(tmp_path, 1)
    put(D, F202=False, G80=False, D4=False)
    c = lad.cfg_of(D, "S1")
    assert c.seeds == (42,) and (c.cols, c.depth, c.fixed) == ("ALL", 8, 120)
    E = case(tmp_path, 22)
    put(E, D2=True, T40=False, R3=False)
    monkeypatch.setattr(lad, "complexity", lambda C, k, st=(): {"leaves_model": 1.0, "seeds": 3, "features": 1, "n_models": 1})
    assert lad.vertex(E, lad.dec(E)) == "D2" and lad.cfg_of(E, "S1").depth == 2


def test_s1_not_required_when_nothing_accepted_would_repeat_finished_s1(tmp_path):
    """Без принятых ступеней S1 повторила бы завершённую S1 действующей рекомендованной (не повторять завершённые эксперименты): состояние «не требуется», в очереди её нет."""
    C = case(tmp_path, 22)
    put(C, D2=False, T40=False, R3=False)
    assert st(C)["S1"].startswith("не требуется") and "S1" not in lad.next_ids(C)
    D = case(tmp_path, 5)
    put(D, F7=False, T300=False, R2=False)
    assert st(D)["S1"].startswith("не требуется")
    E = case(tmp_path, 1)
    put(E, F202=False, G80=False, D4=True, D3=False)
    assert st(E)["S1"] == "к счёту" and lad.cfg_of(E, "S1").depth == 4  # одна принятая ступень: S1 строится поверх неё и нова


def test_seed_is_declared_42_not_chosen_by_loss():
    import inspect
    from models_v2.gl3v.t2s5.case import Case
    src = inspect.getsource(Case.seed_cfg)
    assert Case.seed_cfg(S.BASE_CFG[5]).seeds == (42,) and "loss" not in src and "min(" not in src


def test_recommended_is_fewest_leaves_then_inputs_then_models(tmp_path, monkeypatch):
    C = case(tmp_path, 5)
    put(C, F7=True, T300=True, R2=True)
    cx = {"REC": {"leaves_model": 800.0, "features": 8, "n_models": 27, "seeds": 3}, "F7": {"leaves_model": 800.0, "features": 7, "n_models": 27, "seeds": 3},
          "T300": {"leaves_model": 600.0, "features": 8, "n_models": 27, "seeds": 3}, "R2": {"leaves_model": 800.0, "features": 8, "n_models": 15, "seeds": 3}}
    assert lad.recommended(C, cx) == "T300"
    cx["T300"]["leaves_model"] = 800.0
    assert lad.recommended(C, cx) == "F7"  # листья равны: меньше входов
    cx["F7"]["features"] = 8
    assert lad.recommended(C, cx) == "R2"  # затем число моделей
    D = case(tmp_path, 22)
    assert lad.recommended(D, {"REC": cx["REC"]}) == "REC"  # принятых нет: действующая остаётся
    cx["REC"]["leaves_model"] = 1.0
    assert lad.recommended(C, cx) == "REC"  # принятые не проще действующей: она остаётся (и при равенстве тоже)


def test_decide_refused_when_not_due_or_not_registered_writes_nothing(tmp_path, monkeypatch):
    C = case(tmp_path, 1)
    with pytest.raises(SystemExit):
        lad.decide(C, "F122")  # не к счёту: предыдущая ступень не решена
    monkeypatch.setattr(reg, "have", lambda h: set())
    with pytest.raises(SystemExit):
        lad.decide(C, "F202")  # нет регистрации и ряда
    assert not C.decisions.exists()


def test_decide_by_spec_uses_all_three_seeds_not_first_mutation_221a(tmp_path, monkeypatch):
    """Мутант «одно зерно вместо среднего» (№ 221 а): набор кадров короче числа зёрен спецификации — решение отказывает до записи."""
    C = case(tmp_path, 5)
    out = tmp_path / "out"
    out.mkdir()
    C = replace(C, out=out)
    for p in C.files("F7", "dev"):
        p.write_bytes(b"x")
    monkeypatch.setattr(reg, "have", lambda h: set(lad.need_ids(C, "F7")))
    monkeypatch.setattr(lad.sel, "raw_frames", lambda files, h: [None])
    with pytest.raises(SystemExit, match="221"):
        lad.decide(C, "F7")
    assert not C.decisions.exists()


def test_input_groups_of_h1_are_declared_sizes_and_nested():
    g = calc.split234()
    assert {k: len(v) for k, v in g.items()} == {"OWN": 23, "IDX": 99, "GLOBAL": 80, "MACRO": 32}
    assert len(set().union(*map(set, g.values()))) == 234  # непересекающиеся группы дают ровно 234 входа
    sizes = {k: len(calc.group_names(k, 1)) for k in ("ALL", "X202", "X122", "X23", "J8")}
    assert sizes == {"ALL": 234, "X202": 202, "X122": 122, "X23": 23, "J8": 8}
    nest = [set(calc.group_names(k, 1)) for k in ("ALL", "X202", "X122", "X23")]
    assert all(b < a for a, b in zip(nest, nest[1:])) and set(calc.group_names("J8", 1)) <= set(calc.full_cols(1))
    assert [len(calc.group_names(k, 5)) for k in ("F8", "F7", "F4", "F3", "F1")] == [8, 7, 4, 3, 1]
    assert calc.group_names("F4", 5) == ["rv_d0", "rv_w0", "rv_m0", "jump"] and "jump_annualized" not in calc.group_names("F7", 5)
