"""W2-INFRA-T: разбор манифеста команды W2 (`w1_reg_w2.rows_roles`; W2_INFRA.md разд. 1а): известные ответы и отказы по ролям, kind, факторному плану (cell/set/c00/factors), refit, aux, seeds, abl.
Чистая функция — без переключения волны и без файлов; плюс один сквозной тест через `register` (поля попадают в `roles` ключа). Модуль под тестом — `RG.W2` (боевой или копия из `W1_MUT_DIR`)."""
import json
import os

import pytest
from w1_reg_common import RG, chk, dump, reg, rewrite_reg, team
from w1_reg_common import world as w1world

W2 = RG.W2
PLAN_LINE = "W2-N: base_n=933 base_nw=3571 res=20 res_w=40 rmax=12\n"


def row(i, **kw):
    return dict(id=i, name="имя " + i, formula="ф", params="п", status="зарегистрирована", **kw)


def man(rows, **top):
    return dict(team="X", card_sha256="0" * 64, rows=rows, **top)


def run(x, rows, **top):
    return W2.rows_roles(man(rows, **top), "sha", x)


FACT = ["фактор А", "фактор Б"]
CELLS_I = [row("I1", cell="11"), row("I2", role="fac", cell="10"), row("I3", role="fac", cell="01"), row("I4", role="fac", cell="00"), row("I5", role="fac", cell="add")]
G_BASE = [row("G1", role="main"), row("G2", role="ablx", kind="off")]


# ---- известные ответы ----
def test_known_h_minimal_and_roles_mapping():
    rows, note, sha, roles = run("H", [row("H1"), row("H2", role="ctrl"), row("H3", role="var", base="K2"), row("H4", role="diag", loss="x")], note="н")
    assert [r[0] for r in rows] == ["H1", "H2", "H3", "H4"] and rows[0] == ("H1", "имя H1", "ф", "п", "зарегистрирована") and sha == "sha"
    assert roles == {"H2": "ctrl", "H3": {"role": "var", "base": "K2"}, "H4": {"role": "diag", "loss": "x"}}      # только role -> строка; иначе словарь; строка без доп. полей — нет записи


def test_known_g_ablx_with_kind_and_h_may_have_one_or_none():
    assert run("G", G_BASE)[3] == {"G1": "main", "G2": {"role": "ablx", "kind": "off"}}
    run("H", [row("H1")])
    run("H", [row("H1"), row("H2", role="ablx", kind="retrain")])
    run("H", [row("H1"), row("H2", role="abl", kind="off")])


def test_known_j_refit_by_role_or_field_and_i_factorial_plan():
    assert run("J", [row("J1"), row("J2", role="refit")])[3]["J2"] == "refit"
    run("J", [row("J1", refit="по закрытым"), row("J2", role="ctrl")])
    assert run("I", CELLS_I, factors=FACT)[3]["I5"] == {"role": "fac", "cell": "add"}


def test_known_g_factorial_with_c00_and_with_sets_and_aux_seeds():
    run("G", [row("G1", role="main", cell="11", c00="константа"), row("G2", role="fac", cell="10"), row("G3", role="fac", cell="01"), G_BASE[1] | dict(id="G4")], factors=FACT)
    two_sets = CELLS_I[:4] + [row("I%d" % (6 + k), role="fac", cell=c, set="b") for k, c in enumerate(("11", "10", "01", "00"))] + [CELLS_I[4]]
    run("I", two_sets, factors=FACT)
    run("H", [row("H1", aux=True), row("H2", role="ctrl", part="aux")])
    run("H", [row("H1", seeds=[1, 2, 3], combine="geo"), row("H2", role="ctrl", seeds=[7, 8, 9, 10])])

# ---- отказы ----
def _mut(x, rows, **top):
    return (x, rows, top)


def _g(*extra, **top):
    return _mut("G", [row("G1", role="main", cell="11")] + [G_BASE[1] | dict(id="G9")] + list(extra), factors=FACT, **top)


BAD = {
    "no_main": _mut("H", [row("H1", role="ctrl")]),
    "two_mains": _mut("H", [row("H1"), row("H2", role="main")]),
    "dup_id": _mut("H", [row("H1"), row("H1", role="ctrl")]),
    "g_without_ablx": _mut("G", [row("G1")]),
    "g_two_ablx": _mut("G", G_BASE + [row("G3", role="ablx", kind="off")]),
    "h_two_ablx": _mut("H", [row("H1"), row("H2", role="ablx", kind="off"), row("H3", role="ablx", kind="off")]),
    "abl_without_kind": _mut("H", [row("H1"), row("H2", role="abl")]),
    "ablx_without_kind": _mut("G", [row("G1"), row("G2", role="ablx")]),
    "j_without_refit": _mut("J", [row("J1"), row("J2", role="ctrl")]),
    "j_two_refit": _mut("J", [row("J1"), row("J2", role="refit"), row("J3", role="refit")]),
    "j_refit_role_and_field": _mut("J", [row("J1", refit="x"), row("J2", role="refit")]),
    "h_refit_role": _mut("H", [row("H1"), row("H2", role="refit")]),
    "h_refit_field": _mut("H", [row("H1", refit="x")]),
    "aux_without_part": _mut("H", [row("H1", aux=True), row("H2", role="ctrl")]),
    "aux_not_bool": _mut("H", [row("H1"), row("H2", role="ctrl", aux="да")]),
    "seeds_two": _mut("H", [row("H1", seeds=[1, 2])]),
    "seeds_duplicates": _mut("H", [row("H1", seeds=[1, 1, 2])]),
    "seeds_bool": _mut("H", [row("H1", seeds=[True, 2, 3])]),
    "seeds_not_list": _mut("H", [row("H1", seeds="1,2,3")]),
    "combine_without_seeds": _mut("H", [row("H1", combine="geo")]),
    "combine_unknown": _mut("H", [row("H1", seeds=[1, 2, 3], combine="median")]),
    "abl_field": _mut("H", [row("H1", abl="S-RCK")]),
    "unknown_field": _mut("H", [row("H1", zz="1")]),
    "unknown_role": _mut("H", [row("H1", role="boss")]),
    "unknown_kind": _mut("G", [row("G1"), row("G2", role="ablx", kind="x")]),
    "unknown_cell": _mut("G", [row("G1", cell="11"), G_BASE[1] | dict(id="G2"), row("G3", role="fac", cell="9")], factors=FACT),
    "unknown_part": _mut("H", [row("H1", part="zz")]),
    "empty_str_field": _mut("H", [row("H1", base=" ")]),
    "cell_on_ctrl": _g(row("G3", role="fac", cell="10"), row("G4", role="fac", cell="01"), row("G5", role="ctrl", cell="00")),      # набор полон, но клетка 00 — у роли ctrl
    "cell_on_var": _g(row("G3", role="fac", cell="10"), row("G4", role="fac", cell="01"), row("G5", role="var", cell="00")),
    "main_cell_not_11": _mut("G", [row("G1", cell="10"), G_BASE[1] | dict(id="G2"), row("G3", role="fac", cell="11"), row("G4", role="fac", cell="01"), row("G5", role="fac", cell="00")], factors=FACT),
    "cell_duplicate": _g(row("G3", role="fac", cell="10"), row("G4", role="fac", cell="10"), row("G5", role="fac", cell="01"), row("G6", role="fac", cell="00")),
    "cell_missing_00": _g(row("G3", role="fac", cell="10"), row("G4", role="fac", cell="01")),
    "cell_missing_10": _g(row("G3", role="fac", cell="01"), row("G4", role="fac", cell="00")),
    "c00_and_cell_00": _mut("G", [row("G1", cell="11", c00="x")] + [G_BASE[1] | dict(id="G2"), row("G3", role="fac", cell="10"), row("G4", role="fac", cell="01"), row("G5", role="fac", cell="00")], factors=FACT),
    "second_set_incomplete": _mut("I", CELLS_I + [row("I6", role="fac", cell="11", set="b"), row("I7", role="fac", cell="10", set="b")], factors=FACT),
    "no_factors": _mut("I", CELLS_I),
    "factors_one": _mut("I", CELLS_I, factors=["а"]),
    "factors_not_str": _mut("I", CELLS_I, factors=["а", 5]),
    "factors_in_h": _mut("H", [row("H1", cell="11"), row("H2", role="fac", cell="10"), row("H3", role="fac", cell="01"), row("H4", role="fac", cell="00")], factors=FACT),
    "factors_in_h_without_cells": _mut("H", [row("H1")], factors=FACT),
    "i_without_cells": _mut("I", [row("I1"), row("I2", role="ctrl")], factors=FACT),
    "i_without_add": _mut("I", CELLS_I[:4], factors=FACT),
    "i_add_only_in_set": _mut("I", CELLS_I[:4] + [row("I%d" % (6 + k), role="fac", cell=c, set="b") for k, c in enumerate(("11", "10", "01", "00", "add"))], factors=FACT),      # add есть, но только в наборе b
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_manifest_refusals(name):
    x, rows, top = BAD[name]
    with pytest.raises(SystemExit):
        run(x, rows, **top)


# ---- сквозной: поля манифеста доходят до roles ключа, роли проверяются и в check ----
def test_register_passes_w2_fields_into_key_roles_and_check_keeps_them(tmp_path):
    p = tmp_path / "W2_STAT_PLAN.md"
    p.write_text(PLAN_LINE, encoding="utf-8")
    w = w1world(tmp_path)
    cp = {"S.RR.registered": dict(n=885, n_wide=3475), "S.W1.Z.registered": dict(n=933, n_wide=3571, rows=1)}
    w["ckpt"].write_text(dump(cp), encoding="utf-8")
    RG.use_wave("W2", p)
    try:
        kw = team(w, "G", ["G1", "G2"])
        rewrite_reg(kw, lambda m: [m["rows"][0].update(role="main", seeds=[1, 2, 3], combine="geo"), m["rows"][1].update(role="ablx", kind="off")])
        reg(kw)
        k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W2.G.registered"]
        assert k["roles"] == {"G1": {"role": "main", "seeds": [1, 2, 3], "combine": "geo"}, "G2": {"role": "ablx", "kind": "off"}}
        assert chk(kw) == []
        rewrite_reg(kw, lambda m: m["rows"][1].update(kind="retrain"))            # манифест изменён после регистрации -> check видит (sha REG.json и roles)
        assert chk(kw) != []
        bad = team(w, "H", ["H1", "H2"])
        rewrite_reg(bad, lambda m: m["rows"][0].update(abl="S-RCK"))
        before = (bad["ckpt"].read_bytes(), bad["trials"].read_bytes())
        with pytest.raises(SystemExit):
            reg(bad)
        assert (bad["ckpt"].read_bytes(), bad["trials"].read_bytes()) == before     # отказ манифеста — до записи (№ 174)
    finally:
        if not os.environ.get("W2T_NO_RESET"):
            RG.use_wave("W1")


# ---- W3, команда M (план W3 разд. 2): у main обязательны abl, abl1, amp, amp_form ----
M_MAIN = dict(abl="S-RCK", abl1="X1", amp=0.5, amp_form="geo")


def test_known_m_main_fields_and_roles_mapping():
    roles = run("M", [row("M1", **M_MAIN), row("M2", role="ctrl")])[3]
    assert roles == {"M1": M_MAIN, "M2": "ctrl"}                      # main без role: словарь из полей; строка только с role — строка
    for amp in (0.001, 0.999, "pit"):
        for form in ("geo", "lin"):
            for abl, abl1 in (("K2", "K3"), ("W1-A", "S-RCD")):
                assert run("M", [row("M1", **{**M_MAIN, "amp": amp, "amp_form": form, "abl": abl, "abl1": abl1})])[3]["M1"]["amp"] == amp


def _m(**kw):
    return _mut("M", [row("M1", **{**M_MAIN, **kw}), row("M2", role="ctrl")])


def _no(k):
    return _mut("M", [row("M1", **{a: b for a, b in M_MAIN.items() if a != k})])


M_BAD = {
    "amp_zero": _m(amp=0), "amp_one": _m(amp=1), "amp_float_one": _m(amp=1.0), "amp_negative": _m(amp=-0.2), "amp_above": _m(amp=1.5), "amp_bool": _m(amp=True),
    "amp_string": _m(amp="0.5"), "amp_pit_upper": _m(amp="PIT"), "amp_none": _m(amp=None),
    "form_unknown": _m(amp_form="mean"), "form_empty": _m(amp_form=""),
    "abl_equals_abl1": _m(abl="K2", abl1="K2"), "abl_not_archive": _m(abl="свой ряд"), "abl1_not_archive": _m(abl1="M2"), "abl_not_str": _m(abl=1),
    "missing_abl": _no("abl"), "missing_abl1": _no("abl1"), "missing_amp": _no("amp"), "missing_form": _no("amp_form"),
    "no_fields_at_all": _mut("M", [row("M1"), row("M2", role="ctrl")]),
    "fields_on_ctrl": _mut("M", [row("M1", **M_MAIN), row("M2", role="ctrl", amp=0.3)]),
    "fields_on_abl_row": _mut("M", [row("M1", **M_MAIN), row("M2", role="abl", kind="off", abl="K2")]),
    "k_with_m_fields": _mut("K", [row("K1", **M_MAIN)]), "l_with_m_fields": _mut("L", [row("L1", **M_MAIN)]), "n_with_m_fields": _mut("N", [row("N1", **M_MAIN)]),
    "h_with_m_fields": _mut("H", [row("H1", **M_MAIN)]), "g_with_amp": _mut("G", [row("G1", amp=0.5), row("G2", role="ablx", kind="off")]),
}


@pytest.mark.parametrize("name", sorted(M_BAD))
def test_m_manifest_refusals(name):
    x, rows, top = M_BAD[name]
    with pytest.raises(SystemExit):
        run(x, rows, **top)
