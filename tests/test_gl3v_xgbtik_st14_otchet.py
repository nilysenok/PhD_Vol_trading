"""xgbtik st14 (круг 6, Т18): форма Т2с45 = exp(ŷ + 0,45·s²-обуч) — известный ответ; одиннадцать форм в dev-оценке и в открытии (`--formy`); сводка не теряет пары Т2с45;
справки T18g_0, T18gp_0 — в `otchet_odnost.SPRAVKA` (в выбор картин не входят); обёртки регистрируют имена круга 6 до единых команд.
Мутанты (копия пакета): c перепутано (0,45 ↔ 0,54), s²-вал вместо s²-обуч, c применён к s, не к s²; `--formy` не знает новой формы; сводка осталась на десяти формах;
справки выпали из `SPRAVKA` (обе и по одной).
"""
from __future__ import annotations

import math

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, make, table
from test_gl3v_xgbtik_st11_forms import CTXCLS, FORMS10, ROWS, M0, OD, P0, V0, ten, want  # noqa: F401  (фикстуры: формы и словари возвращаются как были)
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, ocenka as O0, otchet_tablicy, otchet_vybor, st9_forms, st9_ocenka, st11_ocenka
from models_v2.gl3v.xgbtik import st14_forms, st14_ocenka, st14_otchet, st14_stages

FORMS11 = FORMS10 + ("T2c45",)
OLD_C = {"T2c15": 0.15, "T2c20": 0.20, "T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40, "T2a": 0.50, "T2p": 0.25}
NEW0 = ("T18g_0", "T18gp_0")


@pytest.fixture
def eleven(ten):  # noqa: F811
    """Одиннадцать форм включены на время теста (формы, обёртки ocenka и словари возвращает фикстура `ten` → `eight`)."""
    st14_forms.enable()


def test_forms11_order_and_idempotent_enable(eleven):
    assert st14_forms.FORMS11 == FORMS11 and st14_forms.C_NEW == {"T2c45": 0.45}
    assert O0.FORMS == M0.FORMS == P0.FORMS == otchet_tablicy.FORMS == FORMS11
    fr = O0.form_frames(ROWS)  # s2_v в строках нет: T2v не строится, остальные — по порядку FORMS
    assert list(fr) == [f for f in FORMS11 if f != "T2v"]
    st14_forms.enable()  # повторное включение не плодит обёртки и не меняет результат
    assert list(O0.form_frames(ROWS)) == list(fr) and O0.form_frames._st14 and O0.form_frames._st11 and O0.form_frames._st9


def test_default_forms_without_enable():
    assert "T2c45" not in O0.FORMS and "T2c45" not in O0.form_frames(ROWS)


def test_t2c45_known_answer_and_old_forms_unchanged(eleven):
    fr = O0.form_frames(ROWS)
    assert list(fr["T2c45"]["f"]) == pytest.approx(want(0.45), rel=1e-12) and want(0.45)[0] != pytest.approx(want(0.54)[0])
    assert list(fr["T2c45"]["f"]) != pytest.approx(list(fr["T2a"]["f"])) and list(fr["T2c45"]["f"]) != pytest.approx(list(fr["T2p"]["f"]))
    assert want(0.45)[0] != pytest.approx(math.exp(0.3 + 0.45 * 0.2))  # не s²-вал
    for name, c in OLD_C.items():
        assert list(fr[name]["f"]) == pytest.approx(want(c), rel=1e-12)
    assert list(fr["T2b"]["f"]) == pytest.approx([math.exp(y + s / 2) for y, s in zip(ROWS["yhat"], ROWS["s2_val"])], rel=1e-12)


def test_t2c45_bitwise_equal_shifted():
    import numpy as np
    rng = np.random.default_rng(5)
    n = 3000
    rows = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=n), "ticker": "X", "rv": rng.lognormal(size=n), "yhat": rng.normal(0, 1, n), "s2_tr": rng.uniform(0, 2, n)})
    out = st9_forms.shifted(rows, 0.45)["f"].to_numpy()
    assert np.array_equal(out, np.clip(np.exp(rows["yhat"] + 0.45 * rows["s2_tr"]), consts.EPS, None).to_numpy())


def test_dev_eleven_forms_known_answer_and_ocenka_writes_eleven(tmp_path, eleven, monkeypatch):
    for name, c in {**OLD_C, "T2c45": 0.45}.items():
        monkeypatch.setitem(O.SHIFT, name, c * O.S2TR)
    O.make_stage(tmp_path, "T1")
    res = {(h, f, m): v for _, h, f, m, v in st9_ocenka.evaluate(["T1"], tmp_path)}
    assert {f for _, f, _ in res} == set(FORMS11) - {"T2v"} and O0.FORMS == FORMS11
    for h in (1, 5, 22):
        assert abs(res[(h, "T2c45", "M17")] - O.m17(O.brute(1.0, "T2c45", "dev"))) < 1e-12
    real = st9_ocenka.evaluate
    monkeypatch.setattr(st9_ocenka, "evaluate", lambda stages, root=tmp_path: real(stages, root))
    monkeypatch.setattr(st14_ocenka, "DOC", tmp_path)
    monkeypatch.setitem(consts.STAGES, "T1", consts.STAGES["T1"])
    st14_ocenka.main(["--stupen", "T1"])
    got = pd.read_csv(tmp_path / "OCENKA_dev_11form_T1.csv")
    assert {"T2c45", "T2c40", "T2c15"} <= set(got["forma"]) and set(got["metrika"]) >= {"M17", "D1", "M16_bez_IRAO"} and "god_2019" not in set(got["metrika"])
    assert st14_ocenka.out_path(None).name == "OCENKA_dev_11form.csv" and st14_ocenka.out_path("A,B").name == "OCENKA_dev_11form_A+B.csv"


def flow(tmp_path, cells_dir, monkeypatch, pkg=None):
    """Открыть T1 в форме Т2с45 (круг 1) и выполнить сводку: (коды возврата, пары POPYTKI, пары VSE_PARY или None)."""
    ctx, _ = make(CTXCLS, tmp_path, cells_dir)
    mods = (P0, st14_otchet) if pkg is None else (H.mod(pkg, "otchet_popytki"), H.mod(pkg, "st14_otchet"))
    monkeypatch.setattr(mods[0], "Ctx", lambda: ctx)
    codes = [mods[1].main(["--otkryt", "--stupeni", "T1", "--formy", "T2c45", "--krug", "1", "--da", DA])]
    pairs = [(r["stupen"], r["forma"]) for r in P0.read_table(ctx.popytki)] if ctx.popytki.exists() else []
    if codes[0] == 0:
        codes.append(mods[1].main(["--svodka"]))
    vse = ctx.doc / "svodka/VSE_PARY.csv"
    return codes, pairs, [(r["stupen"], r["forma"]) for r in table(vse)] if vse.exists() else None


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells14")
    O.make_stage(root, "T1")
    return root


@pytest.fixture
def shifts(monkeypatch):
    monkeypatch.setitem(O.SHIFT, "T2c45", 0.45 * O.S2TR)


def test_otkryt_formy_opens_only_t2c45_and_svodka_keeps_it(tmp_path, cells, eleven, shifts, monkeypatch):
    codes, pairs, vse = flow(tmp_path, cells, monkeypatch)
    assert codes == [0, 0] and pairs == [("T1", "T2c45")] and vse == pairs  # svodka прочла одиннадцать форм: пара из POPYTKI на месте


def test_formy_refusals_write_nothing(tmp_path, cells, eleven, shifts, monkeypatch, capsys):
    ctx, _ = make(P0, tmp_path, cells)
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    base = ["--stupeni", "T1", "--krug", "1", "--da", DA]
    for argv, text in [(["--otkryt", "--formy", "T2c99"] + base, "T2c99"), (["--otkryt", "--formy", ""] + base, "неизвестные формы"),
                       (["--otkryt", "--formy"] + base, "без списка"), (["--check", "--formy", "T2c45", "--krug", "1"], "только с --otkryt")]:
        assert st14_otchet.main(argv) == 2 and text in capsys.readouterr().out
    assert not ctx.popytki.exists() and not ctx.prosmotry.exists() and not ctx.krug_dir(1).exists()


@pytest.mark.parametrize("old,new", [
    ('C_NEW = {"T2c45": 0.45}', 'C_NEW = {"T2c45": 0.54}'),  # c перепутано
    ("st9_forms.shifted(rows, c)", 'st9_forms.shifted(rows.assign(s2_tr=rows["s2_val"]), c)'),  # s²-вал вместо s²-обуч
    ("st9_forms.shifted(rows, c)", 'st9_forms.shifted(rows.assign(s2_tr=rows["s2_tr"] ** 0.5), c)')])  # c применён к s, а не к s²
def test_form_mutants_caught(tmp_path, old, new):
    pkg = H.mutant(tmp_path, "st14_forms.py", old, new)
    H.mod(pkg, "st14_forms").enable()
    got = H.mod(pkg, "ocenka").form_frames(ROWS)
    assert list(got["T2c45"]["f"]) != pytest.approx(want(0.45), rel=1e-12)


def test_otchet_mutants_caught(tmp_path, cells, eleven, shifts, monkeypatch):
    ok = flow(tmp_path / "ok", cells, monkeypatch)
    assert ok[0] == [0, 0] and ok[2] == ok[1]
    for i, (old, new) in enumerate([("otchet_svodka.register_all = st14_register_all", "pass"),  # сводка осталась на десяти формах
                                    ("if f not in st14_forms.FORMS11", "if f not in st14_forms.st11_forms.FORMS10")]):  # `--formy` не знает новой формы
        src = H.mutant(tmp_path / f"m{i}", "st14_otchet.py", old, new)
        try:
            bad = flow(tmp_path / f"bad{i}", cells, monkeypatch, src)
        except Exception as e:  # сводка на десяти формах: у пары T2c45 нет рядов — падение тоже «поймано»
            bad = ("упало", type(e).__name__)
        assert bad != ok, (i, old)


def picks(mod) -> tuple:
    hs = (1, 5, 22)
    t = {(w, h): 1.0 for w in M0.WINDOWS for h in hs}

    def cand(stage, fact, dev):
        return V0.Cand((stage, "exp"), 25, {h: dev for h in hs}, {(w, h): fact for w in M0.WINDOWS for h in hs})

    cs = [cand(s, 0.90, 0.30) for s in NEW0 + ("T17o_0", "T16s_0")] + [cand("T18g_5", 1.04, 0.31), cand("T12_18g", 1.02, 0.32), cand("T12_18gp", 1.03, 0.33)]
    return mod.pick_a(cs, t).key[0], {h: c.key[0] for h, c in mod.pick_b(cs, t).items()}


def test_new_reference_stages_in_list_note_and_out_of_selection():
    assert set(NEW0) <= set(OD.SPRAVKA) and set(OD.SPRAVKA) >= {"T13_0", "T15_0", "T15j_0", "T16q_0", "T16s_0", "T16r_0", "T17l_0", "T17p_0", "T17o_0"}  # прежние справки на месте
    assert [OD.note(s) for s in NEW0] == ["справка: опора без деревьев"] * 2
    assert [OD.note(s) for s in ("T18g_5", "T12_18g", "T18gp_5", "T12_18gp", "T18g12_5", "T12_18g12", "T18gp12_5", "T12_18gp12")] == [""] * 8
    assert picks(OD) == ("T12_18g", {1: "T12_18g", 5: "T12_18g", 22: "T12_18g"})  # справки точнее всех (мера 0) в выбор не вошли


@pytest.mark.parametrize("new", ["", ' + ("T18gp_0",)', ' + ("T18g_0",)'])
def test_selection_mutants_caught(tmp_path, new):
    bad = picks(H.mod(H.mutant(tmp_path, "otchet_odnost.py", ' + ("T18g_0", "T18gp_0")', new), "otchet_odnost"))
    assert bad != picks(OD) and (bad[0] in NEW0 or any(v in NEW0 for v in bad[1].values()))


def test_wrappers_register_round6_names_and_eleven_forms(registered, monkeypatch):
    from models_v2.gl3v.xgbtik import ocenka, otchet_svodka, st11_otchet
    monkeypatch.setattr(otchet_svodka, "register_all", otchet_svodka.register_all)
    for s in list(st14_stages.ST14):
        consts.STAGES.pop(s, None)
    assert st14_otchet.main(["--formy", "T2c45"]) == 2  # отказ по формам (--formy без --otkryt): ничего не открыто, регистрации нет
    assert otchet_svodka.register_all is not st14_otchet.st14_register_all
    monkeypatch.setattr(st14_otchet.otchet_run, "main", lambda argv: 7)  # дальше — только проверка, что обёртка поставила свой регистратор до запуска отчёта
    monkeypatch.setattr(st14_otchet.st6_otchet, "precheck", lambda argv: None)
    assert st14_otchet.main(["--svodka"]) == 7 and otchet_svodka.register_all is st14_otchet.st14_register_all
    for s in list(st14_stages.ST14):
        consts.STAGES.pop(s, None)
    st14_otchet.st14_register_all()
    assert all(s in consts.STAGES for s in st14_stages.ST14) and tuple(ocenka.FORMS) == st14_forms.FORMS11 and len(st14_forms.FORMS11) == 11
    assert otchet_vybor.n_inputs("T18gp_5") == 25 and otchet_vybor.n_inputs("T12_18gp12") == 14 and st11_otchet.take_formy is not st14_otchet.take_formy


def test_ocenka_wrapper_registers_round6_before_evaluate(registered, monkeypatch):
    seen = {}
    monkeypatch.setattr(st9_ocenka, "evaluate", lambda stages, root=None: seen.update(stages=list(stages), names=[s in consts.STAGES for s in st14_stages.ST14], forms=tuple(O0.FORMS)) or [])
    monkeypatch.setattr(st14_ocenka, "DOC", __import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    for s in list(st14_stages.ST14):
        consts.STAGES.pop(s, None)
    st14_ocenka.main(["--stupen", "T18g_0"])
    assert seen == {"stages": ["T18g_0"], "names": [True] * 10, "forms": FORMS11}
    assert st11_ocenka.main is not st14_ocenka.main
