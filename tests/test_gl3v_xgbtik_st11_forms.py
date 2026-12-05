"""xgbtik st11: формы Т2с15 и Т2с20 = exp(ŷ + c·s²-обуч), c = 0,15 / 0,20 — известный ответ; десять форм в dev-оценке и в открытии (`--formy`); сводка (`--svodka`) не теряет
пары Т2с15 / Т2с20; прежние формы и значения не меняются; справки T16q_0, T16s_0, T16r_0 — в `otchet_odnost.SPRAVKA` (в выбор картин не входят).
Мутанты (копия пакета): c перепутаны (0,15 ↔ 0,20), s²-вал вместо s²-обуч, c применён к s, не к s²; сводка осталась на восьми формах; `--formy` не знает новых форм;
справки выпали из `SPRAVKA` (все три и по одной).
"""
from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, make, table  # noqa: F401
from test_gl3v_xgbtik_st9_forms import ROWS, eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.xgbtik import consts, ocenka as O0, otchet_metrika as M0, otchet_odnost as OD, otchet_popytki as P0, otchet_svodka as S0, otchet_tablicy
from models_v2.gl3v.xgbtik import otchet_vybor as V0, st9_forms, st9_ocenka, st11_forms, st11_ocenka, st11_otchet

CTXCLS = types.SimpleNamespace(Ctx=P0.Ctx)  # класс контекста до подмены P0.Ctx в тесте
C2 = {"T2c15": 0.15, "T2c20": 0.20}
FORMS10 = ("exp", "T2a", "T2b", "T2p", "T2v", "T2c15", "T2c20", "T2c30", "T2c35", "T2c40")


@pytest.fixture
def ten(eight, monkeypatch):  # noqa: F811
    """Десять форм включены на время теста; формы, обёртки ocenka, подмена `register_all` сводки и словари ступеней (consts.STAGES, число входов, ST2 — их
    дополняет `st11_otchet.main` через register) возвращаются как были: прочие тесты их не видят."""
    from models_v2.gl3v.xgbtik import st2_stages
    monkeypatch.setattr(S0, "register_all", S0.register_all)
    dicts = (consts.STAGES, V0.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    st11_forms.enable()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def want(c):
    return [math.exp(y + c * s) for y, s in zip(ROWS["yhat"], ROWS["s2_tr"])]


def test_forms10_order_and_default_unchanged(ten):
    assert st11_forms.FORMS10 == FORMS10
    assert O0.FORMS == M0.FORMS == P0.FORMS == otchet_tablicy.FORMS == FORMS10
    fr = O0.form_frames(ROWS)  # s2_v в строках нет: T2v не строится, остальные — по порядку FORMS
    assert list(fr) == [f for f in FORMS10 if f != "T2v"]
    st11_forms.enable()  # повторное включение не плодит обёртки и не меняет результат
    assert list(O0.form_frames(ROWS)) == list(fr)
    assert O0.form_frames._st11 and O0.form_frames._st9


def test_default_forms_without_enable():
    assert "T2c15" not in O0.FORMS and "T2c15" not in O0.form_frames(ROWS) and "T2c20" not in O0.form_frames(ROWS)


def test_known_answer_and_old_forms_unchanged(ten):
    fr = O0.form_frames(ROWS)
    for name, c in C2.items():
        assert list(fr[name]["f"]) == pytest.approx(want(c), rel=1e-12)
    assert want(0.15)[0] != pytest.approx(want(0.20)[0]) and want(0.15)[0] != pytest.approx(math.exp(0.3 + 0.15 * 0.2))  # не s²-вал
    for name, c in {"T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40, "T2a": 0.50, "T2p": 0.25}.items():
        assert list(fr[name]["f"]) == pytest.approx(want(c), rel=1e-12)
    assert list(fr["exp"]["f"]) == pytest.approx(list(np.clip(np.exp(ROWS["yhat"]), consts.EPS, None)), rel=1e-12)
    assert list(fr["T2b"]["f"]) == pytest.approx([math.exp(y + s / 2) for y, s in zip(ROWS["yhat"], ROWS["s2_val"])], rel=1e-12)


def test_new_forms_bitwise_equal_t2p_and_t2a_at_their_c(ten):  # тождество: c = 0,25 → Т2п, c = 0,50 → Т2а (общая функция `shifted`)
    rng = np.random.default_rng(3)
    n = 4000
    rows = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=n), "ticker": "X", "rv": rng.lognormal(size=n), "yhat": rng.normal(0, 1, n),
                         "s2_tr": rng.uniform(0, 2, n), "s2_val": rng.uniform(0, 2, n)})
    fr = O0.form_frames(rows)
    for name, c in (("T2p", 0.25), ("T2a", 0.50)):
        assert np.array_equal(st9_forms.shifted(rows, c)["f"].to_numpy(), fr[name]["f"].to_numpy())
    for name, c in C2.items():
        assert np.array_equal(fr[name]["f"].to_numpy(), np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), consts.EPS, None).to_numpy())


def test_dev_ten_forms_known_answer_and_old_forms_unchanged(tmp_path, ten, monkeypatch):
    """Dev-оценка: М17 форм Т2с15 / Т2с20 — независимым перебором (сдвиг c·s²-обуч); значения прежних форм — те же, что без них."""
    for name, c in {**C2, "T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40}.items():
        monkeypatch.setitem(O.SHIFT, name, c * O.S2TR)
    monkeypatch.setitem(O.SHIFT, "T2p", 0.25 * O.S2TR)
    O.make_stage(tmp_path, "T1")
    res = {(h, f, m): v for _, h, f, m, v in st9_ocenka.evaluate(["T1"], tmp_path)}
    assert {f for _, f, _ in res} == set(FORMS10) - {"T2v"} and O0.FORMS == FORMS10
    for h in (1, 5, 22):
        for name in C2:
            assert abs(res[(h, name, "M17")] - O.m17(O.brute(1.0, name, "dev"))) < 1e-12
        m = M0.pair_metrics(M0.read_rows("T1", h, tmp_path, strict=False))  # отчёт круга: те же формы на full и 2019
        for name in C2:
            assert abs(m[name]["dev"] - res[(h, name, "M17")]) < 1e-12
            assert abs(m[name]["full"] - O.m17(O.brute(1.0, name, "full"))) < 1e-12 and abs(m[name]["t19"] - O.m17(O.brute(1.0, name, "2019"))) < 1e-12
    O0.FORMS = ("exp", "T2a", "T2b", "T2p")
    res4 = {(h, f, m): v for h in (1, 5, 22) for f, m, v in O0.metrics(O0.read_stage("T1", h, O0.DEV["years"], O0.DEV["tmax"], tmp_path, strict=False), O0.DEV)}
    assert all(res4[k] == res[k] for k in res4) and len(res4) < len(res)


def test_st11_ocenka_writes_ten_forms(tmp_path, ten, monkeypatch):
    O.make_stage(tmp_path, "T1")
    real = st9_ocenka.evaluate  # root=CELLS в сигнатуре вычислен при импорте: подменяем сам evaluate
    monkeypatch.setattr(st9_ocenka, "evaluate", lambda stages, root=tmp_path: real(stages, root))
    monkeypatch.setattr(st11_ocenka, "DOC", tmp_path)
    monkeypatch.setitem(consts.STAGES, "T1", consts.STAGES["T1"])
    st11_ocenka.main(["--stupen", "T1"])
    got = pd.read_csv(tmp_path / "OCENKA_dev_10form_T1.csv")
    assert {"T2c15", "T2c20", "T2c30", "T2c35", "T2c40"} <= set(got["forma"]) and set(got["metrika"]) >= {"M17", "D1", "M16_bez_IRAO"}
    assert not any(str(m).endswith("2019") for m in got["metrika"]) and "god_2019" not in set(got["metrika"])  # 2019 в dev не выдаётся
    assert st11_ocenka.out_path(None).name == "OCENKA_dev_10form.csv" and st11_ocenka.out_path("A,B").name == "OCENKA_dev_10form_A+B.csv"


def flow(tmp_path, cells_dir, monkeypatch, pkg=None):
    """Открыть T1 в формах Т2с15 / Т2с20 (круг 1) и выполнить сводку: (коды возврата, пары POPYTKI, пары VSE_PARY или None)."""
    ctx, _ = make(CTXCLS, tmp_path, cells_dir)
    mods = (P0, st11_otchet) if pkg is None else (H.mod(pkg, "otchet_popytki"), H.mod(pkg, "st11_otchet"))
    monkeypatch.setattr(mods[0], "Ctx", lambda: ctx)
    codes = [mods[1].main(["--otkryt", "--stupeni", "T1", "--formy", "T2c15,T2c20", "--krug", "1", "--da", DA])]
    pairs = [(r["stupen"], r["forma"]) for r in P0.read_table(ctx.popytki)] if ctx.popytki.exists() else []
    if codes[0] == 0:
        codes.append(mods[1].main(["--svodka"]))
    vse = ctx.doc / "svodka/VSE_PARY.csv"
    return codes, pairs, [(r["stupen"], r["forma"]) for r in table(vse)] if vse.exists() else None


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells11")
    O.make_stage(root, "T1")
    return root


@pytest.fixture
def shifts(monkeypatch):
    for name, c in C2.items():
        monkeypatch.setitem(O.SHIFT, name, c * O.S2TR)


def test_otkryt_formy_opens_only_new_pairs_and_svodka_keeps_them(tmp_path, cells, ten, shifts, monkeypatch):
    codes, pairs, vse = flow(tmp_path, cells, monkeypatch)
    assert codes == [0, 0] and pairs == [("T1", "T2c15"), ("T1", "T2c20")] and vse == pairs  # svodka прочла десять форм: пары из POPYTKI на месте


def test_formy_refusals_write_nothing(tmp_path, cells, ten, shifts, monkeypatch, capsys):
    ctx, _ = make(P0, tmp_path, cells)
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    base = ["--stupeni", "T1", "--krug", "1", "--da", DA]
    for argv, text in [(["--otkryt", "--formy", "T2c99"] + base, "T2c99"), (["--otkryt", "--formy", ""] + base, "неизвестные формы"),
                       (["--otkryt", "--formy"] + base, "без списка"), (["--check", "--formy", "T2c15", "--krug", "1"], "только с --otkryt")]:
        assert st11_otchet.main(argv) == 2 and text in capsys.readouterr().out
    assert not ctx.popytki.exists() and not ctx.prosmotry.exists() and not ctx.krug_dir(1).exists()


@pytest.mark.parametrize("fname,old,new", [
    ("st11_forms.py", 'C_NEW = {"T2c15": 0.15, "T2c20": 0.20}', 'C_NEW = {"T2c15": 0.20, "T2c20": 0.15}'),  # c перепутаны
    ("st11_forms.py", "st9_forms.shifted(rows, c)", 'st9_forms.shifted(rows.assign(s2_tr=rows["s2_val"]), c)'),  # s²-вал вместо s²-обуч
    ("st11_forms.py", "st9_forms.shifted(rows, c)", 'st9_forms.shifted(rows.assign(s2_tr=rows["s2_tr"] ** 0.5), c)')])  # c применён к s, а не к s²
def test_form_mutants_caught(tmp_path, fname, old, new):
    pkg = H.mutant(tmp_path, fname, old, new)
    sf, oc = H.mod(pkg, "st11_forms"), H.mod(pkg, "ocenka")
    sf.enable()
    got = oc.form_frames(ROWS)
    assert any(list(got[n]["f"]) != pytest.approx(want(c), rel=1e-12) for n, c in C2.items())


def test_otchet_mutants_caught(tmp_path, cells, ten, shifts, monkeypatch):
    ok = flow(tmp_path / "ok", cells, monkeypatch)
    assert ok[0] == [0, 0] and ok[2] == ok[1]
    for i, (old, new) in enumerate([("otchet_svodka.register_all = st11_register_all", "pass"),  # сводка осталась на восьми формах
                                    ("if f not in st11_forms.FORMS10", "if f not in st9_otchet.st9_forms.FORMS8")]):  # `--formy` не знает новых форм
        src = H.mutant(tmp_path / f"m{i}", "st11_otchet.py", old, new)
        try:
            bad = flow(tmp_path / f"bad{i}", cells, monkeypatch, src)
        except Exception as e:  # сводка на восьми формах: у пар T2c15 / T2c20 нет рядов — падение тоже «поймано» (мутант не даёт тот же результат)
            bad = ("упало", type(e).__name__)
        assert bad != ok, (i, old)


def picks(mod) -> tuple:
    hs = (1, 5, 22)
    t = {(w, h): 1.0 for w in M0.WINDOWS for h in hs}

    def cand(stage, fact, dev):
        return V0.Cand((stage, "exp"), 25, {h: dev for h in hs}, {(w, h): fact for w in M0.WINDOWS for h in hs})

    cs = [cand(s, 0.90, 0.30) for s in ("T16q_0", "T16s_0", "T16r_0", "T15_0", "T13_0")] + [cand("T16q_5", 1.04, 0.31), cand("T12_16q", 1.02, 0.32), cand("T12_16r", 1.03, 0.33)]
    return mod.pick_a(cs, t).key[0], {h: c.key[0] for h, c in mod.pick_b(cs, t).items()}


def test_new_reference_stages_in_list_note_and_out_of_selection():
    assert {"T16q_0", "T16s_0", "T16r_0"} <= set(OD.SPRAVKA) and set(OD.SPRAVKA) >= {"T13_0", "T15_0", "T15j_0", "T16q_0", "T16s_0", "T16r_0"}  # круг 5 добавил T17l_0, T17p_0, T17o_0 (тест — test_gl3v_xgbtik_st12_otchet)
    assert [OD.note(s) for s in ("T16q_0", "T16s_0", "T16r_0")] == ["справка: опора без деревьев"] * 3
    assert [OD.note(s) for s in ("T16q_5", "T12_16q", "T16s_5", "T12_16s", "T16r_5", "T12_16r")] == [""] * 6
    assert picks(OD) == ("T12_16q", {1: "T12_16q", 5: "T12_16q", 22: "T12_16q"})  # справки точнее всех (мера 0) в выбор не вошли


@pytest.mark.parametrize("old,new", [(' + ("T16q_0", "T16s_0", "T16r_0")', ""), (' + ("T16q_0", "T16s_0", "T16r_0")', ' + ("T16s_0", "T16r_0")'),
                                     (' + ("T16q_0", "T16s_0", "T16r_0")', ' + ("T16q_0", "T16r_0")'), (' + ("T16q_0", "T16s_0", "T16r_0")', ' + ("T16q_0", "T16s_0")')])
def test_selection_mutants_caught(tmp_path, old, new):
    bad = picks(H.mod(H.mutant(tmp_path, "otchet_odnost.py", old, new), "otchet_odnost"))
    assert bad != picks(OD) and (bad[0] in ("T16q_0", "T16s_0", "T16r_0") or any(v in ("T16q_0", "T16s_0", "T16r_0") for v in bad[1].values()))
