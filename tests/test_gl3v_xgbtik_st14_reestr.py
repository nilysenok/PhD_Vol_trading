"""xgbtik, реестр ступеней единой команды отчёта (баг 05.12.2026: `st14_otchet --otkryt` записала попытки 461–482 и упала `KeyError: 'T12_17o_d'`):
обёртка `st14_otchet` не регистрировала ступени сверки st13 (T12_17o_d, T12_17o_d5 — в POPYTKI.csv с круга 5).

Известный ответ: (1) САМАЯ НОВАЯ обёртка `stNN_otchet` знает каждую ступень боевого POPYTKI.csv (тест-страж; новая ступень в круге без регистрации — красный);
(2) ступени st13 в обёртке st14 открываются, пересобираются и попадают в сводку с пометкой «сверка…»; (3) неизвестная ступень в POPYTKI.csv — отказ ДО записи попыток
и просмотров (не KeyError посреди работы) во всех режимах `otchet_run`.
Мутанты (копия пакета): регистратор st14 без st13; пометка сверки не подключена; предохранитель `otchet_run` убран.
"""
from __future__ import annotations

import csv
import importlib
import re

import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, make
from test_gl3v_xgbtik_st11_forms import CTXCLS  # noqa: F401
from test_gl3v_xgbtik_st14_helpers import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, otchet_odnost, otchet_popytki as P0, otchet_run as R0, otchet_svodka as S0, otchet_vybor, st2_stages, st13_stages, st14_otchet

Q =lambda *_: None  # noqa: E731
NOTE = "сверка: без задетых пар IRAO в обучении"
BATTLE = P0.Ctx().popytki  # боевой POPYTKI.csv (только читается)


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def newest_wrapper():
    """(имя модуля, функция регистрации) самой новой обёртки `stNN_otchet` пакета: наибольший NN; регистратор — `stNN_register_all`."""
    pkg = H.PKG
    nums = sorted(int(m.group(1)) for p in pkg.glob("st*_otchet.py") if (m := re.fullmatch(r"st(\d+)_otchet\.py", p.name)))
    name = f"st{nums[-1]}_otchet"
    mod = importlib.import_module(f"models_v2.gl3v.xgbtik.{name}")
    return name, getattr(mod, f"st{nums[-1]}_register_all")


@pytest.fixture
def fresh(eight, monkeypatch):  # noqa: F811
    """Реестры процесса чисты от имён st13 и круга 6 (утечки других тестов не прячут баг); подмены сводки и пометки, словари и формы возвращаются как были."""
    monkeypatch.setattr(S0, "register_all", S0.register_all)
    monkeypatch.setattr(otchet_odnost, "note", otchet_odnost.note)
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    for s in list(st13_stages.ST13) + [s for s in consts.STAGES if s.startswith(("T18", "T12_18"))]:
        consts.STAGES.pop(s, None)
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def test_newest_wrapper_registry_knows_every_stage_of_battle_popytki(fresh):
    """Страж: ни одна ступень боевого POPYTKI.csv не неизвестна реестру новейшей обёртки (иначе открытие упадёт ПОСЛЕ записи попыток)."""
    name, register_all = newest_wrapper()
    assert name == "st14_otchet"  # появилась новее — страж применяется к ней автоматически; имя здесь — подсказка при чтении отчёта
    register_all()
    stages = list(dict.fromkeys(r["stupen"] for r in rows(BATTLE)))
    assert {"T12_17o_d", "T12_17o_d5", "T12_18g12", "T12_18gp12"} <= set(stages)  # вход боевой: сверка st13 и круг 6 на месте
    assert [s for s in stages if s not in consts.STAGES] == [], f"{name}: ступени POPYTKI.csv не зарегистрированы"


def test_st14_register_all_adds_st13_names_with_p25_kind(fresh):
    st14_otchet.st14_register_all()
    assert all(consts.STAGES[s] == ("P25", False, None) for s in st13_stages.ST13)
    assert all(s in consts.STAGES for s in ("T18g12_5", "T12_18gp12", "T12_17o", "T12_15"))  # круг 6 и прежние не потеряны
    assert otchet_vybor.n_inputs("T12_17o_d") == 25 and otchet_vybor.n_inputs("T12_18g12") == 14


def flow(root, cells, monkeypatch, mods=None):
    """Открыть сверку T12_17o_d (форма exp, круг 1) командой st14, пересобрать круг и построить сводку: (коды, POPYTKI, VSE_PARY или None)."""
    ctx, _ = make(CTXCLS, root, cells)
    P, W = (P0, st14_otchet) if mods is None else mods
    monkeypatch.setattr(P, "Ctx", lambda: ctx)
    codes = [W.main(["--otkryt", "--stupeni", "T12_17o_d", "--formy", "exp", "--krug", "1", "--da", DA])]
    if codes[0] == 0:
        codes += [W.main(["--peresobrat", "--krug", "1"]), W.main(["--svodka"])]
    vse = ctx.doc / "svodka/VSE_PARY.csv"
    return codes, [(r["stupen"], r["forma"]) for r in rows(ctx.popytki)] if ctx.popytki.exists() else [], rows(vse) if vse.exists() else None


@pytest.fixture
def cells(tmp_path, fresh):
    """Ячейки сверки T12_17o_d; имя ступени в реестре — только на время записи ячеек (дальше его должна поставить сама обёртка)."""
    consts.STAGES["T12_17o_d"] = ("P25", False, None)
    O.make_stage(tmp_path / "cells", "T12_17o_d")
    del consts.STAGES["T12_17o_d"]
    return tmp_path / "cells"


def test_st14_opens_rebuilds_and_summarises_st13_stage_with_note(tmp_path, cells, fresh, monkeypatch):
    codes, pairs, vse = flow(tmp_path / "ok", cells, monkeypatch)
    assert codes == [0, 0, 0] and pairs == [("T12_17o_d", "exp")]
    assert [(r["stupen"], r["forma"], r["primechanie"]) for r in vse] == [("T12_17o_d", "exp", NOTE)]  # пометка сверки st13 не потеряна (иначе --svodka --check разойдётся)


def test_peresobrat_does_not_change_attempt_numbers(tmp_path, cells, fresh, monkeypatch):
    ctx, _ = make(CTXCLS, tmp_path / "x", cells)
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    assert st14_otchet.main(["--otkryt", "--stupeni", "T12_17o_d", "--formy", "exp,T2p", "--krug", "1", "--da", DA]) == 0
    before = ctx.popytki.read_bytes()
    assert st14_otchet.main(["--peresobrat", "--krug", "1"]) == 0 and ctx.popytki.read_bytes() == before
    assert [r["popytka"] for r in rows(ctx.popytki)] == ["1", "2"]


def unknown_ctx(tmp_path, cells_dir):
    """Контекст, где POPYTKI.csv уже содержит ступень, неизвестную реестру (как T12_17o_d у обёртки без st13), и ступень T1 с готовыми ячейками."""
    ctx, _ = make(CTXCLS, tmp_path, cells_dir)
    O.make_stage(ctx.cells, "T1")
    P0.append_rows(ctx.popytki, P0.POPYTKI_HEAD, [{"popytka": 1, "krug": 1, "stupen": "ZZ_neizv", "forma": "exp", "data_vremya": "05.12.2026 10:00:00", "okna_otkryty": P0.OPENED,
                                                   "sha_vhodov": "a", "sha_koda": "b", "reshenie_vladeltsa": DA}])
    return ctx


def test_unknown_stage_in_popytki_refuses_before_any_write(tmp_path):
    ctx = unknown_ctx(tmp_path, tmp_path / "cells")
    before = ctx.popytki.read_bytes()
    for call in (lambda: R0.otkryt(ctx, ["T1"], 1, DA, log=Q), lambda: R0.peresobrat(ctx, 1, Q), lambda: R0.check(ctx, 1, Q)):
        with pytest.raises(R0.Refusal, match="ZZ_neizv"):
            call()
    assert ctx.popytki.read_bytes() == before and not ctx.prosmotry.exists() and not ctx.krug_dir(1).exists()  # ни попыток для T1, ни просмотров, ни файлов круга


@pytest.mark.parametrize("old,new", [
    ("    st13_stages.register()\n", ""),  # регистратор st14 без ступеней st13
    ("otchet_odnost.note = st13_otchet._note", "pass"),  # пометка сверки не подключена
])
def test_wrapper_mutants_caught(tmp_path, cells, fresh, monkeypatch, old, new):
    pkg = H.mutant(tmp_path / "m", "st14_otchet.py", old, new)
    mods = (H.mod(pkg, "otchet_popytki"), H.mod(pkg, "st14_otchet"))
    bad = flow(tmp_path / "bad", cells, monkeypatch, mods)
    ok = flow(tmp_path / "good", cells, monkeypatch)
    assert bad != ok


def test_guard_mutant_caught(tmp_path):
    """Без предохранителя в `otkryt` попытки для T1 пишутся ДО отказа (отказ даёт лишь проверка в build) — тест это видит."""
    def untouched(R, root):
        ctx = unknown_ctx(root, root / "cells")
        before = ctx.popytki.read_bytes()
        with pytest.raises(R.Refusal):
            R.otkryt(ctx, ["T1"], 1, DA, log=Q)
        return ctx.popytki.read_bytes() == before and not ctx.prosmotry.exists()
    pkg = H.mutant(tmp_path / "m", "otchet_run.py", "    unknown_stages(ctx, krug)\n    for s in stages:", "    for s in stages:")
    assert untouched(R0, tmp_path / "ok") is True and untouched(H.mod(pkg, "otchet_run"), tmp_path / "bad") is False
