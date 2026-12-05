"""xgbtik st22 (круг 7, лист Л8): страж реестра обёртки — она знает КАЖДУЮ ступень боевого POPYTKI.csv и все ступени реестров st15–st18 (и st19–st21, когда они есть);
новый пакет подключается одной строкой таблицы, отсутствующий модуль не роняет обёртку; реестры и формы процесса после `restored()` возвращаются как были.
Мутанты: пакет без регистрации (`register` не вызван), таблица без st16 (слои не знают горизонтов)."""
from __future__ import annotations

import csv
import importlib
import importlib.util

import pytest
import test_gl3v_xgbtik_st14_reestr as R14
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.xgbtik import consts, ocenka, otchet_popytki as P0, otchet_vybor, st2_stages, st22_stages as S

BATTLE = P0.Ctx().popytki  # боевой POPYTKI.csv (только читается)
REAL_FIND, REAL_IMPORT = importlib.util.find_spec, importlib.import_module


def battle_stages():
    with open(BATTLE, newline="", encoding="utf-8") as f:
        return list(dict.fromkeys(r["stupen"] for r in csv.DictReader(f, delimiter=";")))


def test_wrapper_knows_every_stage_of_battle_popytki_and_of_new_registries(eight):  # noqa: F811
    """Страж: ни одна ступень POPYTKI.csv и ни одна ступень реестров st15–st21 не неизвестна реестру обёртки st22."""
    with S.restored():
        for s in list(consts.STAGES):
            if s.startswith(("T18", "T12_18", "T19", "T20", "T12_20", "T21", "T12_21")):
                consts.STAGES.pop(s)  # утечки других тестов не прячут баг
        names = S.register_all()
        mods = S.loaded()
        assert names == list(mods) and {"st15_stages", "st16_stages", "st17_stages", "st18_stages"} <= set(names)
        known = set(consts.STAGES)
        assert [s for s in battle_stages() if s not in known] == []
        for m in mods.values():
            reg = [getattr(m, n) for n in ("ST15", "ST16", "ST17", "ST18", "ST19", "ST20", "ST21") if hasattr(m, n)]
            assert reg and all(s in known for r in reg for s in r), f"{m.__name__}: ступени реестра не зарегистрированы обёрткой"


def test_old_wrapper_guard_still_green_for_st14(eight):  # noqa: F811
    """Страж st14 не меняется: его обёртка знает POPYTKI.csv прежних кругов (читаем его же тест как функцию)."""
    assert R14.newest_wrapper  # импорт стража работает; сам он идёт отдельным файлом


def test_missing_package_is_skipped_not_fatal(monkeypatch, eight):  # noqa: F811
    monkeypatch.setattr(S, "NEW_PACKAGES", S.NEW_PACKAGES + ("st99_stages",))
    assert importlib.util.find_spec("models_v2.gl3v.xgbtik.st99_stages") is None
    with S.restored():
        names = S.register_all()
    assert "st99_stages" not in names and "st15_stages" in names


def test_package_appears_by_one_row_of_table(monkeypatch, tmp_path, eight):  # noqa: F811
    """Модуль с `register()` и `HS_BY_STAGE`, добавленный строкой таблицы, подключается: ступень зарегистрирована, горизонты — из его таблицы."""
    mod = type(importlib)("models_v2.gl3v.xgbtik.st98_stages")
    mod.register = lambda: consts.STAGES.update({"T98x": ("P25", False, None)})
    mod.HS_BY_STAGE = {"T98x": (22,)}
    monkeypatch.setattr(S.importlib.util, "find_spec", lambda n: object() if n.endswith("st98_stages") else REAL_FIND(n))
    monkeypatch.setattr(S.importlib, "import_module", lambda n: mod if n.endswith("st98_stages") else REAL_IMPORT(n))
    monkeypatch.setattr(S, "NEW_PACKAGES", ("st98_stages",))
    with S.restored():
        assert S.register_all() == ["st98_stages"] and "T98x" in consts.STAGES and S.hs_of("T98x") == (22,) and S.hs_of("T3a") == (5, 22)


def test_hs_by_stage_known_answer(eight):  # noqa: F811
    with S.restored():
        S.register_all()
        assert S.hs_of("T19p") == (22,) and S.hs_of("T19sp_0") == (22,) and S.hs_of("T12_20ms") == (22,) and S.hs_of("T20m_5") == (22,)
        assert S.hs_of("T12_18gp12") == (5, 22) and S.hs_of("T19u50") == (5, 22) and S.hs_of("T20g_5") == (5, 22) and S.hs_of("T12_20ok") == (5, 22)
        assert S.is_ref("T18gp_0") and S.is_ref("T19p_0") and S.is_ref("T0") and not S.is_ref("T12_18gp12")


def test_restored_returns_registries_and_forms(eight):  # noqa: F811
    before = (dict(consts.STAGES), dict(otchet_vybor.N_BY_KIND), dict(st2_stages.ST2), ocenka.FORMS, ocenka.read_stage, ocenka.form_frames)
    with S.restored():
        S.register_all()
        assert len(ocenka.FORMS) == 11 and len(consts.STAGES) > len(before[0])
    assert (dict(consts.STAGES), dict(otchet_vybor.N_BY_KIND), dict(st2_stages.ST2), ocenka.FORMS, ocenka.read_stage, ocenka.form_frames) == before


def test_mutant_register_without_packages_is_caught(monkeypatch, eight):  # noqa: F811
    """Если таблица пуста (пакеты не подключены), ступени st15–st18 неизвестны — страж именно это и ловит."""
    monkeypatch.setattr(S, "NEW_PACKAGES", ())
    with S.restored():
        for s in ("T19u25", "T19p", "T20g_5", "T12_20ok"):
            consts.STAGES.pop(s, None)
        S.register_all()
        assert all(s not in consts.STAGES for s in ("T19u25", "T19p", "T20g_5", "T12_20ok"))
