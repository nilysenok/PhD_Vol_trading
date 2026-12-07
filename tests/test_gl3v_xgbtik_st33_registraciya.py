"""К10-Л3: регистрация пакетов ступеней кругов 8–9 (и круга 10, когда появится `st32_stages`) обёрткой круга 7 и `sravn_data`.

Причина красных стражей реестра после открытия круга 8: ступени T25* / T12_25* есть в боевом POPYTKI.csv, а таблица пакетов `st22_stages.NEW_PACKAGES` знала только st15–st21.
Известный ответ: после `st22_stages.register_all` каждая ступень реестров ST27 / ST29 есть в `consts.STAGES`, форм по-прежнему одиннадцать; `sravn_data.register_all` знает ещё и форму G0 круга 9
(и при повторном вызове в том же процессе). Мутанты (красные до правки): пакеты не подключены; регистрация G0 в `sravn_data` убрана.
"""
from __future__ import annotations

import importlib.util

import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import consts, ocenka, sravn_data as D, st22_stages as S, st27_stages as S27, st29_stages as S29


def forget() -> None:
    for s in list(S27.ST27) + list(S29.ST29):
        consts.STAGES.pop(s, None)


def test_register_all_knows_stages_of_rounds_8_and_9():
    with S.restored():
        forget()
        S.register_all()
        assert [s for s in list(S27.ST27) + list(S29.ST29) if s not in consts.STAGES] == []
        assert len(ocenka.FORMS) == 11  # G0 в `st22_stages` не включается (его знает sravn_data): страж st22 проверяет ровно одиннадцать


def test_extra_packages_do_not_enter_loaded_table():
    """Страж st22 требует у каждого модуля из `loaded()` реестры ST15–ST21; пакеты кругов 8–9 живут в отдельной таблице."""
    assert {"st27_stages", "st29_stages"} <= set(S.EXTRA_PACKAGES) and not ({"st27_stages", "st29_stages"} & set(S.loaded()))


def test_hs_of_known_answer_for_rounds_8_and_9():
    with S.restored():
        S.register_all()
        assert S.hs_of("T25k_0") == (1, 5, 22) and S.hs_of("T25ku25") == (5, 22) and S.hs_of("T12_25kv100") == (5, 22)
        assert S.hs_of("T26kqu25") == (5, 22) and S.hs_of("T12_26gcv100") == (1, 5, 22) and S.hs_of("T26m_0") == (1, 5, 22)
        assert S.hs_of("T19u25") == (5, 22) and S.hs_of("T12_18gp12") == (5, 22)  # прежние пакеты не задеты


@pytest.mark.skipif(importlib.util.find_spec("models_v2.gl3v.xgbtik.st32_stages") is None, reason="st32_stages (лист К10-Л2) ещё нет")
def test_round_10_package_registered_and_st29_registry_restored():
    from models_v2.gl3v.xgbtik import st32_stages as S32
    before = dict(S29.ST29)  # другие тесты сессии могли оставить ступени круга 10 в реестре: сравниваем с состоянием на входе, а не с «пусто»
    with S.restored():
        for s in S32.ST32:
            consts.STAGES.pop(s, None)
        S.register_all()
        assert [s for s in S32.ST32 if s not in consts.STAGES] == [] and S.hs_of("T12_27lp62kv100") == (1, 5, 22) and S.hs_of("T27lp62ku25") == (5, 22)
    assert S29.ST29 == before  # st32.register() кладёт ступени в ST29: после `restored()` реестр круга 9 как был


def test_sravn_register_all_knows_g0_even_on_second_call():
    with S.restored():
        forget()
        D.register_all()
        D.register_all()  # `load_xgb` зовёт её на каждом горизонте; st14_forms.enable() каждый раз сбрасывает список форм
        assert "G0" in ocenka.FORMS and "T12_26kqv100" in consts.STAGES and "T12_25k12" in consts.STAGES and "T2a" in ocenka.FORMS


def test_mutant_extra_packages_not_connected_is_caught(monkeypatch):
    monkeypatch.setattr(S, "EXTRA_PACKAGES", ())
    with S.restored():
        forget()
        S.register_all()
        assert [s for s in S27.ST27 if s not in consts.STAGES]  # красный до правки: ступени круга 8 неизвестны


@pytest.mark.parametrize("old,new", [("st33_g0.enable()", "pass")])
def test_mutant_g0_not_registered_is_caught(tmp_path, old, new):
    pkg = HH.mutant(tmp_path, "sravn_data.py", old, new)
    mod, oc = HH.mod(pkg, "sravn_data"), HH.mod(pkg, "ocenka")
    mod.register_all()
    assert "G0" not in oc.FORMS  # мутант не знает G0; настоящая регистрация — тест выше
