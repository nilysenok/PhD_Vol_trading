"""Общая фикстура тестов листа Л1 круга 7 (xgbtik st15): `reg` — регистрация ступеней процесса с возвратом всего как было."""
from __future__ import annotations

import pytest

from models_v2.gl3v.xgbtik import consts, otchet_vybor, st2_stages, st15_stages as S


@pytest.fixture
def reg(monkeypatch):
    """register() (через цепочку прежних регистраторов) меняет словари ступеней и ВКЛЮЧАЕТ формы процесса: всё возвращается как было (иначе тесты форм по умолчанию в том же процессе краснеют)."""
    from models_v2.gl3v.xgbtik import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        monkeypatch.setattr(m, "FORMS", m.FORMS)
    monkeypatch.setattr(ocenka, "form_frames", ocenka.form_frames)
    monkeypatch.setattr(ocenka, "read_stage", ocenka.read_stage)
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    S.register()
    yield
    for d, snap in zip(dicts, snaps):
        d.clear()
        d.update(snap)
