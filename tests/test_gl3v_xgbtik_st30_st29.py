"""К10-Л3: пакет ступеней круга 9 в обёртке st30 (у `st29_stages` нет словаря API30 — обёртка строит пакет сама, `st30_reestr.default_st29`): ступени и горизонты по реестру `ST29`, формы по `st29_forms`
(q — одна форма G0; c и опора без деревьев — одиннадцать прежних), кадры G0 = exp(ŷ), готовность — по ТЕКУЩЕМУ ключу ячейки (боевые ячейки; без них тест пропускается).
Мутант: готовность без проверки ключа (ячейка с чужим ключом считалась бы готовой) — пойман."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import consts, st14_forms, st29_stages as S29, st30_reestr as RE

cells = pytest.mark.skipif(not (consts.CELLS / "T26k_0").exists(), reason="нет боевых ячеек T26k_0")


@pytest.fixture
def pkg(monkeypatch):
    monkeypatch.setattr(RE, "PACKAGES", {"st27": H.make_package()})  # круг 8 уже подключён: тяжёлый пакет st27 не строится
    RE.load_all()
    return RE.PACKAGES["st29"]


def test_load_all_builds_package_without_api30(pkg):
    assert not hasattr(S29, "API30") and set(RE.PACKAGES) == {"st27", "st29"}
    assert set(pkg.stages) == {s for s in S29.ST29 if s.startswith(("T26", "T12_26"))} and pkg.stages["T12_26kqv100"]["hs"] == (1, 5, 22) and pkg.stages["T26gcu25"]["hs"] == (5, 22) and pkg.stages["T26m_0"]["hs"] == (1, 5, 22)
    assert RE.package_of("T12_26gqv100") is pkg and RE.hs_of("T26kqu25") == (5, 22)
    with pytest.raises(RE.Unknown):
        RE.package_of("T00_нет")


def test_forms_known_answer(pkg):
    assert pkg.forms("T12_26kqv100", 5) == ("G0",) and pkg.forms("T26kqu25", 22) == ("G0",)
    assert pkg.forms("T12_26gcv100", 1) == tuple(st14_forms.FORMS11) and pkg.forms("T26m_0", 1) == tuple(st14_forms.FORMS11) and len(pkg.forms("T12_26kc12", 5)) == 11


def test_g0_frame_is_exp_of_yhat_as_is(pkg):
    rows = pd.DataFrame({"ticker": ["A", "B"], "date": pd.to_datetime(["2020-01-03", "2020-01-06"]), "rv": [1.0, 2.0], "yhat": [np.log(2.0), np.log(0.5)]})
    fr = pkg.frames("T12_26kqv100", rows)
    assert list(fr) == ["G0"] and np.allclose(fr["G0"]["f"], [2.0, 0.5], rtol=1e-12, atol=0) and list(fr["G0"]["rv"]) == [1.0, 2.0]  # без поправки на дисперсию, строки в порядке rows


@cells
def test_ready_counts_cells_with_current_key(pkg):
    for stage, h, need in (("T26k_0", 5, 153), ("T12_26kqv100", 22, 153), ("T26kqu25", 5, 153)):
        ok, n = pkg.ready(stage, h)
        assert n == need and ok == n, (stage, h, ok, n)  # счёт кругом 9 закончен: готово всё


st32 = pytest.mark.skipif(importlib.util.find_spec("models_v2.gl3v.xgbtik.st32_stages") is None, reason="st32_stages (лист К10-Л2) ещё нет")


@st32
def test_st32_connected_only_for_round_10_and_st29_package_excludes_its_stages(monkeypatch):
    from models_v2.gl3v.xgbtik import st22_stages as S22, st32_stages as S32
    monkeypatch.setattr(RE, "PACKAGES", {"st27": H.make_package()})
    RE.load_all()
    assert "st32" not in RE.PACKAGES  # круги 8 и 9 пакет круга 10 не подключают
    before = dict(S29.ST29)  # другие тесты сессии могли оставить ступени круга 10 в реестре
    with S22.restored():
        S32.register()  # кладёт ступени круга 10 в реестр ST29 — пакет круга 9 их не берёт
        assert set(RE.default_st29().stages) == {s for s in S29.ST29 if s.startswith(("T26", "T12_26"))} and not any(s.startswith(("T27", "T12_27")) for s in RE.default_st29().stages)
        RE.load_all(10)
        p = RE.PACKAGES["st32"]
        assert set(p.stages) == set(S32.ST32) and p.stages["T12_27lp62kv100"]["hs"] == (1, 5, 22) and p.stages["T27stu25"]["hs"] == (5, 22) and len(p.forms("T12_27stv100", 1)) == 11
    assert S29.ST29 == before  # реестр процесса возвращён


@cells
def test_mutant_ready_without_key_check_is_caught(pkg, monkeypatch):
    assert pkg.ready("T26k_0", 5)[0] == 153
    monkeypatch.setattr(S29, "key", lambda *a, **k: "0" * 64)  # ключ не тот, что записан в ячейках: ни одна ячейка не готова
    assert pkg.ready("T26k_0", 5) == (0, 153)
