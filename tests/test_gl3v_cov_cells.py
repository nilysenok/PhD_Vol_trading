"""Р4-COV п. 1–2: главная таблица 12 ячеек, S по (42), гибрид по (47), счётчики, матрица; мутанты."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, matrix as M, src  # noqa: E402


@pytest.fixture(scope="module")
def cs():
    return C.build()


def cell(cs, m, h):
    return next(c for c in cs if c.model == m and c.h == h)


def test_s_known_answers():
    assert C.s_pct(0.48, 0.3742) == pytest.approx(22.0417, abs=1e-3)  # HAR-J h=1, блок п. 4.2: 22,1 %
    assert C.s_pct(1.0, 1.0) == 0 and C.s_pct(0.9, 0.9137) < 0  # цель не достигнута — S отрицательна (перепутанный знак ловится)


def test_twelve_cells_in_order(cs):
    assert [(c.model, c.h) for c in cs] == [(m, h) for h in (1, 5, 22) for m in ("HAR-J", "XGBoost", "LightGBM")] + [("Гибрид", h) for h in (1, 5, 22)]


def test_recommended_versions_follow_interpretation_49(cs):
    assert cell(cs, "HAR-J", 5).rec_id == "T1-U5-K6x0" and cell(cs, "XGBoost", 5).rec_id == "T2U.Kv.r2"
    assert cell(cs, "LightGBM", 5).rec_id == "T3c5.U5" and cell(cs, "XGBoost", 22).rec_id == "T2U.Kv"
    assert cell(cs, "XGBoost", 1).rec_id == "T2-FULL"  # остаётся точная
    assert cell(cs, "XGBoost", 1).rec == pytest.approx(0.3751)


def test_s_and_statuses_of_priority_cells(cs):  # блок п. 4.2 (там цифры с калибровкой уровня 4.2; здесь — рекомендованные версии (49))
    for m, h, s in (("HAR-J", 1, 22.0), ("XGBoost", 5, 32.0), ("LightGBM", 5, 19.1), ("HAR-J", 5, 14.4)):
        c = cell(cs, m, h)
        assert c.s == pytest.approx(s, abs=0.06) and c.status == C.STATUS[2], (m, h)
        assert "по (50)" in c.simp
    assert cell(cs, "HAR-J", 22).status == C.STATUS[0] and cell(cs, "LightGBM", 22).status == C.STATUS[0]
    assert cell(cs, "XGBoost", 22).status == C.STATUS[1]


def test_counters_known(cs):
    cn = C.counters(cs)
    assert cn["достигнуто"] == (6, 12)  # блок п. 3: шесть из девяти самостоятельных; гибрид 0 из 3
    assert [c.achieved for c in cs if c.model == "Гибрид"] == [False, False, False]
    assert cn["принято"] == (0, 12) and cn["оформлено"] == (0, 21)
    assert cn["основных подтверждено"][1] == 9 and cn["гипотез подтверждено"][1] == 3


def test_hybrid_reserve_is_never_an_achievement(monkeypatch):
    """Мутант (47): резерв засчитан достижением. Резерв ниже цели при нуле принятых ступеней — не достижение; принятая ступень и цель — достижение."""
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 0, "резерв = X") if h == 5 else (0.5, 1, ""))
    cs = C.build()
    assert cell(cs, "Гибрид", 5).achieved is False and cell(cs, "Гибрид", 5).status.endswith("резерв = X")
    assert cell(cs, "Гибрид", 22).achieved is True  # принята ступень, цель 0,700 достигнута


def test_hybrid_h1_o_scale_is_not_target(cs):
    h = cell(cs, "Гибрид", 1)
    assert h.best == pytest.approx(0.34756, abs=1e-5) and h.achieved is False  # шкала О (48), цель 0,300 не достигнута


def test_mutant_s_sign_is_caught(monkeypatch, cs):
    monkeypatch.setattr(C, "s_pct", lambda t, a: 100 * (a - t) / t)
    bad = C.build()
    assert cell(bad, "HAR-J", 1).s < 0 and cell(bad, "HAR-J", 1).s != cell(cs, "HAR-J", 1).s  # известный ответ 22,0 это ловит


def test_matrix_separates_readiness_and_scientific_goal(cs):
    rows = {r[M.HEAD[1]]: r for r in M.build(src.ROOT, cs)}
    t37 = rows["Таблица 3.7"]
    assert t37[M.HEAD[8]] == "числа восстановлены частично, итоговой таблицы нет"
    assert "гибрид: 0 из 3" in t37[M.HEAD[9]] and "самостоятельные модели: 6 из 9" in t37[M.HEAD[9]]
    assert "цель" not in t37[M.HEAD[8]] and "гипотез" not in t37[M.HEAD[8]]
    assert M.counts(list(rows.values()))["слайды"] == (1, 10)  # готов только слайд 24 (перечень из SOSTAV_17.md)


def test_ready_needs_independent_check_even_with_final_file(monkeypatch, cs):
    """Мутант: итоговый файл есть — готова. Без независимой проверки таблица «собрана, не принята»."""
    monkeypatch.setattr(M, "final_file", lambda root, key, fig=False: "docs/x.csv")
    rows = M.build(src.ROOT, cs)
    assert M.counts(rows)["таблицы"][0] == 0 and M.counts(rows)["рисунки"][0] == 0
    assert all(r[M.HEAD[8]] == "собрана, не принята" for r in rows if r[M.HEAD[1]].startswith("Таблица 3."))


def test_final_file_name_declared(tmp_path):
    d = tmp_path / src.OT / "TAB"
    d.mkdir(parents=True)
    (d / "TAB_ITOG_3_7.csv").write_text("x", encoding="utf-8")
    assert M.final_file(tmp_path, "3.7") == f"{src.OT}/TAB/TAB_ITOG_3_7.csv" and M.final_file(tmp_path, "3.8") == "нет"


def test_inputs_do_not_include_live_registry_or_new_sheets(monkeypatch):
    """Класс № 178/215: генератор не читает реестр, журнал, M17_ALL.csv и файлы листов Р4-T4C3, Р4-T1S, Р4-T23S."""
    seen = []
    for name in ("rows", "text"):
        orig = getattr(src, name)
        monkeypatch.setattr(src, name, lambda root, rel, _o=orig: (seen.append(rel), _o(root, rel))[1])
    B.render()
    assert seen
    for rel in seen:
        assert not any(x in rel for x in ("REESTR", "ZAPUSKI", "M17_ALL", "T4/C3", "T1/S", "T1/C7", "/U/S", "T3/C7")), rel


def test_render_has_no_clock_and_is_stable():
    a, b = B.render(), B.render()
    assert a == b and set(a) == set(B.FILES)
    assert "Время сборки" not in a["TSELI_12.md"]
