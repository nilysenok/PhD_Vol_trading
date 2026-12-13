"""Р4-COV п. 1–2: главная таблица 12 ячеек, S по (42), гибрид по (47), счётчики, матрица; мутанты."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gl3v_fixt8_lib as L8  # noqa: E402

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


def fix_rec(m, h):
    """Рекомендованная версия модели по действующему FIX (68) — независимое чтение манифеста (без `cov.src`)."""
    d = json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))
    got = [v for v in d["versions"] if v["model"] == m and v["recommended"] and v["series_id"] != src.HARC_ID]
    assert len(got) == 1, (m, h)
    return got[0]


def goal(m, h):
    with open(ROOT / "docs/otchety/gl3v/SVOD/TSELI.csv", encoding="utf-8", newline="") as f:
        return float(next(r for r in csv.DictReader(f) if r["модель"] == m and int(r["h"]) == h)["цель Ж-312"])


def ni_named(m, h):
    """Версия, названная решением (49) в NI_FIX.csv (читается напрямую, без `cov.src`): принята простая — она, иначе точная; пары нет — None. Строки контроля HAR-RV не берутся (101)."""
    with open(ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["h"]) == h and r["model"].split(" ")[0] == m]
    assert len(rows) == 1, (m, h)
    r = rows[0]
    return (r["simple_id"] if r["accepted"] == "да" else r["exact_id"]) or None


def show_55(c, m, h, named="NI"):
    """(55): если решение (49) названо иной версией, чем рекомендует FIX, текст показывает рекомендованную версию с её S; иначе такого дополнения нет."""
    v = fix_rec(m, h)
    named = ni_named(m, h) if named == "NI" else named
    s = 100 * (goal(m, h) - v["m17_full_cal"]) / goal(m, h)
    shown = v["series_id"] in c.simp and f"S {s:.1f} %" in c.simp and "толкование (68)" in c.simp
    return named is not None and named != v["series_id"], shown


def test_recommended_versions_follow_current_fix_68_and_show_55(cs):
    """(68): рекомендованная — по действующему FIX; контроль HAR-RV рекомендованным не бывает (101); (55) читается из NI_FIX.csv и манифеста, а не зашит под пары.
    Числа рекомендованных версий сверены независимым пересчётом из рядов в `test_gl3v_fixt_manifest.py::test_role_version_numbers_equal_independent_recompute`."""
    for m in ("HAR-J", "XGBoost", "LightGBM"):
        for h in (1, 5, 22):
            v = fix_rec(m, h)
            c = cell(cs, m, h)
            assert c.rec_id == v["series_id"] and c.rec == pytest.approx(v["m17_full_cal"], abs=1e-12), (m, h)
            assert not v["role"].startswith("extra:контроль HAR-RV") and not v["role"].startswith("extra:справочно"), (m, h)
            need, shown = show_55(c, m, h)
            assert need == shown, (m, h, need, shown, c.simp)  # дополнение «рекомендована по действующему FIX» есть тогда и только тогда, когда решение (49) называет иную версию
    for m, h in (("HAR-J", 1), ("HAR-J", 5)):  # (101), (107): рекомендованная HAR-J h1/h5 — не контроль HAR-RV; id контролей берутся из манифеста
        ctrl = {x["series_id"] for x in json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))["versions"] if x["role"].startswith("extra:контроль HAR-RV")}
        assert ctrl and cell(cs, m, h).rec_id not in ctrl, (m, h)
    # мутанты: рекомендованная выбрана контролем (id расходится с манифестом); решение (49) названо иной версией, а текст дополнения не показывает её (need ≠ shown)
    c = cell(cs, "HAR-J", 1)
    assert type(c)(**{**c.__dict__, "rec_id": "T1S2.R1"}).rec_id != fix_rec("HAR-J", 1)["series_id"]
    bare = type(c)(**{**c.__dict__, "simp": ""})  # текст ячейки без дополнения (55): состояние решения (49) в NI_FIX.csv от выпуска не зависит
    assert show_55(bare, "HAR-J", 1, named="T1U.K6x0") == (True, False)  # прежняя рекомендованная названа решением, дополнения в тексте нет — несовпадение ловится
    assert show_55(bare, "HAR-J", 1, named=fix_rec("HAR-J", 1)["series_id"]) == (False, False)


def test_s_and_statuses_of_priority_cells(cs):  # блок п. 4.2; S — по рекомендованным версиям действующего FIX (68), (55)
    for m, h in (("HAR-J", 1), ("XGBoost", 5), ("LightGBM", 5), ("HAR-J", 5)):
        c = cell(cs, m, h)
        s = 100 * (goal(m, h) - fix_rec(m, h)["m17_full_cal"]) / goal(m, h)
        want = C.STATUS[2] if (L8.reached(m, h) and s > C.S_LIMIT) else C.STATUS[1] if L8.reached(m, h) else C.STATUS[0]  # статус — по правилу из данных, не по литералу (R13: у HAR-J h5 запас упрощения ниже 10 %)
        assert c.s == pytest.approx(s, abs=1e-9) and c.status == want, (m, h)
        assert ("по (50)" in c.simp) == (want == C.STATUS[2]), (m, h)
    for m in L8.MODELS3:  # статус каждой из девяти ячеек — по рекомендованной версии и цели (независимое чтение манифеста и TSELI.csv); R9: HAR-J h22 — J1b 0,892 ≤ 0,900, цель достигнута
        for h in (1, 5, 22):
            s = 100 * (goal(m, h) - fix_rec(m, h)["m17_full_cal"]) / goal(m, h)
            want = C.STATUS[2] if (L8.reached(m, h) and s > C.S_LIMIT) else C.STATUS[1] if L8.reached(m, h) else C.STATUS[0]
            assert cell(cs, m, h).status == want, (m, h)
    assert cell(cs, "LightGBM", 22).status == C.STATUS[0] and cell(cs, "XGBoost", 22).status == C.STATUS[1]  # объявленные известные ответы, не зависят от выпуска
    assert (cell(cs, "HAR-J", 22).status == C.STATUS[0]) == (L8.release(22) < 9)  # R8: 0,914 > 0,900; с R9 (125) Б1 точная HAR-J h22 — T1c10.J1b


def test_counters_known(cs):
    cn = C.counters(cs)
    assert cn["достигнуто"] == (L8.reached_count(), 12)  # блок п. 3 (R8: шесть из девяти самостоятельных; R9: семь — HAR-J h22 достигнута); число — независимый счёт по манифесту и TSELI.csv; гибрид 0 из 3
    assert [c.achieved for c in cs if c.model == "Гибрид"] == [False, False, False]
    n_hyb = sum(1 for h in (1, 5, 22) if L8.hybrid(h))  # R8: канал гибрида на каждом h (R7 — только h1 и h5 по блоку/циклу 4)
    assert cn["принято"] == (0, 12) and cn["оформлено"] == (9 + n_hyb, 21)  # 9 самостоятельных + гибриды с каналом, итог которых проверен независимо; GJR, LSTM, GRU не входят
    assert n_hyb == sum(L8.hybrid_verified_by_registry(h) for h in (1, 5, 22))  # в «оформлено» гибрид входит, только если проверка его канала в реестре подтверждает (106)
    zh1 = [r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH1.csv", encoding="utf-8")) if r["family"] == "main" and r["window"] == "full"]  # независимое чтение
    zh5 = [r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH5.csv", encoding="utf-8")) if r["window"] == "full" and r["Гипотеза"][:5] in ("H1.1:", "H1.2:", "H1.3:")]
    conf, part = "подтверждена по принятому критерию", "подтверждена частично"
    assert cn["основных подтверждено"] == (sum(r["status"] == conf for r in zh1), 9) and cn["основных частично"] == (sum(r["status"] == part for r in zh1), 9)  # STAT/FINAL_ZH1.csv, Холм m = 9
    assert cn["гипотез подтверждено"] == (sum(r["Вывод"].startswith(conf) for r in zh5), 9) and cn["гипотез частично"] == (sum(r["Вывод"].startswith(part) for r in zh5), 9)  # H1.1–H1.3 × h, STAT/FINAL_ZH5.csv
    assert cn["основных подтверждено"][0] >= 1 and len({r["status"] for r in zh1}) >= 2  # счёт не пуст и статусы различаются (у R8 «частично» может быть 0)


def test_hybrid_reserve_is_never_an_achievement(monkeypatch):
    """Мутант (47): резерв засчитан достижением. Резерв ниже цели при нуле принятых ступеней — не достижение; принятая ступень и цель — достижение."""
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 0, "резерв = X") if h == 5 else (0.5, 1, ""))
    cs = C.build()
    assert cell(cs, "Гибрид", 5).achieved is False and cell(cs, "Гибрид", 5).status.endswith("резерв = X")
    assert cell(cs, "Гибрид", 22).achieved is True  # принята ступень, цель 0,700 достигнута


def test_hybrid_h1_o_scale_is_not_target(cs):
    h = cell(cs, "Гибрид", 1)
    b = L8.hybrid(1)  # канал h1 из блока манифеста (R8–R9: HH½ цикла 8, R10: HG цикла 10); число — блок = итог своего цикла `C<цикл>_FULL.md`, шкала О (48)
    assert h.best == pytest.approx(b["numbers"]["m17_full"], abs=1e-12) and h.best == pytest.approx(L8.report_m17(1, cycle=L8.cycle_of(b)), abs=1e-4)
    assert h.achieved is False and h.best > goal("Гибрид", 1)  # цель 0,300 на шкале О не достигнута


def test_mutant_s_sign_is_caught(monkeypatch, cs):
    monkeypatch.setattr(C, "s_pct", lambda t, a: 100 * (a - t) / t)
    bad = C.build()
    assert cell(bad, "HAR-J", 1).s < 0 and cell(bad, "HAR-J", 1).s != cell(cs, "HAR-J", 1).s  # известный ответ 22,0 это ловит


def test_matrix_separates_readiness_and_scientific_goal(cs):
    rows = {r[M.HEAD[1]]: r for r in M.build(src.ROOT, cs)}
    t37 = rows["Таблица 3.7"]
    assert t37[M.HEAD[7]].endswith("TAB_ITOG_3.6.csv")  # docx 3.7 → TAB_ITOG_3.6
    import hashlib  # R7 изменил TAB_ITOG_3.6.csv после проверки: готовность — по реестру и sha на диске (своим разбором), а не «всегда да»
    last = {r["объект"]: r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/VERIFY_STATUS_ITOG.csv", encoding="utf-8"))}["Таблица 3.6"]
    ok = last["вердикт"].strip() == "воспроизведено" and hashlib.sha256((ROOT / "docs/otchety/gl3v/TAB/TAB_ITOG_3.6.csv").read_bytes()).hexdigest() == last["sha256"].strip()
    assert t37[M.HEAD[6]].startswith("да: воспроизведено (VERIFY_STATUS_ITOG") == ok and (t37[M.HEAD[8]] == "готова") == ok
    assert ok or t37[M.HEAD[6]].startswith("ждёт повторной проверки")  # материал готов по реестру независимой проверки, иначе ждёт повторной (106)…
    assert "гибрид: 0 из 3" in t37[M.HEAD[9]] and f"самостоятельные модели: {L8.reached_count()} из 9" in t37[M.HEAD[9]]  # …а научная цель — отдельно (гибрид не достиг, самостоятельные — по независимому счёту)
    assert "цель" not in t37[M.HEAD[8]] and "гипотез" not in t37[M.HEAD[8]]
    assert M.counts(list(rows.values()))["слайды"] == (0, 10)  # слайды без независимой проверки в VERIFY_STATUS_ITOG не готовы, в т. ч. 24


def test_ready_needs_independent_check_even_with_final_file(monkeypatch, cs):
    """Мутант: итоговый файл есть — готова. Без независимой проверки таблица «собрана, не принята»."""
    monkeypatch.setattr(M, "final_file", lambda root, key, fig=False: "docs/x.csv")
    monkeypatch.setattr(M, "open_cells", lambda root, path: 0)
    monkeypatch.setattr(M.fin, "verdicts", lambda root: {})
    rows = M.build(src.ROOT, cs)
    assert M.counts(rows)["таблицы"][0] == 0 and M.counts(rows)["рисунки"][0] == 0
    assert all(r[M.HEAD[8]] == "собрана, не принята" for r in rows if r[M.HEAD[1]].startswith("Таблица 3."))


def test_final_file_name_declared(tmp_path):
    d = tmp_path / src.OT / "TAB"
    d.mkdir(parents=True)
    (d / "TAB_ITOG_3.7.csv").write_text("x", encoding="utf-8")
    assert M.final_file(tmp_path, "3.7") == f"{src.OT}/TAB/TAB_ITOG_3.7.csv" and M.final_file(tmp_path, "3.8") == "нет"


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
