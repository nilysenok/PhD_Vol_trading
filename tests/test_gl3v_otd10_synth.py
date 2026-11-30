"""Р7-OTD10: итог по целям, задачи агентов, план — известный ответ на синтетическом корне и мутанты (Ж-323 п. 7).

Мутанты: «N из 12» не совпадает с таблицей; подменённое число итога; нет `OTD/AGENTY.csv` — отказ до записи; нет плана; «да/нет» не согласовано с числами.
Файл также даёт `make_root` другим тестам листа (импорт по имени модуля: каталог `tests` без пакета, № 70 — только через имя файла).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import itog, otchet, render  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402

GOALS = {("HAR-J", 1): 0.480, ("HAR-J", 5): 0.740, ("HAR-J", 22): 0.900, ("XGBoost", 1): 0.390, ("XGBoost", 5): 0.930, ("XGBoost", 22): 1.100,
         ("LightGBM", 1): 0.370, ("LightGBM", 5): 0.800, ("LightGBM", 22): 0.850, ("Гибрид", 1): 0.300, ("Гибрид", 5): 0.600, ("Гибрид", 22): 0.700}
CUR = {("HAR-J", 1): 0.40, ("HAR-J", 5): 0.80, ("HAR-J", 22): 0.85, ("XGBoost", 1): 0.39, ("XGBoost", 5): 0.95, ("XGBoost", 22): 1.00,
       ("LightGBM", 1): 0.40, ("LightGBM", 5): 0.70, ("LightGBM", 22): 0.90, ("Гибрид", 1): 0.36, ("Гибрид", 5): 0.55, ("Гибрид", 22): 0.80}
AGENTS = ("волна,лист,роль,модель_агента,задача,итог,время_мин\n"
          '7f,Л1,кодер,sonnet,задача один,готово,40\n7f,Л2,тестировщик,sonnet,"задача два, с запятой","ступень +0,81 % не принята",25\n')


def fix_doc(h: int, rel: int = 10, cur: dict | None = None) -> dict:
    cur = cur or CUR
    vs = [{"model": m, "series_id": f"{m}-v{h}", "role": "exact", "recommended": True, "kl": "KL1", "m17_full_cal": cur[(m, h)], "m17_full_raw": cur[(m, h)]}
          for m in ("HAR-J", "XGBoost", "LightGBM")]
    return {"release": rel, "h": h, "versions": vs, "hybrid": {"id": f"T4C10H{h}.F", "stage": "S", "kl": "KL0", "numbers": {"m17_full": cur[("Гибрид", h)], "m17_dev": 0.3}}}


def make_root(tmp: Path, agents: str | None = AGENTS, plan: str | None = "Шаг 1: гибрид C12.\n", cur: dict | None = None, rel: int = 10) -> Path:
    base = tmp / P
    for sub in ("FIX", "SVOD", "OTD"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    for h in (1, 5, 22):
        (base / f"FIX/FIX_h{h}.json").write_text(json.dumps(fix_doc(h, rel, cur), ensure_ascii=False), encoding="utf-8")
    lines = ["модель,h,окно диссертации,цель Ж-312,источник"] + [f"{m},{h},full D1,{g:.3f},x" for (m, h), g in GOALS.items()]
    (base / "SVOD/TSELI.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if agents is not None:
        (base / "OTD/AGENTY.csv").write_text(agents, encoding="utf-8")
    if plan is not None:
        (base / "OTD/PLAN.md").write_text(plan, encoding="utf-8")
    return tmp


def goals_text(src: Src) -> str:
    return render.md_text(render.Doc("T", "t", [], [itog.goals(src, 10)]), "x")


def test_release_is_read_from_manifests(tmp_path):
    assert itog.release(Src(make_root(tmp_path))) == 10
    with pytest.raises(OtdError):
        (tmp_path / P / "FIX/FIX_h5.json").write_text(json.dumps(fix_doc(5, rel=9)), encoding="utf-8")
        itog.release(Src(tmp_path))


def test_goals_known_answer(tmp_path):
    sec = itog.goals(Src(make_root(tmp_path)), 10)
    reached = {(r[0], int(r[1])): r[6] == "да" for r in sec.rows}
    want = {k: CUR[k] <= GOALS[k] for k in GOALS}
    assert reached == {k: v for k, v in want.items()} and sum(want.values()) == 6
    assert sec.title == "Итог: целей достигнуто 6 из 12"
    row = {(r[0], int(r[1])): r for r in sec.rows}
    assert row[("HAR-J", 1)][3:6] == ["0,4000", "0,480", "-16,7"]
    assert row[("XGBoost", 1)][5:] == ["+0,0", "да"]  # равенство цели — достигнута
    assert row[("Гибрид", 1)][5:] == ["+20,0", "нет"] and row[("Гибрид", 1)][2] == "T4C10H1.F"


def test_goals_follow_manifest_number_not_typed(tmp_path):
    cur = dict(CUR)
    cur[("Гибрид", 1)] = 0.29  # мутация данных: гибрид h1 достиг цели
    sec = itog.goals(Src(make_root(tmp_path, cur=cur)), 10)
    assert sec.title == "Итог: целей достигнуто 7 из 12"


def test_check_text_catches_n_not_matching_table(tmp_path):
    t = goals_text(Src(make_root(tmp_path)))
    assert itog.check_text(t) == []
    assert itog.check_text(t.replace("достигнуто 6 из", "достигнуто 7 из"))  # N не совпадает с таблицей
    assert itog.check_text(t.replace("из 12", "из 11"))
    flipped = t.replace("| 0,4000 | 0,480 | -16,7 | да |", "| 0,4000 | 0,480 | -16,7 | нет |")
    assert flipped != t and itog.check_text(flipped)  # «да/нет» против чисел строки
    assert itog.check_text(t.replace("| 0,4000 |", "| 0,5000 |"))  # число подменено: 0,5000 > 0,480, а в строке «да»


def test_check_text_requires_goals_first(tmp_path):
    src = Src(make_root(tmp_path))
    t = render.md_text(render.Doc("T", "t", [], [itog.where(), itog.goals(src, 10)]), "x")
    assert any("первый раздел" in s for s in itog.check_text(t))


def test_agents_table_from_file_with_total(tmp_path):
    sec = itog.agents(Src(make_root(tmp_path)))
    assert [r[1] for r in sec.rows] == ["Л1", "Л2", "Итого"]
    assert sec.rows[1][4] == "задача два, с запятой" and sec.rows[-1][-1] == "65" and sec.rows[-1][4] == "листов: 2"


def test_no_agenty_file_is_refused_before_write(tmp_path, monkeypatch):
    root = make_root(tmp_path, agents=None)
    with pytest.raises(OtdError, match="AGENTY"):
        itog.agents(Src(root))
    monkeypatch.setattr(otchet, "build", lambda src: render.Doc("T", "t", [], [itog.goals(src, 10), itog.agents(src)]))
    assert otchet.cmd_write(root) == 1
    assert not (root / otchet.out_path(10)).exists()  # отказ до записи


@pytest.mark.parametrize("bad", ["", "волна,лист\n7f,1\n", AGENTS.splitlines()[0] + "\n7f,Л1,кодер,sonnet,а,б,долго\n",
                                 AGENTS.splitlines()[0] + "\n7f,Л1,кодер,sonnet,задача, с запятой без кавычек,итог,5\n", AGENTS.splitlines()[0] + "\n"])
def test_agenty_malformed_is_refused(tmp_path, bad):
    with pytest.raises(OtdError):
        itog.agents(Src(make_root(tmp_path, agents=bad)))


def test_plan_is_inserted_as_is_and_missing_or_empty_is_refused(tmp_path):
    sec = itog.plan(Src(make_root(tmp_path)))
    assert sec.body == "Шаг 1: гибрид C12."
    t = render.md_text(render.Doc("T", "t", [], [sec]), "x")
    assert "## План следующего цикла" in t and "Шаг 1: гибрид C12." in t
    with pytest.raises(OtdError, match="PLAN"):
        itog.plan(Src(make_root(tmp_path / "a", plan=None)))
    with pytest.raises(OtdError):
        itog.plan(Src(make_root(tmp_path / "b", plan="\n\n")))


def test_where_map_points_only_at_existing_section_tags_in_real_report_layout():
    tags = ["Итог", "Задачи агентов и время", "План следующего цикла", "(а)", "(б)", "(в)", "(в2)", "(в3)", "(г)", "(д)", "(е)"]
    for _, where in itog.MAP:
        for t in where.split(", "):
            assert t in tags, t
    assert len(itog.MAP) == 10


def test_glossary_has_the_required_terms_and_no_typed_scores():
    terms = " ".join(r[0] for r in itog.GLOSS)
    for w in ("Точная", "КЛ", "D1", "Шкалы О и С", "dev / full", "Потолок"):
        assert w in terms
    assert 6 <= len(itog.GLOSS) <= 8
