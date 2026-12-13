"""Р7-T12: тесты под выпуск FIX R10 (толкования (126), (127), (129); состав — `FIX/FIX_R10_PLAN.md`, `FIX/GATES_R10.md`).

R10: точная h5 строго по dev (HAR-J `T1c10.E1`, XGBoost `T2S2.D1`; прежние точные R5–R9 — отдельные строки `extra:прежняя точная` без ролей), канал гибрида h1 — HG цикла 10 (`T4C10H1.F`),
h5 и h22 — цикл 9, как в R9. Закрытый R9 проверяется по своему архиву `FIX/arhiv/FIX_h<h>_<коммит R10>.json`, а не по живому манифесту (класс № 178, № 224 (г)).
Ожидание статуса — своё чтение реестра вердиктов (`L8.registry_status_of`), код `fix_h_ver` не вызывается. Ничего не пишется: боевые `FIX/`, `arhiv/`, `REESTR.csv` — по sha до и после.
"""
from __future__ import annotations

import csv
import hashlib
import json

import gl3v_fixt8_lib as L8
import pytest
import test_gl3v_fixt_lib as FL

from models_v2.gl3v.common import reestr

LIVE = {h: FL.load(h) for h in FL.HS}
R10 = pytest.mark.skipif(L8.release(1) != 10, reason="действующий выпуск не R10 (R10 — архив, проверяет тест следующего выпуска)")
R9 = {h: FL.chain(h, 9) for h in FL.HS}  # закрытый выпуск — по архиву
R10_SPEC = FL.FIX / "FIX_R4_SPEC.csv"


def sha_tree() -> dict:
    out = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FL.FIX.glob("*.json")) + sorted(FL.FIX.glob("*.csv")) + sorted(FL.ARH.glob("*"))}
    out["REESTR"] = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module", autouse=True)
def _nothing_written():
    before = sha_tree()
    yield
    assert sha_tree() == before, "тест листа Р7-T12 изменил боевые FIX/ или REESTR.csv"


@R10
@pytest.mark.parametrize("h", FL.HS)
def test_r10_hybrid_block_on_three_horizons_from_manifest(h):
    """Канал гибрида R10: h1 — `T4C10H1.F` (HG), h5 — `T4C9H5.F` (F5c), h22 — `T4C9H22.F` (HS22); блок чист (sha, числа — независимый пересчёт), число full = итог своего цикла."""
    assert L8.hybrid_problems(h, LIVE[h], 10) == []
    assert L8.cycle_of(L8.hybrid(h, LIVE[h])) == L8.CHANNELS[10][h][0]


@R10
def test_r10_hybrid_h1_channel_is_hg_not_the_r9_channel():
    """Мутант «канал h1 остался HH½ цикла 8» ловится таблицей R10: блок R9 h1 не проходит проверку выпуска 10."""
    assert L8.hybrid_problems(1, R9[1], 10)  # блок R9 (T4C8H1.F) — не канал R10
    assert L8.hybrid(1, LIVE[1])["id"] == "T4C10H1.F" and L8.hybrid(1, R9[1])["id"] == "T4C8H1.F"


@R10
def test_r10_roles_from_spec_and_manifest():
    """Роли R10 ((126)): точная h5 — по dev; новые и перенесённые держатели ролей несут ровно свои роли; спецификация = манифест; прежние точные h5 — `extra:прежняя точная` без ролей и рекомендации."""
    assert L8.r8_role_problems(LIVE, R9, L8.R10_ROLES) == []
    assert L8.spec_problems(L8.spec_rows(R10_SPEC), LIVE) == []
    for sid in ("T1-FULL-FINAL", "T2U.Kv.r2"):
        old = next(v for v in LIVE[5]["versions"] if v["series_id"] == sid)
        assert old["r4"]["roles"] == [] and old["role"].startswith("extra:прежняя точная") and not old["recommended"], sid
    assert not any(FL.EXC_92 in v["r4"]["decision"] and v["r4"]["roles"] for h in FL.HS for v in LIVE[h]["versions"])  # исключения (92) п. 3 нет ни у одной роли


@R10
def test_r10_roles_mutants_are_caught():
    """Мутанты: «точная» h5 возвращена прежней (R9-состав) — `r8_role_problems` по R10_ROLES красный; роль у двух версий — красный."""
    d5 = json.loads(json.dumps(LIVE[5]))
    for sid, new in (("T1c10.E1", "T1-FULL-FINAL"), ("T2S2.D1", "T2U.Kv.r2")):
        a = next(v for v in d5["versions"] if v["series_id"] == sid)
        b = next(v for v in d5["versions"] if v["series_id"] == new)
        a["r4"]["roles"], a["role"] = [], "extra:мутант"
        b["r4"]["roles"], b["role"] = ["exact"], "exact"
    docs = {**LIVE, 5: d5}
    assert L8.r8_role_problems(docs, R9, L8.R10_ROLES)
    d5b = json.loads(json.dumps(LIVE[5]))
    next(v for v in d5b["versions"] if v["series_id"] == "T1-FULL-FINAL")["r4"]["roles"] = ["exact"]  # две точные у HAR-J h5
    assert FL.role_problems(d5b["versions"], R9[5]["versions"], exception_92=False)


@R10
@pytest.mark.parametrize("h", FL.HS)
def test_r10_archive_of_r9_by_commit_name_is_r9_and_versions_kept(h):
    """Архив R9 под именем коммита действующего манифеста: release 9, в R10 все версии R9 сохранены (sha рядов и числа), спецификация R9 лежит рядом, прежние id не исчезли."""
    arch = FL.ARH / f"FIX_h{h}_{LIVE[h]['commit'][:8]}.json"
    assert arch.exists() and json.loads(arch.read_text(encoding="utf-8")) == R9[h] and R9[h]["release"] == 9
    assert FL.reissue_problems(R9[h]["versions"], LIVE[h]["versions"], strict=False) == []
    assert FL.spec_archive(LIVE[h]).exists()
    assert {FL.key(o) for o in R9[h]["versions"]} <= {FL.key(v) for v in LIVE[h]["versions"]}


@R10
def test_r10_new_versions_have_decision_and_status():
    """Новое в R10 против архива R9 (версии и блок гибрида): у каждой версии ссылка на решение; статус — по реестру вердиктов (оценка читает csv сама)."""
    for h in FL.HS:
        assert L8.decision_problems(LIVE[h]["versions"], R9[h]["versions"]) == [], h
    new = [(h, v["series_id"]) for h in FL.HS for v in LIVE[h]["versions"] if FL.key(v) not in {FL.key(o) for o in R9[h]["versions"]}]
    assert new == []  # новых версий R10 нет: изменились только роли h5 и канал h1 (`IZMENENO`/план R10)


@R10
def test_r10_hybrid_status_equals_registry():
    """Статус блока гибрида в манифесте = статус по реестру (своё чтение csv): объекты ряда full и dev-единицы цикла из id блока, обе строки на месте (строка 94 читается как одна ячейка, (129))."""
    reg = FL.registry_latest()
    for h in FL.HS:
        b = L8.hybrid(h, LIVE[h])
        objs = L8.hybrid_registry_objects(h, reg, L8.cycle_of(b))
        assert len(objs) == 2, (h, list(objs))
        assert b["verify"]["status"] == L8.registry_status_of([b["id"], f"T4C{L8.cycle_of(b)}H{h}.unit_h{h}_O"], objs), h


def _registry_rows() -> list:
    with open(L8.OT / FL.REGISTRY, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _torn_rows(rows: list) -> list:
    """Номера строк (с 1), где ячейка объекта разорвана запятой: вердикт оканчивается «)» (хвост названия), полей меньше четырёх."""
    return [i + 1 for i, r in enumerate(rows) if len(r) < 4 or (r[1] and " " in r[1] and r[1].endswith(")"))]


def test_registry_comma_objects_of_zh129_are_quoted_and_detector_catches_torn_row():
    """(129): объект с запятой строки 94 (HG цикла 10) заключён в кавычки и читается целиком; детектор разорванной ячейки ловит мутанта — строку без кавычек."""
    rows = _registry_rows()
    assert rows[0][:5] == ["объект", "вердикт", "sha256", "время", "примечание"]
    assert "T4C10H1.unit_h1_O (HG принят; F1, INT не приняты)" in {r[0] for r in rows}
    assert 94 not in _torn_rows(rows) and 89 not in _torn_rows(rows)
    torn = list(csv.reader(['"объект",вердикт,sha,время,прим', "T4C10H1.unit_h1_O (HG принят; F1, INT не приняты),воспроизведено,abc,30.11,x"]))
    assert _torn_rows(torn) == [2]  # мутант: запятая без кавычек


@pytest.mark.xfail(strict=True, reason="данные дирижёра: строка 62 реестра (`T4C9H1.unit_h1_O (HG1 h1, не принят)`) без кавычек — объект разорван запятой; на выпуск не влияет (канал HG1 не в манифесте), "
                   "правка — заключить ячейку в кавычки (как строки 89 и 94, (129)); метка снимается после правки")
def test_registry_has_no_torn_object_cells_at_all():
    assert _torn_rows(_registry_rows()) == []
