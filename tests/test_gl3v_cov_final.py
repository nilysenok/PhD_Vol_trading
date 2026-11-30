"""Р4-COV2 п. 1, 3: итоговые материалы (STAT/FINAL*, T4/C4/C4_FULL.md), снимок sha; мутанты «DM не из FINAL», «резерв засчитан гибриду»."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, fin, known, src  # noqa: E402

import json  # noqa: E402

import gl3v_fixt8_lib as L8  # noqa: E402

# Р7-T8: канал гибрида читается из блока `hybrid` манифеста FIX (`fin.hybrid_block`), а не из итоговых файлов циклов (C4_FULL.md / C7_FULL.md) — известный ответ на синтетических манифестах
NUM = {1: 0.3123, 5: 0.6234, 22: 0.7345}  # разные числа по горизонтам: подмена файла другого h даёт другой ответ


def _block(h: int, **kw) -> dict:
    return {"id": f"T4C8H{h}.F", "stage": "ступень", "numbers": {"m17_full": NUM[h]}, "verify": {"status": "ждёт проверки (R8)", "refs": ["VERIFY_C8.md: ждёт"]}, **kw}


def _write(tmp_path, blocks=None):
    d = tmp_path / src.OT / "FIX"
    d.mkdir(parents=True, exist_ok=True)
    for h in (1, 5, 22):
        b = (blocks or {}).get(h, _block(h))
        (d / f"FIX_h{h}.json").write_text(json.dumps({"release": 8, "versions": [], **({"hybrid": b} if b is not None else {})}), encoding="utf-8")
    return tmp_path


def test_hybrid_channel_known_answer(tmp_path):
    root = _write(tmp_path)
    for h in (1, 5, 22):
        assert fin.hybrid_channel(root, h) == (NUM[h], 1, ""), h  # число — из блока своего горизонта; у выпуска R8 на каждом h принята ступень, резерва нет
    assert fin.hybrid_c4(root, 5) == fin.hybrid_channel(root, 5)  # прежнее имя — тот же ответ
    swapped = _write(tmp_path / "s", {1: _block(5), 5: _block(1)})  # мутант: блок другого горизонта под h
    assert fin.hybrid_channel(swapped, 1)[0] != NUM[1] and fin.hybrid_channel(swapped, 5)[0] != NUM[5]


def test_hybrid_channel_refuses_without_block_or_numbers(tmp_path):
    for bad in (None, {"id": "x", "stage": "s"}, {"id": "x", "numbers": {"m17_full": 0.5}}):  # нет блока; нет чисел; нет ступени
        with pytest.raises(SystemExit):
            fin.hybrid_channel(_write(tmp_path / str(id(bad)), {1: bad}), 1)


def test_hybrid_verified_only_for_reproduced_statuses(tmp_path):
    for status, want in (("воспроизведено", True), ("с замечаниями", True), ("ждёт проверки (R8)", False), ("не воспроизведено", False)):
        root = _write(tmp_path / status.replace(" ", "_"), {5: _block(5, verify={"status": status, "refs": []})})
        assert fin.hybrid_verified(root, 5) is want, status


def test_real_cells_hybrid_channel_comes_from_manifest_block():
    cs = C.build()
    hy = {c.h: c for c in cs if c.model == "Гибрид"}
    for h in (1, 5, 22):
        hb = L8.hybrid(h)  # канал — из манифеста выпуска; число — пересчёт из ряда (блок проверен независимо в test_gl3v_fix_r8)
        assert hy[h].rec_id == hb["id"] and "резерв" not in hy[h].status and hy[h].best == pytest.approx(hb["numbers"]["m17_full"], abs=1e-12), h
        assert hy[h].achieved == (hy[h].best <= hy[h].target), h  # достижение — по числу блока против цели, ступень принята


def test_mutant_reserve_counted_as_hybrid_is_caught(monkeypatch):
    """Резерв ниже цели и даже «с принятой ступенью» (мутант счёта ступеней) — не достижение (47); число достигнутых = число негибридных достигнутых."""
    base = lambda cs: sum(1 for c in cs if c.model != "Гибрид" and c.achieved)  # noqa: E731
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 1, "резерв = X"))
    cs = C.build()
    assert C.counters(cs)["достигнуто"][0] == base(cs) and not any(c.achieved for c in cs if c.model == "Гибрид")
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.25, 1, ""))  # ниже цели на всех h (0,300 / 0,600 / 0,700); тот же гибрид без пометки резерва и с принятой ступенью — достижение (контроль: тест различает случаи)
    cs2 = C.build()
    assert C.counters(cs2)["достигнуто"][0] == base(cs2) + 3 and all(c.achieved for c in cs2 if c.model == "Гибрид")


def test_dm_comes_from_final_zh1_not_from_dm_tekushchie():
    assert fin.DM_FILE.endswith("STAT/FINAL_ZH1.csv") and fin.HYP_FILE.endswith("STAT/FINAL_ZH5.csv")
    seen = []
    orig = src.rows
    src.rows = lambda root, rel: (seen.append(rel), orig(root, rel))[1]
    try:
        B.render()
    finally:
        src.rows = orig
    assert fin.DM_FILE in seen and not any("DM_TEKUSHCHIE" in r for r in seen)


def test_mutant_dm_not_from_final_is_caught(monkeypatch):
    """Мутант: DM из прежнего DM_TEKUSHCHIE.csv — другие строки и статусы: отказ или иной счётчик 4."""
    monkeypatch.setattr(fin, "DM_FILE", f"{src.OT}/STAT/DM_TEKUSHCHIE.csv")
    try:
        got = C.counters(C.build())["основных подтверждено"]
    except (SystemExit, KeyError):
        return  # формат другой — поймано
    assert got != (1, 9)


def test_main_dm_known_answer_from_final():
    import csv
    rs = fin.dm_main(src.ROOT)
    raw = [r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH1.csv", encoding="utf-8")) if r["family"] == "main" and r["window"] == "full"]  # независимое чтение
    assert len(rs) == len(raw) == 9
    for st in (fin.CONFIRMED, fin.PARTIAL):  # счёт модуля = независимый счёт по файлу (у R8 «частично» может быть 0)
        assert [r["status"] for r in rs].count(st) == [r["status"] for r in raw].count(st), st
    assert [r["status"] for r in rs].count(fin.CONFIRMED) >= 1 and len({r["status"] for r in raw}) >= 2  # тест различает: есть подтверждённые и иные статусы
    res = {int(r["h"]) for r in raw if r["hybrid"].startswith("резерв")}
    no_block = {h for h in (1, 5, 22) if not L8.hybrid(h)}  # резерв — только горизонт без блока канала в манифесте (R7: h22 (109); R8: каналы на всех h, резерва нет)
    assert {int(r["h"]) for r in rs if r["reserve"] == "да"} == res == no_block
    assert all(r["status"] == "недостаточно данных" for r in rs if r["reserve"] == "да")


def test_snapshot_detects_changed_input_and_new_file():
    snap = src.snapshot(src.ROOT)
    assert src.snap_diff(src.ROOT, snap) == []
    some = next(k for k in snap["files"] if k.endswith("FINAL_ZH1.csv"))
    snap["files"][some] = "0" * 64
    snap["files"]["docs/otchety/gl3v/STAT/FINAL_NEW.csv"] = "1" * 64
    assert src.snap_diff(src.ROOT, snap) == sorted([some, "docs/otchety/gl3v/STAT/FINAL_NEW.csv"])


def test_snapshot_covers_every_final_group():
    names = list(src.snapshot(src.ROOT)["files"])
    for part in ("TAB_ITOG_3.1.csv", "FIG_ITOG_3.1.png", "FIG_ITOG_REESTR.md", "FIG_UTVERZHDENIYA.md", "TAB3_SNAPSHOT.json", "STAT/FINAL_ZH1.csv", "STAT/FINAL.md",
                 "FIX/FIX_h1.json", "FIX/FIX_h5.json", "FIX/FIX_h22.json", "VERIFY_STATUS_ITOG.csv",  # R8: канал гибрида — блок манифеста FIX и реестр вердиктов (не итог цикла 4 `T4/C4/C4_FULL.md`)
                 "PROTOKOL_OTLOZH.md", "TAB/CH2/2_7_rv_stat.csv", "VERIFY_R4B.md"):
        assert any(n.endswith(part) for n in names), part


def test_deferred_check_not_done_while_protocol_is_document(tmp_path):
    p = tmp_path / fin.OTL_FILE
    p.parent.mkdir(parents=True)
    p.write_text("Статус: **документ, не исполнение.**", encoding="utf-8")
    assert fin.deferred_done(tmp_path) is False
    p.write_text("Статус: исполнено, результат в OTL/RESULT.md", encoding="utf-8")
    assert fin.deferred_done(tmp_path) is True


def test_verdicts_partial_when_something_not_checked(tmp_path):
    p = tmp_path / fin.V4B_FILE
    p.parent.mkdir(parents=True)
    p.write_text("| № | пункт | вердикт |\n|---|---|---|\n| 3 | RMSE/MAE, табл. 3.8/3.9 | **воспроизведено** 60 из 60; 3 значения — **не проверено** |\n"
                 "| 4 | `TAB_ITOG_3.5`, `T2019` | **воспроизведено** (6 ячеек) |\n", encoding="utf-8")
    v = fin.verdicts(tmp_path)
    assert v["3.8"][0] == v["3.9"][0] == "частично" and v["3.5"] == ("воспроизведено", "VERIFY_R4B п. 4")
