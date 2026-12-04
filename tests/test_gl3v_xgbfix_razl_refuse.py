"""Лист Р, дополнение 04.12 (круг 2): `razl_run --write` отказывает без записи, если записанное в манифесте число узла не воспроизвелось из рядов (сошлось = «нет»).
Подмена — копия манифеста во временном каталоге (`D.FIX5` указывает на неё на время теста); боевые файлы не меняются."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.xgbfix import razl_build as B, razl_data as D, razl_run as RUN

SID = "T2U.Kv.r2"


def forged_manifest(tmp_path, key: str, delta: float):
    d = json.loads(D.FIX5.read_text(encoding="utf-8"))
    v = next(x for x in d["versions"] if x["series_id"] == SID)
    old = v["numbers"][key]
    v["numbers"][key] = old + delta
    p = tmp_path / "FIX_h5.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p, old


def test_write_refuses_without_any_file_when_recorded_number_is_not_reproduced(tmp_path, monkeypatch):
    p, old = forged_manifest(tmp_path, "m17_full", 0.01)  # записанное число (КЛ1, full) сдвинуто на 0,01; допуск сверки 1e-9
    monkeypatch.setattr(D, "FIX5", p)
    out = tmp_path / "razl_out"
    with pytest.raises(SystemExit) as e:
        RUN.write(out)
    assert "ОТКАЗ без записи" in str(e.value) and SID in str(e.value) and f"{old + 0.01:.6f}" in str(e.value)  # называется ряд, записанное и пересчитанное числа
    assert not out.exists()  # ни каталога, ни csv, ни md


def test_mutant_without_refusal_writes_files_so_the_test_above_is_not_vacuous(tmp_path, monkeypatch):
    p, _ = forged_manifest(tmp_path, "m17_full", 0.01)
    monkeypatch.setattr(D, "FIX5", p)
    monkeypatch.setattr(RUN, "unreproduced", lambda T: [])  # мутант: отказа нет
    out = tmp_path / "razl_mut"
    RUN.write(out)
    assert (out / RUN.MD).exists()  # без отказа запись с подменённым числом проходит — тест отказа это ловит


def test_unreproduced_lists_only_failed_rows_and_is_empty_on_honest_input():
    T = B.build()
    assert RUN.unreproduced(T) == []  # честный вход: все записанные числа воспроизведены
    T["VOSPR"].loc[0, "сошлось"] = "нет"
    assert len(RUN.unreproduced(T)) == 1 and "записано" in RUN.unreproduced(T)[0]
    T["VOSPR"].loc[0, "сошлось"] = "ряда нет в копии"
    assert RUN.unreproduced(T) == []  # отсутствие ряда — не «число не воспроизвелось» (отдельная графа таблицы)


def test_write_with_honest_input_still_writes_every_file(tmp_path):
    out = tmp_path / "razl_ok"
    RUN.write(out)
    assert sorted(p.name for p in out.iterdir()) == sorted([*RUN.FILES.values(), RUN.MD])
    assert RUN.check(out) == []  # то, что записано, проходит собственную проверку (и вход sha совпадает с текущим)
