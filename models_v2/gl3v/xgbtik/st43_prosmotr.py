"""Лист ЗК-Л2 (блок X-032 п. 4): запись в журнал просмотров `PROSMOTRY.csv` о строках конца декабря 2025.

  python3 -m models_v2.gl3v.xgbtik.st43_prosmotr --write    # дописывает (append) шесть строк; повторный запуск не дублирует
  python3 -m models_v2.gl3v.xgbtik.st43_prosmotr --check    # прежний файл (префикс) побайтно прежний, записи на месте, пары есть в POPYTKI.csv, `POPYTKI.csv` не менялся

Что записано: чтение А (K8-Л2, 07.12.2026) добавило к УЖЕ ОТКРЫТЫМ парам (шесть пар старой версии и её опоры, `krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv`) строки с датой прогноза в декабре 2025 и целью
после 31.12.2025: 17 / 85 / 374 на h1 / h5 / h22. Одна строка на пару — как устроен файл (ступень, форма). Пары кругов 8–11 открыты вместе с чтением А (их строки — в `POPYTKI.csv`), повторных просмотров нет.
Столбец `krug` читается как целое и входит в счёт «повторных просмотров ≤ N» отчётов кругов (`otchet_popytki.counts`): строка с круга ≤ 11 меняла бы тексты отчётов кругов 8–11 и ломала бы
`st30_run --check`; запись внесена под номером `KRUG_ZAPISI` = 12 (не круг отбора: новых кругов нет). Новых пар не открывается; `POPYTKI.csv` не меняется.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from . import otchet_popytki as P
from .consts import DOC

KRUG_ZAPISI = 12
STAMP = "07.12.2026 16:26:02"  # время файла таблицы K8-Л2 (`krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv`) — первый просмотр чтения А
PAIRS = [("T12_18gp12", "T2c30", "h1"), ("T12_20v100", "T2c30", "h5"), ("T12_20v100", "T2a", "h22"), ("T19u25", "T2a", "h22"), ("T18gp_0", "T2c30", "h1 и h5"), ("T18gp_0", "T2a", "h22")]
DECISION = "X-026 п. 3 (чтение А), X-032 п. 4: запись внесена 08.12.2026"
NOTE = ("повторный просмотр, лист К8-Л2: чтение А добавило к открытой паре строки с датой прогноза в декабре 2025 и целью после 31.12.2025 "
        "(17 / 85 / 374 на h1 / h5 / h22; у пары — {h}); новых пар нет")
PREFIX_BYTES, PREFIX_SHA = 1375383, "d816c2d08b5bb74e67096b56b7521568d4e73af47c21b77012dd10c59fb82a33"  # PROSMOTRY.csv до записи (7241 строка + заголовок)
POPYTKI_SHA = "7356b920ef31b5f253ef6f9d66115c4530ebee61fd8acd60ed1d70400cde6d46"


def new_rows(krug: int = KRUG_ZAPISI) -> list:
    return [{"data_vremya": STAMP, "krug": krug, "stupen": s, "forma": f, "okna_otkryty": P.OPENED, "reshenie_vladeltsa": DECISION, "primechanie": NOTE.format(h=h)} for s, f, h in PAIRS]


def missing(path: Path, rows: list) -> list:
    """Строки `rows`, которых ещё нет в файле (ключ: время, круг, ступень, форма, примечание)."""
    have = {(r["data_vremya"], r["krug"], r["stupen"], r["forma"], r["primechanie"]) for r in P.read_table(path)}
    return [r for r in rows if (r["data_vremya"], str(r["krug"]), r["stupen"], r["forma"], r["primechanie"]) not in have]


def opened(popytki: Path, rows: list) -> list:
    """Пары строк, которых нет в POPYTKI.csv (новых пар не открываем): список пустой — всё открыто."""
    seen = {(r["stupen"], r["forma"]) for r in P.read_table(popytki)}
    return [(r["stupen"], r["forma"]) for r in rows if (r["stupen"], r["forma"]) not in seen]


def write(path: Path, popytki: Path, rows: list) -> int:
    """Дописывает недостающие строки; пара не открыта — ValueError до записи. Возвращает число дописанных."""
    if opened(popytki, rows):
        raise ValueError(f"пары не открыты в POPYTKI.csv: {opened(popytki, rows)}")
    todo = missing(path, rows)
    if todo:
        P.append_rows(path, P.PROSMOTRY_HEAD, todo)
    return len(todo)


def check(path: Path, popytki: Path, rows: list, prefix=(PREFIX_BYTES, PREFIX_SHA)) -> list:
    bad = []
    data = path.read_bytes()
    if hashlib.sha256(data[:prefix[0]]).hexdigest() != prefix[1]:
        bad.append("префикс PROSMOTRY.csv изменён")
    bad += [f"нет записи {r['stupen']} · {r['forma']}" for r in missing(path, rows)]
    bad += [f"пара не открыта: {p}" for p in opened(popytki, rows)]
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    path, pop = DOC / "PROSMOTRY.csv", DOC / "POPYTKI.csv"
    if hashlib.sha256(pop.read_bytes()).hexdigest() != POPYTKI_SHA:
        print("POPYTKI.csv изменён")
        return 1
    if a.write:
        print(f"дописано строк: {write(path, pop, new_rows())}")
    bad = check(path, pop, new_rows())
    print("; ".join(bad) or f"ok: префикс прежний, записей {len(PAIRS)}, POPYTKI.csv прежний")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
