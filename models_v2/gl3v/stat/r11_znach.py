"""Р8-STAT (Ж-324 п. 5, 8, 3; толкование (131)): значимость гибрида выпуска FIX из манифеста — семейства R10 плюс новое семейство «сильнейшие модели главы вне четырёх основных»,
full и окно 2022–2025 рядом, блочный бутстрап p и MDE окна 2022–2025.

`python3 -W ignore -m models_v2.gl3v.stat.r11_znach --write | --check | --check-known`. Одно определение с R10: строки full, сортировка, форматы, окно 2022–2025 и Холм основных семейств берутся из
`stat.r9_znach`, `stat.r10_oos`, `final_stat` (функции импортируются, не копируются). Номер выпуска и канал гибрида — из манифестов FIX (`release`, блок `hybrid`), не литералы.
Новое: (1) семейство «сильнейшие» — HAR-C h5, h22 (КЛ1), GRU, LSTM × 3 h (КЛ — из `KAL/KAL_OSN.csv`, таблица (а) отчёта), Холм m = 8 внутри семейства (`r11_calc`); (2) p блочного бутстрапа и MDE на окне 2022–2025
для всех строк; (3) пометка «эффект ниже MDE окна» — где незначимость есть недостаток мощности; (4) Δ % стресса 2020-02…04 (изученный период, справочно — не отложенная выборка).
`--check` пересобирает отчёт из снимка `STAT/INPUTS/r11_znach_ZH.json` (закрытый выпуск не зависит от живых таблиц); изменение живых входов — предупреждение. Выходы R9 и R10 не трогаются.
Числа в текст не вписываются: все — из ячеек источников и снимка. Данные ≥ 2026-03-02 не читаются (ряды ≤ 2025).
Модули: расчёт строк — `r11_eval.py`, сборка текста и CSV — `r11_text.py` (имена re-экспортированы здесь).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from . import r9_znach as Z  # noqa: E402
from . import r11_known  # noqa: E402
from .r11_eval import (HARC22, HARC_KL, M7, ZnachError, _eval, adjust, compute, consistency, kal_rows, release_of, sha_rows, strong_specs)  # noqa: E402,F401
from .r11_text import (ALL_COLS, FAM_NEW, KAL, NEW_FAM_KEY, NOTE_OOS, OOS_COLS, SNAP, _count, _mde_by_h, _oos_cells, build_rows, text)  # noqa: E402,F401

ROOT, P, SRC, COLS = Z.ROOT, Z.P, Z.SRC, Z.COLS
OUT_MD, OUT_CSV = P + "STAT/R11_ZNACH.md", P + "STAT/R11_ZNACH.csv"


def cmd_write(root: Path) -> int:
    try:
        inp = Z.read_live(root)
        rows = compute(root)
        inp["OOS"] = {"sha": sha_rows(rows), "rows": rows}
        inp["RELEASE"] = release_of(root)
        inp["KAL_SHA"] = hashlib.sha256((root / KAL).read_bytes()).hexdigest()
        bad = consistency(inp, rows)
        if bad:
            raise ZnachError("окно 2022–2025 не сходится с источником: " + "; ".join(bad))
    except ZnachError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    md, cs = text(inp, Z.head_sha(root))
    (root / SNAP).parent.mkdir(parents=True, exist_ok=True)
    (root / SNAP).write_text(json.dumps(inp, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (root / OUT_MD).write_text(md, encoding="utf-8")
    (root / OUT_CSV).write_text(cs, encoding="utf-8")
    print(f"записаны: {OUT_MD}, {OUT_CSV}, {SNAP}")
    return 0


def cmd_check(root: Path) -> int:
    for rel in (SNAP, OUT_MD, OUT_CSV):
        if not (root / rel).is_file():
            print(f"ОТКАЗ: нет файла {rel} (нужен --write)")
            return 1
    inp = json.loads((root / SNAP).read_text(encoding="utf-8"))
    bad = [] if sha_rows(inp["OOS"]["rows"]) == inp["OOS"]["sha"] else ["строки окна 2022–2025 в снимке не совпали со своим sha"]
    bad += consistency(inp, inp["OOS"]["rows"])
    md, cs = text(inp, "нет git")
    if Z.norm((root / OUT_MD).read_text(encoding="utf-8")) != Z.norm(md):
        bad.append(f"{OUT_MD} расходится с пересборкой из снимка")
    if (root / OUT_CSV).read_text(encoding="utf-8") != cs:
        bad.append(f"{OUT_CSV} расходится с пересборкой из снимка")
    try:
        live = Z.read_live(root)
        if any(live[k]["sha"] != inp[k]["sha"] for k in live if k in inp) or hashlib.sha256((root / KAL).read_bytes()).hexdigest() != inp["KAL_SHA"] or release_of(root) != inp["RELEASE"]:
            print("предупреждение: живые таблицы или манифесты изменены после снимка (закрытый выпуск сверяется со снимком; нужен --write после заморозки)")
    except (ZnachError, OSError):
        pass
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("сверка ок")
    return 0


def cmd_known(root: Path) -> int:
    bad = r11_known.failures()
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("известные ответы ок")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check, "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: python3 -W ignore -m models_v2.gl3v.stat.r11_znach --write | --check | --check-known", file=sys.stderr)
        return 2
    return cmds[argv[0]](ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
