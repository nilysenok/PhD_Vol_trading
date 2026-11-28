"""CLI: `python3 -W ignore -m models_v2.gl3v.cov.build --write|--check|--check-known` (Р4-COV).

Пишет COVERAGE/DISSERTATION_COVERAGE.{md,csv} и COVERAGE/TSELI_12.{md,csv}. Числа читаются из файлов; без времени в тексте — сверка побайтная.
"""

from __future__ import annotations

import csv
import io
import sys

from . import cells as C
from . import matrix as M
from . import src

OUT = src.ROOT / src.OT / "COVERAGE"
FILES = ("DISSERTATION_COVERAGE.md", "DISSERTATION_COVERAGE.csv", "TSELI_12.md", "TSELI_12.csv")
THEAD = ("Модель", "h", "Цель", "Лучшая QLIKE", "Простая QLIKE", "Рекомендованная QLIKE", "Превышение цели S, %", "Проверка простоты", "Статистика", "Статус")


def md(head, rows) -> list:
    esc = lambda c: str(c).replace("|", "\\|")
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]


def csv_text(head, rows) -> str:
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return b.getvalue()


def trow(c: C.Cell) -> list:
    hyb = c.model == "Гибрид"
    best = src.f4(c.best) + (" (шкала О, ступень D1 принята на dev)" if hyb and c.h == 1 else " (резерв)" if hyb else "")
    return [c.model if not hyb else f"Гибрид ({c.rec_id})" if c.rec_id.startswith("резерв") else "Гибрид", f"h={c.h}", src.f4(c.target), best, src.f4(c.simple),
            "— (гибрид по (47): достижение не засчитывается)" if hyb else f"{src.f4(c.rec)} ({c.rec_id})",
            "—" if c.s is None else f"{c.s:.1f}".replace(".", ","), c.simp, c.stat, c.status]


def counters_md(cn: dict, mc: dict) -> list:
    a = lambda k: f"{cn[k][0]} из {cn[k][1]}"
    b = lambda k: f"{mc[k][0]} из {mc[k][1]}"
    return ["| № | Счётчик (п. 18) | Значение |", "|---|---|---|",
            f"| 1 | Численно достигнутые цели из 12 (самостоятельные: рекомендованная версия на М17 full; гибрид — по (47)) | {a('достигнуто')} |",
            f"| 2 | Окончательно принятые горизонты из 12 | {a('принято')} |",
            f"| 3 | Окончательно оформленные прогнозы семи моделей из 21 (статус «горизонт / модель завершена» в STATUSY.csv) | {a('оформлено')} |",
            f"| 4 | Статистически подтверждённые основные сравнения из 9 (DM_TEKUSHCHIE.csv, main, full) | {a('основных подтверждено')} |",
            f"| 5 | Подтверждённые гипотезы (H1.1–H1.3, full) | {a('гипотез подтверждено')} |",
            f"| 6 | Готовые первоначальные таблицы главы 3 | {b('таблицы')} (числа восстановлены: {b('таблицы 3.x, числа восстановлены')}) |",
            f"| 7 | Готовые рисунки из 9 | {b('рисунки')} |", f"| 8 | Готовые материалы для слайдов (10 слайдов блока п. 13) | {b('слайды')} |"]


def render(root=src.ROOT) -> dict:
    cs = C.build(root)
    rows = M.build(root, cs)
    cn, mc = C.counters(cs, root), M.counts(rows)
    ins = src.inputs_table(root)
    note = ["Генератор: `python3 -W ignore -m models_v2.gl3v.cov.build --write | --check | --check-known`. Времени в тексте нет: `--check` сверяет файл с пересборкой побайтно.",
            "Готовность таблицы и успешность научной гипотезы разделены (решение владельца: «Не смешивать готовность таблицы и успешность научной гипотезы.»): "
            "статус готовности — по файлам и проверкам; научная цель — отдельным столбцом.", "",
            "Входы (sha256, первые 12 знаков; закрытые файлы): " + "; ".join(f"`{p.split('/', 3)[-1]}` {h}" for p, h in ins),
            "Живые входы (`SVOD/TSELI.csv`, `SVOD/STATUSY.csv`) читаются как есть; реестр, журнал запусков, `M17_ALL.csv` и новые файлы листов Р4-T4C3, Р4-T1S, Р4-T23S не читаются (класс № 178/215)."]
    tm = ["# Главная таблица 12 ячеек и восемь счётчиков (Ж-314 п. 18, лист Р4-COV)", ""] + note + [
        "", "S = 100·(цель − факт)/цель по рекомендованной версии на М17 full (толкование (42)); S > 10 % — обязательна проверка простоты. Рекомендованные версии — по (49) "
        "(`STAT/NI_FIX.csv`; манифесты FIX переиздаст Р4-FIX). Четыре статуса — п. 4.1. Гибрид — по (47): при непринятых ступенях «резерв = <модель>», в достижения не входит; "
        "число гибрида h=1 — шкала О на ключах шкалы С (`C2H1_FULL.md`; на всех ключах — `C2H1_FULL_O.md` листа Р4-T4C3, его здесь нет).", ""] + md(THEAD, [trow(c) for c in cs]) + [
        "", "HAR-C h=5 (отдельная спецификация, КЛ1): 0,6106; точная остаётся по (49) (`NI_FIX.csv`); в строку HAR-J не входит.", "", "## Восемь счётчиков", ""] + counters_md(cn, mc) + [
        "", "Прогресс исследовательских циклов сам по себе не показатель завершения диссертации (п. 18).", ""]
    dm = ["# Матрица готовности исходных таблиц, рисунков и слайдов (Ж-314 п. 19, лист Р4-COV)", ""] + note + [
        "", "Таблицы 2.1–2.10 (блок называет «2.10» гибридные конструкции, в docx это 2.8 — `DISS/ISHODNYE.md`), 3.1–3.9 (3.9 — «девятая», в docx без подписи), рисунки 3.1–3.9, слайды 3–7, 13, 14, 16, 24, 25. "
        "Итоговый файл ищется по имени `TAB/TAB_ITOG_<н>.*` / `FIG/FIG_ITOG_<н>.*` (имя объявлено здесь); PPTX на диске нет.", ""] + md(M.HEAD, [[r[h] for h in M.HEAD] for r in rows]) + [
        "", "## Счётчики готовности (из главной таблицы и матрицы)", ""] + counters_md(cn, mc) + [""]
    return {"DISSERTATION_COVERAGE.md": "\n".join(dm), "DISSERTATION_COVERAGE.csv": csv_text(M.HEAD, [[r[h] for h in M.HEAD] for r in rows]),
            "TSELI_12.md": "\n".join(tm), "TSELI_12.csv": csv_text(THEAD, [trow(c) for c in cs])}


def cmd_write() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in render().items():
        (OUT / n).write_text(t, encoding="utf-8")
    print("записаны: " + ", ".join(FILES))
    return 0


def cmd_check() -> int:
    bad = [n for n, t in render().items() if not (OUT / n).is_file() or (OUT / n).read_text(encoding="utf-8") != t]
    print("ОТКАЗ: расходятся с пересборкой (нужен --write): " + ", ".join(bad) if bad else "сверка ок")
    return 1 if bad else 0


def cmd_known() -> int:
    from .known import run
    return run()


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check, "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: python3 -W ignore -m models_v2.gl3v.cov.build {' | '.join(cmds)} (аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
