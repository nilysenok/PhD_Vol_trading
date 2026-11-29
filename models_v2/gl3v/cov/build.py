"""CLI: `python3 -W ignore -m models_v2.gl3v.cov.build --write|--check|--check-known` (Р4-COV).

Пишет COVERAGE/DISSERTATION_COVERAGE.{md,csv} и COVERAGE/TSELI_12.{md,csv}. Числа читаются из файлов; без времени в тексте — сверка побайтная.
"""

from __future__ import annotations

import csv
import io
import json
import sys

from . import cells as C
from . import itog as I
from . import matrix as M
from . import src
from . import status as S

OUT = src.ROOT / src.OT / "COVERAGE"
SNAP = "COV_SNAPSHOT.json"  # снимок sha входов; пишется при --write, --check сверяет входы с ним (класс № 178)
FILES = ("DISSERTATION_COVERAGE.md", "DISSERTATION_COVERAGE.csv", "TSELI_12.md", "TSELI_12.csv", "STATUSY.md", "STATUSY.csv")
SHEAD = ("модель", "h", "статус", "определение", "основание", "источник")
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
    best = src.f4(c.best) + (" (шкала О, цикл 4: ступень D1)" if hyb and c.h == 1 else " (шкала О, цикл 7: C7 ANC, принят на dev; резерв HAR-C — справочно)" if hyb and c.h == 5 else " (резерв)" if hyb else "")
    return [c.model if not hyb else f"Гибрид ({c.rec_id})" if c.rec_id.startswith("резерв") else "Гибрид", f"h={c.h}", src.f4(c.target), best, src.f4(c.simple),
            "— (гибрид, простой версии нет; достижение — при принятой ступени и цели на full)" if hyb and c.h == 5 else "— (гибрид по (47): достижение не засчитывается)" if hyb else f"{src.f4(c.rec)} ({c.rec_id})",
            "—" if c.s is None else f"{c.s:.1f}".replace(".", ","), c.simp, c.stat, c.status]


def counters_md(cn: dict, mc: dict) -> list:
    a = lambda k: f"{cn[k][0]} из {cn[k][1]}"
    b = lambda k: f"{mc[k][0]} из {mc[k][1]}"
    return ["| № | Счётчик (п. 18) | Значение |", "|---|---|---|",
            f"| 1 | Численно достигнутые цели из 12 (самостоятельные: рекомендованная версия на М17 full; гибрид — по (47)) | {a('достигнуто')} |",
            f"| 2 | Окончательно принятые горизонты из 12 (нужна отложенная проверка, п. 20; `STATUSY.csv`) | {a('принято')} |",
            f"| 3 | Оформленные прогнозы семи моделей из 21: статус «горизонт завершён» в `STATUSY.csv` (до отложенной проверки; резерв гибрида и GJR, LSTM, GRU со статусом (69) «завершена без циклов, заморожена» не входят) | {a('оформлено')} |",
            f"| 4 | Статистически подтверждённые основные сравнения из 9 (`STAT/FINAL_ZH1.csv`, main, full, Холм m = 9; «подтверждена частично» — отдельно: {a('основных частично')}) | {a('основных подтверждено')} |",
            f"| 5 | Подтверждённые гипотезы H1.1–H1.3 (девять пар гипотеза × h; `STAT/FINAL_ZH5.csv`, full; «частично» — отдельно: {a('гипотез частично')}) | {a('гипотез подтверждено')} |",
            f"| 6 | Готовые первоначальные таблицы главы 3 (итоговый файл: {b('таблицы 3.x, итоговый файл')}; числа восстановлены: {b('таблицы 3.x, числа восстановлены')}) | {b('таблицы')} |",
            f"| 7 | Готовые рисунки из 9 | {b('рисунки')} |", f"| 8 | Готовые материалы для слайдов (10 слайдов блока п. 13) | {b('слайды')} |"]


def _note(root) -> list:
    ins = src.inputs_table(root)
    return ["Генератор: `python3 -W ignore -m models_v2.gl3v.cov.build --write | --check | --check-known`. Времени в тексте нет: `--check` сверяет входы со снимком `COV_SNAPSHOT.json` и файл с пересборкой побайтно.",
            "Готовность таблицы и успешность научной гипотезы разделены (решение владельца: «Не смешивать готовность таблицы и успешность научной гипотезы.»): "
            "статус готовности — по файлам и проверкам; научная цель — отдельным столбцом.", "", I.DEFINITION, "",
            "Входы (sha256, первые 12 знаков; закрытые файлы по одному, итоговые — по группе): " + "; ".join(f"`{p.split('/', 3)[-1]}` {h}" for p, h in ins),
            "Живые входы (`SVOD/TSELI.csv`, `SVOD/STATUSY.csv`) читаются как есть; реестр, журнал запусков, `M17_ALL.csv` и новые файлы листов не читаются (класс № 178/215)."]


def _tseli(cs, cn, mc, note, controls="") -> list:
    return ["# Главная таблица 12 ячеек и восемь счётчиков (Ж-314 п. 18, лист Р4-COV2)", ""] + note + [
        "", "S = 100·(цель − факт)/цель по рекомендованной версии на М17 full (толкование (42)); S > 10 % — обязательна проверка простоты. Рекомендованная версия — по действующему FIX (толкование (68): `T1S4.h1.R1` HAR-J h1 и `T1S4.h5.Cjfe` HAR-J h5 — со скачками, (101), (107); `T2S2.D1` XGBoost h5, `T3S2.R2` LightGBM h5, `T2S2.K3` XGBoost h22; от неё считаются S и сводка SVOD); "
        "если решение (49) (`STAT/NI_FIX.csv`) названо другой версией, она видна в столбце «Проверка простоты». Четыре статуса — п. 4.1; «окончательно принят» назначает `STATUSY.md`. "
        "Гибрид — по (47), (63): число — итог цикла 4 на full, шкала О (`T4/C4/C4_FULL.md`); при непринятых ступенях «резерв = <модель>», в достижения не входит; "
        "h5 с выпуска FIX R7 — итог цикла 7 (`T4/C7/C7_FULL.md`, C7 ANC принят на dev, (109)), резерв HAR-C — справочная строка, не достижение гибрида. "
        "Статистика — `STAT/FINAL_ZH1.csv` (девять основных DM, Холм m = 9), не `DM_TEKUSHCHIE.csv`.", ""] + md(THEAD, [trow(c) for c in cs]) + [
        "", "HAR-C h=5 (отдельная спецификация, КЛ1): 0,6106; точная остаётся по (49) (`NI_FIX.csv`); в строку HAR-J не входит.", ""] + ([controls, ""] if controls else []) + ["## Восемь счётчиков", ""] + counters_md(cn, mc) + [
        "", "Прогресс исследовательских циклов сам по себе не показатель завершения диссертации (п. 18).", ""]


def _matrix(rows, cn, mc, note) -> list:
    return ["# Матрица готовности исходных таблиц, рисунков и слайдов (Ж-314 п. 19, лист Р4-COV2)", ""] + note + [
        "", "Таблицы 2.1–2.10 (блок называет «2.10» гибридные конструкции, в docx это 2.8 — `DISS/ISHODNYE.md`), 3.1–3.9 (3.9 — «девятая», в docx без подписи), рисунки 3.1–3.9, слайды 3–7, 13, 14, 16, 24, 25. "
        "Номера таблиц — по docx; имя итогового файла — по нумерации блока: docx 3.3 → `TAB_ITOG_3.9`, 3.4 → 3.3, 3.5 → 3.4, 3.6 → 3.5, 3.7 → 3.6, 3.8 → 3.7, 3.9 → 3.8 (заголовки `TAB_ITOG_*.md`). "
        "Итоговый файл — `TAB/TAB_ITOG_<н>.csv`,`FIG/FIG_ITOG_<н>.csv`, у таблиц главы 2 — `TAB/CH2/2_<н>_*.csv`; независимая проверка — у таблиц и рисунков главы 3 `VERIFY_STATUS_ITOG.csv` (последняя строка объекта, sha итогового файла), у таблиц главы 2 `VERIFY_R4B.md`; "
        "слайды — `PRES/SLAJD_<н>.md` (каталога нет — «ждёт Р4-PRES»); PPTX на диске нет. Определение «готова» — в начале файла.", ""] + md(
        M.HEAD, [[r[h] for h in M.HEAD] for r in rows]) + ["", "## Счётчики готовности (из главной таблицы и матрицы)", ""] + counters_md(cn, mc) + [""]


def _status_md(rs, note) -> list:
    dfs = [f"| {k} | {d} | {ref} |" for k, (d, ref) in S.DEFS.items()]
    return ["# Статусы семи моделей на трёх горизонтах (Ж-314 п. 18–20, лист Р4-COV2)", ""] + note + [
        "", "## Определения статусов (каждое — со ссылкой на пункт блока `docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md` или на толкование)", "",
        "| Статус | Определение | Пункт |", "|---|---|---|"] + dfs + ["", "## Статусы", ""] + md(SHEAD, [[r[h] for h in SHEAD] for r in rs]) + [""]


def render(root=src.ROOT) -> dict:
    cs = C.build(root)
    rows, rs = M.build(root, cs), S.rows(cs, root)
    bad = S.undefined(rs)
    if bad:
        raise SystemExit(f"ОТКАЗ: статус без определения: {bad}")
    cn, mc, note = C.counters(cs, root), M.counts(rows), _note(root)
    mrows = [[r[h] for h in M.HEAD] for r in rows]
    return {"DISSERTATION_COVERAGE.md": "\n".join(_matrix(rows, cn, mc, note)), "DISSERTATION_COVERAGE.csv": csv_text(M.HEAD, mrows),
            "TSELI_12.md": "\n".join(_tseli(cs, cn, mc, note, src.controls_line(root))), "TSELI_12.csv": csv_text(THEAD, [trow(c) for c in cs]),
            "STATUSY.md": "\n".join(_status_md(rs, note)), "STATUSY.csv": csv_text(SHEAD, [[r[h] for h in SHEAD] for r in rs])}


def cmd_write() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    texts = render()  # сначала считаем (отказ — до записи), потом снимок и файлы
    (OUT / SNAP).write_text(json.dumps(src.snapshot(src.ROOT), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for n, t in texts.items():
        (OUT / n).write_text(t, encoding="utf-8")
    print("записаны: " + ", ".join(FILES + (SNAP,)))
    return 0


def cmd_check() -> int:
    if not (OUT / SNAP).is_file():
        print(f"ОТКАЗ: нет снимка {SNAP} (нужен --write)")
        return 1
    moved = src.snap_diff(src.ROOT, json.loads((OUT / SNAP).read_text(encoding="utf-8")))
    if moved:
        print("ОТКАЗ: входы изменены после снимка (нужен --write): " + ", ".join(m.replace(src.OT + "/", "") for m in moved))
        return 1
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
