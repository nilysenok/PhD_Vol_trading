"""Раздел 5: проект таблицы 2.8 (лист tabl28), новая форма: гиперпараметры «исходная → итоговая» с отметкой выхода за диапазон 2.6, графа «как получено»,
потолок числа деревьев, состав модели, точные версии. Числа — из csv tabl28; две строки блока состава, которых нет в csv, читаются из таблицы в TABL_2_8_PROEKT.md."""
from __future__ import annotations

from collections import Counter

from .itog_base import Data, md_table
from .itog_s0 import HS, POT
from .itog_s4 import TAB, range_note

TOCH = "tabl28/TABL_2_8_TOCHNYE.csv"
MD = "tabl28/TABL_2_8_PROEKT.md"
MODEL = ("число входов", "перечень / правило отбора входов", "число деревьев (факт по якорям)", "калибровка (КЛ)", "частота переоценки", "зёрна")
LONG = 80
HOW = "как получено итоговое значение"
MD_ROWS = ("усреднение зёрен", "итоговый прогноз для пользователя")


def hyper_names(D: Data) -> list[str]:
    seen = dict.fromkeys(r["параметр"] for r in D.table(TAB))
    return [p for p in seen if p not in MODEL]


def cell(D: Data, p: str, h: int, col_val: str, col_rng: str) -> str:
    r = D.one(TAB, h=h, **{"параметр": p})
    mark = " *" if r is not None and r.get(col_rng) == "нет" else ""
    return D.txt(r, col_val) + mark


def hyper_table(D: Data) -> tuple[list[str], list[str]]:
    rows, skipped = [], []
    for p in hyper_names(D):
        cells = [f"{cell(D, p, h, 'исходная: значение', 'исходная в диапазоне docx')} → {cell(D, p, h, 'итоговая: значение', 'итоговая в диапазоне docx')}" for h in HS]
        if any(len(c) > LONG for c in cells):
            skipped.append(p)
            continue
        rows.append([p, D.txt(D.one(TAB, h=HS[0], **{"параметр": p}), "диапазон поиска в диссертации (docx 2.6)")] + cells)
    vers = {h: D.txt(D.one(TAB, h=h, **{"параметр": "max_depth"}), "итоговая версия") for h in HS}
    head = ["параметр", "диапазон 2.6"] + [f"h{h}: исходная → итоговая ({vers[h]})" for h in HS]
    return md_table(head, rows), skipped


def how_table(D: Data) -> list[str]:
    rows = [[p] + [D.txt(D.one(TAB, h=h, **{"параметр": p}), HOW) for h in HS] for p in hyper_names(D)]
    return md_table(["параметр", "h1", "h5", "h22"], rows)


def how_counts(D: Data) -> str:
    c = Counter(r[HOW] for r in D.table(TAB) if r["параметр"] not in MODEL)
    return "; ".join(f"{k} — {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))


def out_of_range(D: Data) -> tuple[int, int]:
    """Значения исходной (params_h*.json) против диапазонов 2.6: сколько вне диапазона из скольких, по всем горизонтам."""
    sub = [r for r in D.table(TAB) if r["исходная в диапазоне docx"] in ("да", "нет")]
    return sum(r["исходная в диапазоне docx"] == "нет" for r in sub), len(sub)


def ceiling_table(D: Data) -> list[str]:
    rows = []
    for r in D.table(POT):
        rows.append([f"h{r['h']}", r["итоговая версия"], r["режим числа деревьев"], r["потолок / фиксированное число"],
                     f"{D.i(r, 'моделей с числом деревьев = потолку')} из {D.i(r, 'моделей (якорь × зерно)')}", D.pc(r, "доля, %", 1), r["пометка"]])
    return md_table(["h", "версия", "режим", "потолок / число деревьев", "моделей с числом деревьев = потолку", "доля", "пометка"], rows)


def ceiling_line(D: Data) -> str:
    return "Потолок деревьев достигнут: " + "; ".join(f"h{r['h']} ({r['итоговая версия']}) — {D.i(r, 'моделей с числом деревьев = потолку')} из {D.i(r, 'моделей (якорь × зерно)')}" for r in D.table(POT)) + "."


def md_row(D: Data, name: str) -> list[str]:
    p = D.base / MD
    for line in (p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        if line.startswith(f"| {name} |"):
            return [c.strip() for c in line.strip("|").split("|")][1:]
    return [D.gap(MD, f"нет строки «{name}»")] * len(HS)


def model_block(D: Data) -> list[str]:
    rows = [[p] + [D.txt(D.one(TAB, h=h, **{"параметр": p}), "итоговая: значение") for h in HS] for p in MODEL]
    rows += [[n] + md_row(D, n) for n in MD_ROWS]
    return md_table(["элемент", "h1", "h5", "h22"], rows)


def exact_table(D: Data) -> list[str]:
    rows = [[f"h{r['h']}", r["точная версия"], r["role (манифест)"], r["КЛ"], r["число входов"], D.d(r, "М17 dev"), D.d(r, "М17 full (с КЛ)")] for r in D.table(TOCH)]
    return md_table(["h", "версия", "роль в манифесте", "КЛ", "входов", "М17 dev", "М17 full (с КЛ)"], rows)


def section5(D: Data) -> list[str]:
    tbl, skipped = hyper_table(D)
    bad, tot = out_of_range(D)
    out = ["## 5. Проект таблицы 2.8 (только проект; текст диссертации не правится)", "",
           "### 5.1. Гиперпараметры: исходная → итоговая (* — значение вне диапазона таблицы 2.6)", ""] + tbl
    out += ["", f"Не вошли в таблицу (длинные значения): {', '.join(skipped)}; полностью — `docs/plany/xgb/tabl28/TABL_2_8_PROEKT.md`, `TABL_2_8_PROEKT.csv` (путь источника у каждой ячейки), "
            "сверка значений с диапазонами — `TABL_2_8_SVERKA.csv`.", "", f"Значения исходной вне диапазонов таблицы 2.6: {bad} из {tot}. По горизонтам:", ""] + range_note(D)
    out += ["", "### 5.2. Как получено итоговое значение", ""] + how_table(D) + ["", f"Число ячеек по способам получения (по трём горизонтам): {how_counts(D)}."]
    out += ["", "### 5.3. Потолок числа деревьев", ""] + ceiling_table(D) + ["", ceiling_line(D)]
    out += ["", "### 5.4. Состав модели, не входящий в гиперпараметры", ""] + model_block(D)
    out += ["", "### 5.5. Точные версии (по манифестам выпуска; справка)", ""] + exact_table(D)
    return out
