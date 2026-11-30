"""Слайд: накопление ячеек-источников, таблиц и формулировок; подпись гибрида по (47); вывод в Markdown."""
from __future__ import annotations

import re

from . import win as W
from .src import FINAL, BuildError, Src, cm

STATUSES = ("подтверждается", "изменено", "снято")
CEILING = "Числа гибрида — потолок: каналы выбраны после просмотра результатов (114), вне выборки не подтверждены; окончательное подтверждение — отложенная проверка Ж7."
H1_OFF = "H1 (официальная"


def final_row(src: Src, hyp: str, h: int) -> dict:
    return src.row(FINAL, starts={"Гипотеза": hyp}, **{"Горизонт": f"h{h}", "window": "full"})


CHAN = re.compile(r"^(T4C\d+H\d+\.F: \S+) = ")


def chan(src: Src, h: int) -> str:
    """Канал гибрида на горизонте h выпуска FIX R8 («T4C8H5.F: P5½») из столбца «hybrid» официальной строки H1; нет подписи — отказ."""
    m = CHAN.match(final_row(src, H1_OFF, h)["hybrid"])
    if not m:
        raise BuildError(f"{FINAL}: h{h}: в столбце «hybrid» нет подписи канала «T4C<цикл>H<h>.F: <ступень> = …» — гибрид нельзя подписывать без канала (114)")
    return m.group(1)


def caveat(src: Src, h: int) -> str:
    """Оговорка статуса канала (после «ключи FIX; »): «исследовательская, после просмотра (114): …» или «принята по R1 на dev (114); …»."""
    parts = final_row(src, H1_OFF, h)["hybrid"].split("; ключи FIX; ")
    if len(parts) != 2:
        raise BuildError(f"{FINAL}: h{h}: в столбце «hybrid» нет оговорки статуса канала после «; ключи FIX; »")
    return parts[1].strip().replace("; ", ", ")  # одной ячейкой: «;» делит подписи в `claims.mention_segments`


def hyb(src: Src, h: int, name: str = "Гибрид") -> str:
    """Подпись гибрида на горизонте h: канал выпуска FIX R8 в скобках (резерва по (47) у выпуска R8 нет)."""
    return f"{name} h{h} ({chan(src, h)})"


def vshort(src: Src, row: dict, h: int) -> str:
    """Короткий вывод строки: статус и отметка об отложенной проверке."""
    v = row["Вывод"]
    head = W.combine(re.split(r"[:;]", v)[0].strip(), W.oos_row(src, row["Гипотеза"], h))  # окно 2022–2025 рядом с full (Ж-324 п. 8)
    if "отложенная проверка" in v:
        head += "; окончательное подтверждение — отложенная проверка Ж7"
    return head


class Slide:
    def __init__(self, num: int, title: str, src: Src):
        self.num, self.title, self.src = num, title, src
        src.touched = {}
        self.status = ""
        self.orig: list[tuple[str, str]] = src.quotes(num)
        self.cells: list[tuple[str, str, str]] = []
        self.tables: list[tuple[str, list[str], list[list[str]], str]] = []
        self.prop: list[str] = []
        self.notes: list[str] = []

    def get(self, label: str, rel: str, col: str, fmt=cm, tag: str | None = None, starts: dict | None = None, **eq) -> str:
        row = self.src.row(rel, starts=starts, **eq)
        v = fmt(row[col])
        desc = tag or ", ".join(f"{k}={x}" for k, x in eq.items() if k != "window")
        self.cells.append((label, v, f"`{rel.split('/gl3v/')[-1]}` · {desc} · «{col}»"))
        return v

    def final(self, label: str, hyp: str, h: int, col: str, fmt=cm, hybrid: bool = False) -> str:
        """Ячейка FINAL_ZH5 (окно full). hybrid=True — подпись гибрида по (47) дописывается к названию величины."""
        if hybrid:
            label = f"{label}: {hyb(self.src, h)}"
        tag = re.split(r"[:(]", hyp)[0].strip() if hyp.startswith(("H1", "H1.")) else hyp
        return self.get(label, FINAL, col, fmt, tag=f"{tag}, h{h}", starts={"Гипотеза": hyp},
                        **{"Горизонт": f"h{h}", "window": "full"})

    def vfinal(self, label: str, hyp: str, h: int) -> str:
        """Ячейка статуса строки FINAL_ZH5 (окно full) с окном 2022–2025 рядом; подпись гибрида — по (47)."""
        v = vshort(self.src, final_row(self.src, hyp, h), h)
        self.cells.append((f"{label}: {hyb(self.src, h)}", v, f"`STAT/FINAL_ZH5.csv`, `STAT/R11_ZNACH.csv` · {re.split(r'[:(]', hyp)[0].strip()}, h{h} · «Вывод», «Статус, 2022–2025»"))
        return v

    def overall(self, label: str = "Вывод H1 по трём горизонтам") -> str:
        """Итог H1 по трём горизонтам: статус full, согласованный с окном 2022–2025 (`win.overall`)."""
        row = self.src.row(FINAL, starts={"Гипотеза": "H1 (официальная формулировка): все три"}, window="full")
        v = W.overall(self.src, row["Вывод"].split(" (по")[0])
        self.cells.append((label, v, "`STAT/FINAL_ZH5.csv`, `STAT/R11_ZNACH.csv` · H1, все три горизонта · «Вывод», «Статус, 2022–2025»"))
        return v

    def table(self, title: str, header: list[str], rows: list[list[str]], ref: str) -> None:
        self.tables.append((title, header, rows, ref))

    def mentions_hybrid(self) -> bool:
        parts = [a for a, _, _ in self.cells] + self.prop + self.notes + [t for t, _, _, _ in self.tables] + [" ".join(r) for _, _, rows, _ in self.tables for r in rows]
        return any("гибрид" in p.lower() for p in parts)

    def render(self) -> str:
        if self.mentions_hybrid() and CEILING not in self.notes:  # числа гибрида — только с «потолок» и «после просмотра» (Р7-SVOD10)
            self.notes.append(CEILING)
        for (hyp, h), r in sorted(self.src.touched.items(), key=lambda kv: (kv[0][1], kv[0][0])):  # окно 2022–2025: p Холма и Δ каждой использованной строки — ячейками-источниками
            c = (f"p Холма окна {W.WIN}: {hyp}, h{h}", cm(r["p Холма, 2022–2025"]), f"`STAT/R11_ZNACH.csv` · {hyp}, h{h} · «p Холма, 2022–2025»")
            if c not in self.cells:
                self.cells.append(c)
        o = [f"# Слайд {self.num} — {self.title}", "", f"Статус: **{self.status}**", "",
             "## Первоначальное утверждение", ""]
        o += [f"- «{q}» (`{rel}`)" for rel, q in self.orig]
        o += ["", "## Новые числа (генератор `models_v2/gl3v/pres`, ячейка-источник)", ""]
        if self.cells:
            o += ["| величина | значение | ячейка-источник |", "|---|---|---|"]
            o += [f"| {a} | {b} | {c} |" for a, b, c in self.cells]
        else:
            o.append("Числа — в таблицах ниже; ячейки-источники указаны в подписи каждой таблицы.")
        for title, head, rows, ref in self.tables:
            o += ["", f"**{title}** (источник: {ref})", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            o += ["| " + " | ".join(r) + " |" for r in rows]
        o += ["", "## Предлагаемая формулировка", ""] + [f"- {p}" for p in self.prop]
        o += ["", "## Оговорки", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(o) + "\n"
