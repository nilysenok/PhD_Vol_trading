"""Слайд: накопление ячеек-источников, таблиц и формулировок; подпись гибрида по (47); вывод в Markdown."""
from __future__ import annotations

import re

from .src import FINAL, BuildError, Src, cm

STATUSES = ("подтверждается", "изменено", "снято")
H1_OFF = "H1 (официальная"


def final_row(src: Src, hyp: str, h: int) -> dict:
    return src.row(FINAL, starts={"Гипотеза": hyp}, **{"Горизонт": f"h{h}", "window": "full"})


def reserve(src: Src, h: int) -> str | None:
    """Имя резерва на h5/h22 из «Вывод» официальной строки H1; h1 — гибрид построен (None). Нет слова «резерв» — отказ (47)."""
    if h in (1, 5):  # h5 с выпуска FIX R7 — C7 ANC, принят на dev ((109)); резерва как канала гибрида нет
        return None
    v = final_row(src, H1_OFF, h)["Вывод"]
    m = re.search(r"резерв = ([^(;]+?) \(", v)
    if not m:
        raise BuildError(f"{FINAL}: h{h}: в «Вывод» нет «резерв = …» — гибрид h5/h22 нельзя подписывать как гибрид (47)")
    return m.group(1).strip()


def hyb(src: Src, h: int, name: str = "Гибрид") -> str:
    """Подпись гибрида на горизонте h: h1 — гибрид; h5/h22 — «резерв = модель», не достижение (47)."""
    r = reserve(src, h)
    if h == 5:
        return f"{name} h5 (C7 ANC, принят на dev; резерв HAR-C — справочно)"
    return f"{name} h{h}" if r is None else f"{name} h{h} (резерв = {r}, не достижение гибрида)"


def vshort(src: Src, row: dict, h: int) -> str:
    """Короткий вывод строки: статус, резерв (если есть), отметка об отложенной проверке."""
    v = row["Вывод"]
    head = re.split(r"[:;]", v)[0].strip()
    if "резерв" in v and h not in (1, 5):
        head += f" (гибрид не построен, резерв = {reserve(src, h)})"
    if "отложенная проверка" in v:
        head += "; окончательное подтверждение — отложенная проверка Ж7"
    return head


class Slide:
    def __init__(self, num: int, title: str, src: Src):
        self.num, self.title, self.src = num, title, src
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

    def table(self, title: str, header: list[str], rows: list[list[str]], ref: str) -> None:
        self.tables.append((title, header, rows, ref))

    def render(self) -> str:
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
