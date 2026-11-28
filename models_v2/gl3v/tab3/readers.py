"""Чтение таблиц-входов (оригинал, воспроизведение, тест 2019, DM) и форматирование чисел."""
from __future__ import annotations

import csv
import re

from . import spec


def rows(path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    """Печатное число с запятой или знаком процента -> float; не число — None."""
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s or ""))
    return float(m.group().replace(",", ".")) if m else None


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def ckey(t: str, col: str) -> str:
    """Ключ столбца: «QLIKE H = 1» ≡ «H=1»; в docx 3.9 «h = 1 день» ≡ «h=1»."""
    c = norm(col)
    if t == "3.9":
        m = re.match(r"h=(\d+)", c)
        return f"h={m.group(1)}" if m else c
    return c[5:] if c.startswith("qlike") and len(c) > 5 else c


def fmt(x, nd: int = 4) -> str:
    return "—" if x is None or x != x else f"{x:.{nd}f}".replace(".", ",")


class Inputs:
    """Таблицы-входы: исходные числа (ISHODNYE, docx), воспроизведение (TAB_CELLS), тест 2019, DM; ключ — номер таблицы docx."""

    def __init__(self):
        self.orig, self.rep = {}, {}
        for r in rows(spec.INPUT_TABLES["ishodnye"]):
            t = r["таблица"].replace("Таблица ", "")
            if t.startswith("3.") and r["столбец"] not in ("Горизонт", "Год", "Модель", "Метрика / Модель", "(подзаголовок строки без столбцов)"):
                lab = r["строка"].split(": ", 1)[-1]
                if t == "3.9":  # три раздела (QLIKE, RMSE, MAE) повторяют названия моделей: раздел — по номеру строки docx
                    n = int(re.match(r"строка (\d+)", r["строка"]).group(1))
                    lab = ("QLIKE " if n < 5 else "RMSE (×10⁴) " if n < 8 else "MAE (×10⁴) ") + lab.replace("Гибридная модель", "Гибридная")
                self.orig[(t, norm(lab), ckey(t, r["столбец"]))] = r["значение"]
        for r in rows(spec.INPUT_TABLES["cells"]):
            self.rep[(r["таблица"], norm(r["строка"].replace("Гибридная модель", "Гибридная")), ckey(r["таблица"], r["столбец"]))] = r
        self.t19 = rows(spec.INPUT_TABLES["t2019"])
        self.final = rows(spec.INPUT_TABLES["zh1"]) + rows(spec.INPUT_TABLES["zh2"])  # итоговая статистика (Р4-DMF): основное и расширенное семейства
        self.dm_old = rows(spec.INPUT_TABLES["dm_old"])
        self.rmse_a1 = rows(spec.INPUT_TABLES["rmse_a1"])

    def o(self, t, row, col):
        return self.orig.get((t, norm(row), ckey(t, col)))

    def r(self, t, row, col):
        """(воспроизведённое число, статус воспроизведения, источник) из TAB_CELLS."""
        x = self.rep.get((t, norm(row), ckey(t, col)))
        return (x["воспроизведено"], x["статус_воспроизведения"], x["источник_воспроизведённого"]) if x else (None, "нет строки в TAB_CELLS", "")

    def t2019(self, model: str, h: int, kinds: tuple) -> dict | None:
        for k in kinds:
            for x in self.t19:
                if x["model"] == model and int(x["h"]) == h and x["tag"] == k and x["qlike_m17"]:
                    return x
        return None
