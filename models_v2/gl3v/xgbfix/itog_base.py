"""Итоговый отчёт XGBoost (лист И): чтение csv листов, числа с запятой, реестр пропусков «нет в csv листа …».
Все числа отчёта приходят отсюда из csv; цели владельца — из `docs/plany/xgb/itog/TSELI.csv` (графа «источник: путь:строка»)."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
XGB = "docs/plany/xgb"
GOALS = "itog/TSELI.csv"
MINUS = "−"
PMIN = 1e-4


def num_ok(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and not math.isnan(x)


def dec(x, nd: int = 4) -> str:
    """0,6228 — десятичная запятая; знак минус — U+2212."""
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return (MINUS if x < 0 and float(s.replace(",", ".")) != 0 else "") + s


def pct(x, nd: int = 2, sign: bool = False) -> str:
    """Число уже в процентах: −8,56 % / +7,86 %."""
    s = dec(x, nd)
    return (("+" + s) if sign and x > 0 and not s.startswith(MINUS) else s) + " %"


def frac_pct(x, nd: int = 2) -> str:
    return pct(100.0 * x, nd)


def pval(x) -> str:
    return "<" + dec(PMIN, 4) if x < PMIN else dec(x, 4)


def intf(x) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


class Row(dict):
    """Строка csv; `src` — путь файла относительно docs/plany/xgb."""
    src: str = ""


class Data:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.base = self.root / XGB
        self._c: dict[str, list[Row]] = {}
        self.gaps: list[tuple[str, str, str]] = []

    def gap(self, rel: str, what: str) -> str:
        item = (rel.split("/")[0], rel, what)
        if item not in self.gaps:
            self.gaps.append(item)
        return f"нет в csv листа {item[0]}"

    def table(self, rel: str) -> list[Row]:
        if rel not in self._c:
            p = self.base / rel
            rows: list[Row] = []
            if not p.exists():
                self.gap(rel, "файла нет")
            else:
                with p.open(encoding="utf-8", newline="") as fh:
                    for r in csv.DictReader(fh):
                        row = Row(r)
                        row.src = rel
                        rows.append(row)
            self._c[rel] = rows
        return self._c[rel]

    def find(self, rel: str, **where) -> list[Row]:
        return [r for r in self.table(rel) if all(r.get(k) == str(v) for k, v in where.items())]

    def one(self, rel: str, **where) -> Row | None:
        got = self.find(rel, **where)
        if len(got) > 1:
            raise ValueError(f"{rel}: условию {where} отвечает {len(got)} строк")
        if not got:
            self.gap(rel, "нет строки " + ", ".join(f"{k}={v}" for k, v in where.items()))
            return None
        return got[0]

    def num(self, row: Row | None, col: str):
        if row is None:
            return None
        s = (row.get(col) or "").strip()
        try:
            x = float(s)
        except ValueError:
            x = None
        if not num_ok(x):
            self.gap(row.src, f"пусто «{col}»" + (f" (h={row['h']})" if "h" in row else ""))
            return None
        return x

    def txt(self, row: Row | None, col: str) -> str:
        if row is None:
            return "нет в csv листа ?"
        s = (row.get(col) or "").strip()
        return s if s else self.gap(row.src, f"пусто «{col}»")

    def d(self, row, col, nd: int = 4) -> str:
        x = self.num(row, col)
        return self.gap_text(row) if x is None else dec(x, nd)

    def pc(self, row, col, nd: int = 2, sign: bool = False) -> str:
        x = self.num(row, col)
        return self.gap_text(row) if x is None else pct(x, nd, sign)

    def fr(self, row, col, nd: int = 2) -> str:
        x = self.num(row, col)
        return self.gap_text(row) if x is None else frac_pct(x, nd)

    def p(self, row, col) -> str:
        x = self.num(row, col)
        return self.gap_text(row) if x is None else pval(x)

    def i(self, row, col) -> str:
        x = self.num(row, col)
        return self.gap_text(row) if x is None else intf(x)

    @staticmethod
    def gap_text(row) -> str:
        return "нет в csv листа " + (row.src.split("/")[0] if row is not None else "?")

    def goal(self, kind: str, h) -> float | None:
        return self.num(self.one(GOALS, id=kind, h=h), "value")


def md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def goal_problems(D: Data) -> list[str]:
    """Каждая цель: в строке файла-источника (путь:строка) стоит то же число с запятой, три знака."""
    bad = []
    for r in D.table(GOALS):
        m = re.fullmatch(r"(.+):(\d+)", r.get("source", ""))
        x = D.num(r, "value")
        if not m or x is None:
            bad.append(f"{GOALS}: строка {r.get('id')} h={r.get('h')} без источника «путь:строка» или без числа")
            continue
        path = D.root / m.group(1)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        n = int(m.group(2))
        if n > len(lines) or dec(x, 3) not in lines[n - 1]:
            bad.append(f"{GOALS}: цель {r['id']} h={r['h']} = {dec(x, 3)} не найдена в {r['source']}")
    return bad
