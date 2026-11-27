"""Источники третьего круга сводки (Ж-313 п. 14; толкования (29), (30), (32)): KAL_OSN.csv, FIX_READY, VERIFY_R3_SIMP.

Если FIX_READY или VERIFY_R3_SIMP ещё нет — в ячейке «ждёт <лист>», расчёт не падает.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import NamedTuple

from .ext_ver import SIMPLE_VERIFY, SIMPLE_WAIT, read_simple_verify, simple_check  # noqa: F401  (прежний интерфейс модуля)

DASH = "—"
TOL_KAL = 2e-6  # KAL_OSN.csv (полная точность) против M17_ALL.csv (6 знаков)
TOL_FIX = 6e-5  # FIX_READY.md печатает 4 знака
KAL_COLS = ("series", "h", "selected", "M17_full_KL0", "M17_full")
FIX_WAIT = {"HAR-J": ("T1", "Р3-T1H2"), "XGBoost": ("T2", "Р3-T2H"), "LightGBM": ("T3", "Р3-LGB5")}  # модель -> (каталог, лист)
FIX_COLS = {"ряд": ("ряд",), "входов": ("входов",), "М17 без калибровки": ("М17 без калибровки", "М17 full без КЛ"),
            "М17 с калибровкой": ("М17 с калибровкой", "М17 full с КЛ")}  # название столбца -> допустимые начала заголовка (форматы T1, T2, T3 различаются)
FIX_KL = ("вариант КЛ", "КЛ")  # необязательный столбец; нет — вариант берётся из заголовка «М17 full с КЛ4»


class Cal(NamedTuple):
    sel: str  # KL0 … KL6b
    kl0: float | None
    m17: float | None


class Fix(NamedTuple):
    series: str
    inputs: str
    m17: float | None
    m17_cal: float | None
    kl: str


def f3(x) -> str:
    return DASH if x is None else f"{x:.3f}".replace(".", ",")


def kl(s: str) -> str:
    return s.replace("KL", "КЛ")


def _num(s: str) -> float | None:
    try:
        return float(s.strip().strip("*").replace(",", "."))
    except ValueError:
        return None


def read_kal(path: Path) -> tuple[dict, list]:
    """(ряд, h) -> Cal из `KAL/KAL_OSN.csv` (основная спецификация по (30)); отказы."""
    with path.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        probs = [f"KAL_OSN: нет столбца {c}" for c in KAL_COLS if c not in (rd.fieldnames or [])]
        out: dict = {}
        for r in rd if not probs else []:
            k = (r["series"], int(r["h"]))
            if k in out:
                probs.append(f"KAL_OSN: повторная строка {k}")
            out[k] = Cal(r["selected"], _num(r["M17_full_KL0"]) if r["M17_full_KL0"] else None, _num(r["M17_full"]) if r["M17_full"] else None)
    return out, probs


def cal_cell(where: str, cur, target, kal: dict, key: str, h: int, probs: list) -> tuple[str, Cal | None]:
    """Ячейка «С калибровкой»: М17 full основной спецификации; сверка некалиброванного числа KAL_OSN с M17_ALL."""
    if cur is None:
        return DASH, None  # full нет (гибрид — только dev): калибровать нечего
    row = kal.get((key, h))
    if row is None or row.m17 is None or row.kl0 is None:
        probs.append(f"{where}: в KAL_OSN.csv нет калиброванного full для ряда {key} h={h}")
        return DASH, None
    if abs(row.kl0 - cur.m17) > TOL_KAL:
        probs.append(f"{where}: KAL_OSN {key}: М17 без поправки {row.kl0:.6f} ≠ {cur.m17:.6f} в M17_ALL.csv")
    mark = "" if target is None else (" ≤ цели" if row.m17 <= target else " > цели")
    how = "поправка не принята, КЛ0" if row.sel == "KL0" else kl(row.sel)
    return f"{f3(row.m17)} ({how}){mark}", row


def _cell_of(head: list, cells: list, pre: tuple) -> str:
    return next(cells[i] for i, x in enumerate(head) if x.startswith(pre))


def _kl_name(head: list, cells: list) -> str:
    """Вариант КЛ: из столбца «КЛ …» (первое слово) или из заголовка «М17 full с КЛ4»; нет нигде — «KL?»."""
    if any(x.startswith(FIX_KL) for x in head):
        return _cell_of(head, cells, FIX_KL).split()[0]
    m = re.search(r"КЛ(\w+)", next(x for x in head if x.startswith(FIX_COLS["М17 с калибровкой"])))
    return "KL" + (m.group(1) if m else "?")


def parse_fix(text: str, name: str) -> tuple[dict, list]:
    """h -> Fix строки «простая» из таблиц `## h = N`; прочие таблицы файла пропускаются."""
    out: dict = {}
    probs: list = []
    h, head, in_table = None, None, False
    for ln in text.split("\n"):
        m = re.match(r"^## h = (\d+)\s*$", ln)
        if m or ln.startswith("## "):
            h, head, in_table = (int(m.group(1)) if m else None), None, False
            continue
        first, in_table = not in_table and ln.startswith("|"), ln.startswith("|")  # первая строка таблицы — её шапка
        if h is None or not in_table:
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if first:
            head = None
            if cells[0] == "версия":
                miss = [c for c, pre in FIX_COLS.items() if not any(x.startswith(pre) for x in cells)]
                probs += [f"{name}: h={h}: нет столбца «{c}»" for c in miss]
                head = None if miss else cells
        elif head and "простая" in cells[0] and h not in out and len(cells) == len(head):  # «простая» и «точная = простая»
            g = {c: _cell_of(head, cells, pre) for c, pre in FIX_COLS.items()}
            out[h] = Fix(g["ряд"].strip("`"), g["входов"], _num(g["М17 без калибровки"]), _num(g["М17 с калибровкой"]), _kl_name(head, cells))
    if not out and not probs:
        probs.append(f"{name}: нет таблиц «## h = N» со строкой «простая»: файл не разобран")
    return out, probs


def read_fix(root: Path) -> tuple[dict, list, list]:
    """модель -> {h: Fix} или «ждёт <лист>»; отказы; существующие файлы (для проверки «новее SVOD.md»)."""
    out, probs, files = {}, [], []
    for m, (d, sheet) in FIX_WAIT.items():
        p = root / f"docs/otchety/gl3v/{d}/FIX/FIX_READY.md"
        if not p.is_file():
            out[m] = f"ждёт {sheet}"
            continue
        out[m], pr = parse_fix(p.read_text(encoding="utf-8"), f"{d}/FIX/FIX_READY.md")
        probs += pr
        files.append(p)
    return out, probs, files


def _close(where: str, what: str, a, b, tol: float, probs: list) -> None:
    if a is not None and b is not None and abs(a - b) > tol:
        probs.append(f"{where}: {what}: {a:.6f} ≠ {b:.6f}")


def simple_cell(where: str, base: tuple | None, fixv, kal: dict, m17: dict, h: int, probs: list,
                kal3: dict | None = None, ref3: dict | None = None) -> tuple[str, str | None]:
    """(ячейка «Простая версия», id показанного ряда). base = (id, М17, параметры) из U_TABLE.csv или None; fixv — dict {h: Fix}, «ждёт …» или None.
    kal3 — выбор по (37) из KAL3_OSN.csv (приоритетнее kal); ref3 — «справочно (КЛ перенесена)» оттуда же, показывается сноской."""
    f = fixv.get(h) if isinstance(fixv, dict) else None
    kal3, ref3 = kal3 or {}, ref3 or {}
    kal = {**kal, **kal3}
    sid = f.series if f else (base[0] if base else None)
    if f:
        txt = f"{f3(f.m17)} ({f.series}, входов {f.inputs})"
        cm = m17.get((f.series, h, "full"))
        _close(where, f"FIX_READY {f.series}: М17 против M17_ALL.csv", f.m17, cm.m17 if cm else None, TOL_FIX, probs)
        k = kal.get((f.series, h))
        if (f.series, h) in kal3 and k.sel != f.kl:  # FIX_READY держит перенесённую КЛ: основная — выбранная по (37), перенесённая — сноской
            txt += f"; с {kl(k.sel)}: {f3(k.m17)}"
            if f.m17_cal is not None:
                txt += f" [справочно (КЛ перенесена) {kl(f.kl)}: {f3(f.m17_cal)}]"
                r = ref3.get((f.series, h))
                _close(where, f"FIX_READY {f.series}: М17 с {kl(f.kl)} против KAL3_OSN.csv (справочно)", f.m17_cal, r.m17 if r and r.sel == f.kl else None, TOL_FIX, probs)
        elif f.m17_cal is not None:
            txt += f"; с {kl(f.kl)}: {f3(f.m17_cal)}"
            _close(where, f"FIX_READY {f.series}: М17 с калибровкой против KAL_OSN.csv", f.m17_cal, k.m17 if k else None, TOL_FIX, probs)
        if base and base[0] != f.series:
            txt += f" [U_TABLE.csv: {base[0]}]"
    elif base:
        txt = f"{f3(base[1])} ({base[0]}, параметров {base[2]})"
        k = kal.get((base[0], h))
        if k and k.m17 is not None:
            txt += f"; с {kl(k.sel)}: {f3(k.m17)}"
            r = ref3.get((base[0], h))
            if (base[0], h) in kal3 and r and r.sel != k.sel:
                txt += f" [справочно (КЛ перенесена) {kl(r.sel)}: {f3(r.m17)}]"
        elif not k:
            txt += "; с калибровкой: ждёт Р3-KAL3"
    else:
        txt = DASH
    if isinstance(fixv, str):
        txt += f" (FIX_READY: {fixv})"
    elif isinstance(fixv, dict) and not f:
        txt += " (в FIX_READY простой версии для этого h нет)"
    return txt, sid
