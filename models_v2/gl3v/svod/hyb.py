"""Гибрид в сводке: числа из таблиц T4 (`T4/C2/*`), не набираются руками (Р3-K-SV; толкования (28), (34))."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

from .ext import f3
from .frz import Ov, f4

DIR = "docs/otchety/gl3v/T4/C2"
FILES = {5: ("C2_FULL.csv", "C2_R1.csv", "C2_DEV_TABLE.csv", "C2_DEV.md"),
         1: ("C2H1_FULL.csv", "C2H1_R1.csv", "C2H1_DEV_TABLE.csv", "C2H_DEV.md"),
         22: ("C2H22_FULL.csv", "C2H22_R1.csv", "C2H22_DEV_TABLE.csv", "C2H_DEV.md")}
BASE = {5: "HAR-C + КЛ1, поправка уже в ряду", 22: "HAR-J FINAL, КЛ0"}
TOL_SAME = 1e-9
TOL_GOAL = 0.01  # п. процента: vs_goal_pct таблицы T4 против цели из TSELI.csv


class Hyb(NamedTuple):
    h: int
    m17: float | None  # F на full; None — не считался
    goal_pct: float | None
    same: bool | None  # F ≡ H на full
    accepted: tuple  # принятые ступени (C2*_R1.csv)
    n_r1: int
    dev_f: float | None
    dev_b0: float | None
    models: dict  # H, X, L на full (только когда F нет)
    c: float | None = None  # h=1: М17 F на шкале С (C2H1_FULL.md)
    o: float | None = None  # h=1: М17 F на шкале О (цель по (48)) на ключах шкалы С


MD1 = "C2H1_FULL.md"


def parse_md(text: str) -> tuple[float, float] | None:
    """(М17 шкалы С, М17 шкалы О) строки F таблицы п. 1 `C2H1_FULL.md`; нет таблицы, строки или значения — None."""
    lines = [l for l in text.split("\n") if l.startswith("|")]
    head = next((l for l in lines if "m17_C" in l and "m17_O" in l), None)
    row = next((l for l in lines if l.strip("|").split("|")[0].strip() == "F"), None)
    if head is None or row is None:
        return None
    cols, vals = ([c.strip() for c in l.strip().strip("|").split("|")] for l in (head, row))
    try:
        return float(vals[cols.index("m17_C")]), float(vals[cols.index("m17_O")])
    except (ValueError, IndexError):
        return None


def parse(h: int, full: list, r1: list, dev: list, name: str, probs: list) -> Hyb:
    by = {r["series"]: r for r in full}
    f, hh = by.get("F"), by.get("H")
    acc = tuple(r["name"] for r in r1 if r["accepted"] == "True")
    if h == 1:
        if f is not None:
            probs.append(f"{name}: в full-таблице h=1 есть строка F — статус «full не посчитан» устарел")
        dv = {r["series"]: float(r["m17_dev"]) for r in dev}
        if "F" not in dv or "B0" not in dv:
            probs.append(f"{name}: в dev-таблице h=1 нет строки F или B0")
        return Hyb(h, None, None, None, acc, len(r1), dv.get("F"), dv.get("B0"), {k: float(v["m17_full"]) for k, v in by.items()})
    if f is None or hh is None:
        probs.append(f"{name}: в full-таблице нет строки F или H")
        return Hyb(h, None, None, None, acc, len(r1), None, None, {})
    return Hyb(h, float(f["m17_full"]), float(f["vs_goal_pct"]), abs(float(f["m17_full"]) - float(hh["m17_full"])) <= TOL_SAME, acc, len(r1), None, None, {})


def _rows(p: Path) -> list:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read(root: Path) -> tuple[dict, list, list]:
    """h -> Hyb из таблиц T4; нет файлов — пусто (сводка по-прежнему собирается)."""
    out, probs, files = {}, [], []
    for h, (fu, r1, dv, _) in FILES.items():
        ps = [root / DIR / x for x in (fu, r1, dv)]
        if not all(p.is_file() for p in ps[:2]) or (h == 1 and not ps[2].is_file()):
            continue
        files += ps[:2] + ([ps[2]] if h == 1 else [])
        out[h] = parse(h, _rows(ps[0]), _rows(ps[1]), _rows(ps[2]) if h == 1 else [], f"T4/C2 h={h}", probs)
    md = root / DIR / MD1
    if 1 in out and md.is_file():  # Р4-H1: full h=1 посчитан, шкала С — решение цикла 2, шкала О — цель по (48)
        files.append(md)
        co = parse_md(md.read_text(encoding="utf-8"))
        if co is None:
            probs.append(f"T4/C2 h=1: в {MD1} нет строки F со столбцами m17_C, m17_O")
        else:
            out[1] = out[1]._replace(c=co[0], o=co[1])
    return out, probs, files


def overrides(h: int, target, src: dict, probs: list) -> Ov | None:
    hb = src.get("hyb", {}).get(h)
    if hb is None:
        return None
    acc = f"принятых ступеней {len(hb.accepted)} из {hb.n_r1}" + (f": {', '.join(hb.accepted)}" if hb.accepted else "") + f" ({FILES[h][1]})"
    if hb.m17 is None and hb.o is not None:
        from .data import M
        ok = target is not None and hb.o <= target
        mark = "" if target is None else " ≤ цели" if ok else " > цели"
        pct = "" if target is None else f" ({(hb.o / target - 1) * 100:+.2f} %)".replace(".", ",")
        goal = "" if target is None else f"; цель {f3(target)} {'достигнута' if ok else 'не достигнута'}{pct}"
        note = (f"ступень D1 принята на dev ({acc}); full посчитан ({MD1}, Р4-H1): М17 шкалы С {f4(hb.c)} (решение цикла 2 до (48)), "
                f"шкалы О на ключах шкалы С {f4(hb.o)} (цель по (48)){goal}; на всех ключах моделей h=1 шкала О — `C2H1_FULL_O.md` (лист Р4-T4C3)")
        return Ov(f"T4:{MD1}:F", M(hb.o, float("nan"), -1, float("nan"), ""), f"{f3(hb.o)} (F, шкала О на ключах шкалы С){mark}", None, None, "", note)
    if hb.m17 is None:
        if hb.dev_f is None or hb.dev_b0 is None:
            return None
        gain = f"{(1 - hb.dev_f / hb.dev_b0) * 100:.2f}".replace(".", ",")
        ms = ", ".join(f"{k} {f4(v)}" for k, v in hb.models.items())
        note = (f"full не посчитан: нужны бары M10 ≥ 2022 (закрытые данные), вопрос владельцу класса A ({FILES[h][3]}); на dev {acc}; "
                f"М17 dev F {f4(hb.dev_f)} против B0 {f4(hb.dev_b0)} ({gain} % лучше); модели на full (справочно): {ms}")
        return Ov(note=note)
    from .data import M
    where = f"Гибрид h={h}"
    if target is not None and abs((hb.m17 / target - 1) * 100 - hb.goal_pct) > TOL_GOAL:
        probs.append(f"{where}: vs_goal_pct таблицы T4 {hb.goal_pct:.3f} не соответствует цели {target} из TSELI.csv")
    ok = target is not None and hb.m17 <= target
    mark = "" if target is None else " ≤ цели" if ok else " > цели"
    head = (f"резерв = {BASE[h]} (F ≡ H; ступени не приняты, в достижения гибрида не входит, (47))" if not hb.accepted else f"F ≡ H ({BASE[h]})") if hb.same else "F ≠ H"
    cal = f"{f3(hb.m17)} ({head}){mark}"
    pct = f"{hb.goal_pct:+.2f}".replace(".", ",")
    goal = "" if target is None else f"; цель {f3(target)} {'достигнута' if ok else 'не достигнута'} ({pct} %)"
    note = f"{head}: М17 full {f4(hb.m17)}; {acc}{goal} ({FILES[h][0]})"
    return Ov(f"T4:{FILES[h][0]}:F", M(hb.m17, float("nan"), -1, float("nan"), ""), cal, None, None, "", note)

