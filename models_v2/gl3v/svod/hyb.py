"""Гибрид в сводке: числа из таблиц T4 (`T4/C2/*`), не набираются руками (Р3-K-SV; толкования (28), (34))."""

from __future__ import annotations

import csv
import re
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
    base: str = ""  # подпись резерва из `C4_FULL.md` (h=22, (67)); пусто — BASE[h]
    file: str = ""  # файл итога, если не `FILES[h][0]` (`C4_FULL.md`)
    keys: int = 0  # число ключей full из строки «Ключей: N» цикла 4 (h=1: 39488, ключи FIX)


MD1 = "C2H1_FULL.md"
C4 = "docs/otchety/gl3v/T4/C4/C4_FULL.md"
RESERVE_BASE = {"LightGBM": "LightGBM T3c3.F3, КЛ0", "HAR-C": BASE[5], "HAR-J": BASE[22]}  # имя после «резерв =» → подпись базы
C4_H = (1, 22)  # горизонты, где итог гибрида берётся из цикла 4 (67); h=1 — T4C4K.full_h1 на ключах FIX (60)
C7 = "docs/otchety/gl3v/T4/C7/C7_FULL.md"  # h=5 с выпуска FIX R7 ((109)): итог цикла 7 — C7 ANC, принят на dev; резерв HAR-C — справочно
C7_H = 5


def parse_c4(text: str, h: int, probs: list, path: str = C4) -> Hyb | None:
    """Итог цикла 4 для h из `C4_FULL.md` (толкование (67)): резерв — это F цикла 4 (`**резерв = <модель>`), а не сильнейшая из моделей. `path` — другой итог той же формы (`C7_FULL.md`, h=5)."""
    parts = re.split(r"^## h = (\d+)\s*$", text, flags=re.M)
    m = re.search(r"\*\*Итог\.\*\*(.*)", dict(zip(parts[1::2], parts[2::2])).get(str(h), ""))
    v = re.search(r"М17 full шкалы О ([0-9]+\.[0-9]+).*?\(\+?(-?[0-9]+\.[0-9]+) %\)", m.group(1)) if m else None
    if not v:
        probs.append(f"{path}: h = {h}: нет строки «Итог» с М17 full шкалы О и отклонением от цели")
        return None
    res = re.search(r"\*\*резерв = ([^\s(*]+)", m.group(1))
    if res and res.group(1) not in RESERVE_BASE:
        probs.append(f"{path}: h = {h}: резерв «{res.group(1)}» не опознан")
        return None
    base = RESERVE_BASE[res.group(1)] if res else ""
    keys = re.search(r"Ключей: (\d+)", m.group(1))
    return Hyb(h, float(v.group(1)), float(v.group(2)), bool(res), (), 0, None, None, {}, base=base, file=Path(path).name, keys=int(keys.group(1)) if keys else 0)


def accepted_c7(text: str, h: int) -> tuple:
    """Принятая на dev ступень цикла 7 из строки «Итог» (`принято на dev: ступень ANC`); нет — пусто (F ≡ B0)."""
    parts = re.split(r"^## h = (\d+)\s*$", text, flags=re.M)
    m = re.search(r"\*\*Итог\.\*\*\s*принято на dev: ступень (\w+)", dict(zip(parts[1::2], parts[2::2])).get(str(h), ""))
    return (m.group(1),) if m else ()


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
    c4 = root / C4
    for h in C4_H:  # (67): цикл 4 последний; его F — итог гибрида, резерв — F ≡ B0 цикла 4
        if h in out and c4.is_file():
            hb = parse_c4(c4.read_text(encoding="utf-8"), h, probs)
            files.append(c4)
            if hb is not None:
                out[h] = hb._replace(n_r1=out[h].n_r1, accepted=out[h].accepted if h == 1 else (), c=out[h].c, o=out[h].o)
    c7 = root / C7
    if C7_H in out and c7.is_file():  # выпуск R7, (109): h=5 — итог цикла 7 (ANC принят на dev), не резерв
        text = c7.read_text(encoding="utf-8")
        files.append(c7)
        hb, acc7 = parse_c4(text, C7_H, probs, C7), accepted_c7(text, C7_H)
        if hb is not None and not acc7:
            probs.append(f"{C7}: h = {C7_H}: в «Итог» нет «принято на dev: ступень …» — канал гибрида h5 не C7")
        elif hb is not None:
            out[C7_H] = hb._replace(n_r1=out[C7_H].n_r1, accepted=acc7, same=False, c=out[C7_H].c, o=out[C7_H].o)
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
    if hb.file == "C7_FULL.md":  # h=5: ступень цикла 7 принята на dev, full посчитан; прежние числа цикла 2 и 4 — справочно
        acc = f"цикл 7: принята на dev ступень {', '.join(hb.accepted)} (якорь w·ℓ над HAR-C + КЛ1, (109), {hb.file}); цикл 4 — резерв HAR-C, справочно"
    elif hb.file and hb.accepted:  # h=1: принятая на dev ступень D1 цикла 2 над B0 = L, посчитана на ключах FIX
        acc = f"цикл 4, ряд T4C4K.full_h1 ({hb.file}): новых ступеней не принято; {acc}"
    elif hb.file:  # цикл 4 последний (63): ступени цикла 2 для итога не важны, называется результат цикла 4
        acc = f"цикл 4: ступени не приняты ((63), {hb.file}); цикл 2: {acc}"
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
    base, eq, fl = hb.base or BASE.get(h, ""), "F ≡ B0 цикла 4" if hb.file else "F ≡ H", hb.file or FILES[h][0]
    head = (f"резерв = {base} ({eq}; ступени не приняты, в достижения гибрида не входит, (47))" if not hb.accepted else f"{eq} ({base})") if hb.same else "F ≠ H"
    if h == 1 and hb.file:  # подпись ключей: шкала О на ключах FIX, не шкала С цикла 2
        head = f"F, D1 над B0 = L, М17 шкалы О на ключах FIX{f', {hb.keys} строк' if hb.keys else ''}, T4C4K.full_h1"
    if hb.file == "C7_FULL.md":  # h=5: C7 ANC; резерв HAR-C — справочная строка, не канал гибрида
        head = f"C7 ANC (ядро HAR-C + якорь ML), принят на dev, М17 шкалы О на ключах FIX{f', {hb.keys} строк' if hb.keys else ''}; резерв HAR-C — справочно (47)"
    cal = f"{f3(hb.m17)} ({head}){mark}"
    pct = f"{hb.goal_pct:+.2f}".replace(".", ",")
    goal = "" if target is None else f"; цель {f3(target)} {'достигнута' if ok else 'не достигнута'} ({pct} %)"
    sc = f"; прежние числа цикла 2 справочно: шкала С {f4(hb.c)}, шкала О на ключах шкалы С {f4(hb.o)} ({MD1})" if h == 1 and hb.c is not None and hb.o is not None else ""
    note = f"{head}: М17 full {f4(hb.m17)}; {acc}{goal} ({fl}){sc}"
    return Ov(f"T4:{fl}:F",M(hb.m17, float("nan"), -1, float("nan"), ""), cal, None, None, "", note)

