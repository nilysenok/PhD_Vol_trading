"""Разделы отчёта круга 11 (лист К11-Л3; формат кругов 8–10, таблицы не шире 60 знаков): (г) «Рядом» и (ж) «По шести опорам». Чистые функции: строки метрик (после `st30_pravilo.mark`) приходят аргументами.

(г) на каждом h: выбор; `T28ob25` выбранной опоры (вариант блока «опора + 0,25 поправки своей бумаги»); «опора … без дер.» каждой из восьми опор; пары на `st` (общие деревья и своей бумаги); HAR-J K14.
Всё, кроме выбора, — в лучшей по dev паре (доля, форма) своей ступени-вида: форма и доля выбираются по dev, не по full (в круге 10 для опор без деревьев стояла форма выбора — исправлено).
(ж) по каждой из шести опор: сколько целей из восьми взято лучшими по dev парами (допущенными, а если их нет — недопущенными) и сами пары: ступень-вид, форма, full А, 2019, статус.
"""
from __future__ import annotations

from . import st30_pravilo as R, st30_report as O, st36_pravilo as Q

OKAY, NO = "доп", "нет"


def best_dev(rows: list, h: int, o: str, konstr) -> dict | None:
    """Строка с наименьшим dev среди пар опоры `o` на горизонте `h`, у которых konstr — `konstr` (строка) или первая буква konstr входит в `konstr` (кортеж); ничья — по ступени и форме."""
    ok = (lambda k: k == konstr) if isinstance(konstr, str) else (lambda k: k[:1] in konstr)
    pool = [r for r in rows if r["h"] == h and r["gruppa"] == o and ok(r["konstr"])]
    return min(pool, key=lambda r: (R.dev_of(r), r["stupen"], r["forma"])) if pool else None


def line(h: int, label: str, r: dict) -> list:
    return [str(h), label, O.fmt(R.full_of(r)), O.fmt(r["t19"]), O.fmt(r["dev"])]


def near_rows(rows: list, chosen: dict, harj: dict, goals: dict) -> list:
    """Строки раздела (г) круга 11 (по горизонтам); горизонт без выбора пропускается."""
    out = []
    for h in sorted(chosen):
        s = chosen[h]["row"]
        if s is None:
            continue
        out.append(line(h, O.LABEL["vybor"], s))
        b25 = best_dev(rows, h, s["gruppa"], "b25")
        if b25 is not None:
            out.append(line(h, "ob25 выбранной опоры", b25))
        for o in Q.OPORY_K11:
            z = best_dev(rows, h, o, "0")
            if z is not None:
                out.append(line(h, f"опора {o} без дер.", z))
        for fam, name in (("v", "общие"), ("b", "бумаги")):
            p = best_dev(rows, h, "st", (fam,))
            if p is not None:
                out.append(line(h, f"st: {name} {p['konstr']}", p))
        out.append([str(h), "HAR-J K14", O.fmt(harj[h]["full_a"]), O.fmt(harj[h]["t19"]), O.fmt(harj[h]["dev"])])
        out.append([str(h), "K14, 2019 отдельно", "", O.fmt(goals[("harj_2019_otdelno", h)]), ""])
    return out


def six_tables(rows: list, goals: dict, dev_k14: dict) -> tuple:
    """(строки таблицы «целей из восьми», строки таблицы пар) по шести опорам, у которых есть пары на всех трёх горизонтах."""
    by = Q.by_opora(rows, goals)
    cnt, pairs = [], []
    for o in sorted(by, key=lambda x: Q.SIX.index(x)):
        p = by[o]
        cnt.append([o] + [str(p[h]["taken"]) for h in Q.HS] + [str(sum(p[h]["taken"] for h in Q.HS)), O.fmt(Q.ratio(p, dev_k14), 3)])
        for h in Q.HS:
            r = p[h]["row"]
            pairs.append([o, str(h), "o" + r["konstr"], r["forma"], O.fmt(R.full_of(r)), O.fmt(r["t19"]), OKAY if p[h]["adm"] else NO])
    return cnt, pairs


def six_section(rows: list, chosen: dict, goals: dict, dev_k14: dict) -> str:
    """Текст раздела (ж)."""
    cnt, pairs = six_tables(rows, goals, dev_k14)
    c = next((v for v in chosen.values() if v["row"] is not None), None)
    total = sum(v["taken"] for v in chosen.values() if v["row"] is not None)
    head = "Опора выбора не названа: нет шести опор с парами на трёх горизонтах." if c is None else (
        f"Выбрана опора {c['gruppa']}: " + (f"допущенная пара есть на каждом из трёх горизонтов (целей взято {total} из 8)." if c["complete"] else f"полной опоры нет — цель круга не взята; взято целей из восьми: {total}, статус каждой пары — по её допуску."))
    return ("## (ж) По шести опорам\n\n" + head + "\n\nВзято целей лучшей по dev парой горизонта (h1 из 2, h5 и h22 из 3; dev/K14 — среднее по трём h):\n\n"
            + O.table(["опора", "h1", "h5", "h22", "из 8", "dev/K14"], cnt)
            + "\n\nЛучшая по dev пара горизонта (доп — допущена по целям; нет — не допущена):\n\n" + O.table(["опора", "h", "пара", "форма", "full А", "2019", "статус"], pairs))
