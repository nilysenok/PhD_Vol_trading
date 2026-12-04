"""Раздел 0 (результат первыми строками) и раздел 1 (таблицы по трём горизонтам): всё из csv листов и TSELI.csv."""
from __future__ import annotations

import re

from . import itog_text as T
from .itog_base import Data, dec, md_table, pct

HS = (1, 5, 22)
SPEC_ITOG, SPEC_2019, TABL, UZLY = "spec/S2_ITOG.csv", "spec/S2_2019.csv", "tabl28/TABL_2_8_PROEKT.csv", "razl/RAZL_UZLY.csv"
POT = "tabl28/TABL_2_8_POTOLOK.csv"
VERDICT, GOT, VERIFY = "h22/VERDIKT.csv", "h5/h5_gotovnost.csv", "h5/h5_verify.csv"
TREES = re.compile(r"^(\d+(?:,\d+)?) \((\d+)–(\d+)\) по (\d+) модел")
LEAVES = re.compile(r"листьев (\d+)")


def row_of(D: Data, spec: str, h: int) -> dict:
    return {"spec": spec, "h": h, "it": D.one(SPEC_ITOG, spec=spec, h=h), "r19": D.one(SPEC_2019, spec=spec, h=h)}


def version_id(D: Data, v: dict) -> str:
    return D.txt(v["it"], "spec_id")


def kl_label(s: str) -> str:
    return (s.split() or ["?"])[0].replace("КЛ", "KL")


def tabl_val(D: Data, h: int, param: str, col: str = "итоговая: значение") -> str:
    return D.txt(D.one(TABL, h=h, **{"параметр": param}), col)


def parse_trees(s: str) -> dict:
    m, lv = TREES.match(s), LEAVES.search(s)
    return {"mean": m.group(1), "lo": m.group(2), "hi": m.group(3), "models": m.group(4), "leaves": lv.group(1) if lv else None} if m else {}


def complexity(D: Data, v: dict) -> dict:
    """Сложность версии: итоговая версия h — из проекта таблицы 2.8, действующая I5 — из узла 5 разложения."""
    if v["spec"] == "cur_i5":
        n = D.one(UZLY, **{"версия": version_id(D, v)})
        s = D.txt(n, "деревья")
        return {"inputs": D.txt(n, "входов"), "trees": s, "seeds": D.txt(n, "зёрна"), "refit": D.txt(n, "переоценка").split(";")[0],
                "kl": kl_label(D.txt(n, "калибровка версии"))}
    return {"inputs": tabl_val(D, v["h"], "число входов"), "trees": tabl_val(D, v["h"], "число деревьев (факт по якорям)"),
            "seeds": tabl_val(D, v["h"], "зёрна"), "refit": tabl_val(D, v["h"], "частота переоценки"),
            "kl": kl_label(tabl_val(D, v["h"], "калибровка (КЛ)"))}


def horizon_line(D: Data, v: dict) -> str:
    fact, goal, d1 = D.num(v["it"], "M17"), D.goal("full", v["h"]), D.num(v["it"], "D1")
    if fact is None or goal is None or d1 is None:
        return f"h{v['h']}: нет числа"
    return (f"h{v['h']}: {version_id(D, v)} ({complexity(D, v)['kl']}); М17 full {dec(fact)}, цель {dec(goal, 3)}, отклонение {pct(T.dev_pct(fact, goal), 2, True)}; "
            f"D1 того же ряда {dec(d1)}, отклонение {pct(T.dev_pct(d1, goal), 2, True)}; {T.reach_both(fact, d1, goal)}.")


def verdict_line(D: Data) -> str:
    rows = D.find(VERDICT, window="osn")
    head = next((r for r in rows if r["id"] == "ВЕРДИКТ"), None)
    parts = []
    for r in rows:
        if r["id"] == "ВЕРДИКТ":
            continue
        x, th = D.num(r, "value"), D.num(r, "threshold")
        if x is None or th is None:
            continue
        val = f"{pct(100 * x)} при пороге {pct(100 * th)}" if r["id"] == "П4" else f"{dec(x)} при пороге {dec(th, 3)}"
        parts.append(f"{r['id']} {T.flag_word(T.truthy(r['ok']))} ({val})")
    ver = version_id(D, row_of(D, "cur", 22))
    return f"h22, устойчивость ({ver}): {D.txt(head, 'rule')}; условия: " + "; ".join(parts) + "."


def h5_state_line(D: Data) -> str:
    vf = D.table(VERIFY)
    found = [r["text"] for r in vf if r["kind"] == "verdict"]
    verdict = found[0] if found else D.gap(VERIFY, "нет строки verdict")
    got = D.table(GOT)
    left = [r["step"] for r in got if r["status"] != "выполнено"]
    done = len(got) - len(left)
    ver = version_id(D, row_of(D, "cur", 5))
    dm = D.one("h5/h5_dm.csv", ref="I5K1", window="full")
    rel, p2 = D.num(dm, "rel_pct"), D.num(dm, "p_two")
    vs = (f"; против действующей {version_id(D, row_of(D, 'cur_i5', 5))} (КЛ1) разница М17 full {pct(rel, 3, True)}, p двуст. {D.p(dm, 'p_two')}: "
          f"различие {T.diff_word(p2)} (p {T.p_mark(p2)})") if None not in (rel, p2) else ""
    return (f"h5: ступень {ver} принимается по решению владельца; независимая проверка: «{verdict}»{vs}; "
            f"до заморозки выполнено {done} из {len(got)} шагов готовности, остаются шаги {', '.join(left)} (дирижёр основной линии).")


def goal2019_line(D: Data) -> str:
    def count(spec):
        n = 0
        for h in HS:
            r, g = D.one(SPEC_2019, spec=spec, h=h), D.goal("test2019", h)
            x = D.num(r, "M17_2019")
            n += int(x is not None and g is not None and x <= g)
        return n
    return (f"Цель теста 2019: текущие версии достигают её на {count('cur')} из {len(HS)} горизонтов, "
            f"исходная спецификация — на {count('orig')} из {len(HS)}.")


def table1(D: Data) -> list[str]:
    head = ["h", "версия", "М17 full (основное окно)", "М17 full (строгое)", "цель full", "отклонение М17, %", "D1 того же ряда",
            "отклонение D1, %", "М17 2019", "цель 2019", "отклонение 2019, %"]
    rows = []
    for spec, h in (("cur", 1), ("cur", 5), ("cur_i5", 5), ("cur", 22)):
        v = row_of(D, spec, h)
        fact, d1 = D.num(v["it"], "M17"), D.num(v["it"], "D1")
        goal, f19, g19 = D.goal("full", h), D.num(v["r19"], "M17_2019"), D.goal("test2019", h)
        ok = None not in (fact, d1, goal, f19, g19)
        label = version_id(D, v) + (" (действующая в R14)" if spec == "cur_i5" else " (принимаемая)" if h == 5 else "")
        rows.append([f"h{h}", label, D.d(v["it"], "M17"), D.d(v["it"], "M17_strict"), dec(goal, 3) if goal else "?",
                     pct(T.dev_pct(fact, goal), 2, True) if ok else "?", D.d(v["it"], "D1"), pct(T.dev_pct(d1, goal), 2, True) if ok else "?",
                     D.d(v["r19"], "M17_2019"), dec(g19, 3) if g19 else "?", pct(T.dev_pct(f19, g19), 2, True) if ok else "?"])
    return md_table(head, rows)


def table1b(D: Data) -> list[str]:
    head = ["h", "версия", "входов", "деревьев на модель (среднее; диапазон)", "листьев на модель", "моделей за 2017–2025 (якоря × зёрна)", "зёрен",
            "переоценка", "калибровка", "потолок деревьев достигнут, моделей из"]
    rows = []
    for spec, h in (("cur", 1), ("cur", 5), ("cur_i5", 5), ("cur", 22)):
        v = row_of(D, spec, h)
        c = complexity(D, v)
        t = parse_trees(c["trees"])
        rows.append([f"h{h}", version_id(D, v), c["inputs"], f"{t['mean']} ({t['lo']}–{t['hi']})" if t else c["trees"], t.get("leaves") or "нет в csv листа tabl28",
                     t.get("models", "нет в csv листа tabl28"), c["seeds"].split()[0], c["refit"], c["kl"], ceiling_cell(D, v)])
    return md_table(head, rows)


def ceiling_cell(D: Data, v: dict) -> str:
    """Сколько моделей (якорь × зерно) уткнулись в потолок числа деревьев; по строкам TABL_2_8_POTOLOK.csv."""
    r = D.one(POT, h=v["h"], **{"итоговая версия": version_id(D, v)})  # у h5 две строки: принимаемая и действующая (I5) — выбор по номеру версии; нет строки — D.one записывает пропуск
    if r is None:
        return D.gap(POT, f"нет строки h={v['h']}, итоговая версия={version_id(D, v)}")
    return f"{D.i(r, 'моделей с числом деревьев = потолку')} из {D.i(r, 'моделей (якорь × зерно)')}; режим: {D.txt(r, 'режим числа деревьев')}"


def section1(D: Data) -> list[str]:
    return (["## 1. Три горизонта: версия, факт, цель, отклонение, сложность", "",
             "М17 — среднее по бумагам от средней потери бумаги; D1 — среднее годовых значений; отклонение = факт / цель − 1, отрицательное — ниже цели (QLIKE: меньше — лучше).",
             "Окно «основное» — даты прогноза 2017–2025 (в него входят пары с датой цели в 2026); «строгое» — дата цели не позже конца 2025 года.", ""]
            + table1(D) + ["", "Сложность (источник — проект таблицы 2.8 и узел 5 разложения):", ""] + table1b(D) + ["", count_note(D)])


def count_note(D: Data) -> str:
    """Счёт моделей без двойного счёта: каждая пара (якорь × зерно) один раз; повторное обучение 2021 года в добавке совпадает с dev."""
    s = {r["key"]: r for r in D.table("h5/h5_summary.csv")}
    return (f"Число моделей — пары (якорь × зерно), каждая один раз. h5 XL6·К1: {D.i(s.get('trainings_dev'), 'value')} обучений dev + {D.i(s.get('trainings_add_new'), 'value')} новых "
            f"в добавке = {D.i(s.get('trainings_full_distinct'), 'value')} различных; повторное обучение 2021 года ({D.i(s.get('trainings_add_recheck_2021'), 'value')} обучения) "
            "совпало с dev и второй раз не считается.")
