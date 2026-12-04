"""Раздел 9: что требует решения владельца (не больше шести пунктов); числа — из csv листов, «до решения действует» названо словами."""
from __future__ import annotations

import json

from . import itog_s2b as S2B
from . import itog_s5 as S5
from . import itog_s6b as S6B
from . import itog_text as T
from .itog_base import Data, dec, pct
from .itog_s0 import HS, SPEC_2019, SPEC_ITOG, VERDICT, row_of, version_id

MAX_ITEMS = 6


def d1_vs_m17(D: Data) -> str:
    parts = []
    for h in HS:
        it, goal = D.one(SPEC_ITOG, spec="cur", h=h), D.goal("full", h)
        m, d = D.num(it, "M17"), D.num(it, "D1")
        if None in (m, d, goal):
            parts.append(f"h{h}: нет числа")
            continue
        parts.append(f"h{h}: М17 {dec(m)} ({T.reach(m, goal)}), D1 {dec(d)} ({T.reach(d, goal)}), цель {dec(goal, 3)}")
    return "; ".join(parts)


def h22_wording(D: Data) -> str:
    v = D.one(VERDICT, window="osn", id="ВЕРДИКТ")
    return f"вердикт листа h22: «{D.txt(v, 'rule')}»"


def goals2019(D: Data) -> str:
    parts = []
    for h in HS:
        for spec, label in (("cur", "текущая"), ("orig", "исходная")):
            x, g = D.num(D.one(SPEC_2019, spec=spec, h=h), "M17_2019"), D.goal("test2019", h)
            if None not in (x, g):
                parts.append(f"h{h} {label} {dec(x)} против {dec(g, 3)} ({pct(T.dev_pct(x, g), 1, True)})")
    return "; ".join(parts)


def target_gap(D: Data) -> str:
    parts = []
    for h in (5, 22):
        r = D.one(S2B.CELI, spec="cur", h=h)
        t, x, y = D.num(r, "target_pct"), D.num(r, "full_rel_pct"), D.num(r, "no2022_rel_pct")
        if None in (t, x, y):
            parts.append(f"h{h}: нет числа")
            continue
        parts.append(f"h{h}: документ {pct(t, 1, True)}, расчёт текущей против точной HAR-J {pct(x, 2, True)} (p двуст. {D.p(r, 'full_p_two')}), без 2022 {pct(y, 2, True)} (p двуст. {D.p(r, 'no2022_p_two')})")
    return "бустинг против HAR-J, М17 full: " + "; ".join(parts)


def table28(D: Data) -> str:
    bad, tot = S5.out_of_range(D)
    return f"значения исходной вне диапазонов таблицы 2.6: {bad} из {tot}; " + " ".join(r.lstrip("- ") for r in S5.range_note(D)[:3]) + f" Способы получения итоговых значений: {S5.how_counts(D)}"


def release(D: Data) -> str:
    p = D.base / "h5/ZAMOROZKA.json"
    role = json.loads(p.read_text(encoding="utf-8")).get("role_proposal", {}) if p.exists() else {}
    if not role:
        return D.gap("h5/ZAMOROZKA.json", "нет role_proposal")
    n = len(D.table("h5/h5_release.csv"))
    return ("предложение листа h5: " + "; ".join(f"{k}: {v}" for k, v in role.items()) + f"; доработок в коде выпуска для `LAD.*`: {n} (раздел 6.6); "
            + S6B.dm_sentence(D).rstrip("."))


def items(D: Data) -> list[tuple[str, str, str]]:
    cur5, i5 = version_id(D, row_of(D, "cur", 5)), version_id(D, row_of(D, "cur_i5", 5))
    out = [
        ("Усреднение цели: М17 или D1", d1_vs_m17(D), "цель сверяется с М17 (среднее по бумагам), как в таблицах R14; D1 показан рядом"),
        ("Формулировка для h22", h22_wording(D) + f"; текущая версия {version_id(D, row_of(D, 'cur', 22))}",
         "в тексте остаётся формулировка вердикта «достигнута в точке, запас неустойчив» без слов «подтверждена»"),
        ("Цели теста 2019 против факта (обе спецификации, три h)", goals2019(D), "цели теста 2019 не меняются; отклонения показываются как есть, ни одна версия не подгоняется"),
        ("Расхождение с целевым документом: бустинг против HAR-J", target_gap(D), "числа документа не правятся; расчёт показан рядом с ними и без 2022 года"),
        ("Таблица 2.8: исходные значения и «как получено»", table28(D), "в проекте таблицы значения текущих версий с пометкой выхода за диапазон таблицы 2.6; текст диссертации не правится"),
        ("Принятие XL6·К1 в следующую заморозку и доработки кода выпуска", release(D),
         f"заморозка не выполняется; действующей простой версией h5 остаётся прежняя ({i5}), ступень {cur5} — предложение"),
    ]
    return out[:MAX_ITEMS]


def section9(D: Data) -> list[str]:
    out = ["## 9. Требует решения владельца", ""]
    for n, (title, facts, default) in enumerate(items(D), 1):
        out += [f"{n}. **{title}.** Числа: {facts}.", f"   До решения действует: {default}.", ""]
    return out[:-1]
