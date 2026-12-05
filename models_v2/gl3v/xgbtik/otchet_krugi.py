"""«Ход по кругам» для OTCHET_TIK.md: по кругу — что проверялось (дословные фразы карточки), попытки, лучшая пара круга, шесть отклонений, мера B.

Круг пары — поле `krug` в POPYTKI.csv (как записано; формы Т2с к уже открытым ступеням и остаток круга 2 записаны тем кругом, в котором открыты).
Лучшая пара круга — по правилу картины А (`otchet_odnost.pick_a`: наименьшая B; в пределах 0,1 п. п. — лучшая по М17 dev) среди пар этого круга; справки (опора без деревьев)
и общая модель Т0 в выбор не входят. Накопленная B — та же картина А по всем парам кругов с номером не больше данного (как `krug_N/STUPENI.csv`).
Числа берутся из метрик (те же, что пишут `krug_N/STUPENI.csv`), фразы — только из словаря PHRASES; тест сверяет каждую с текстом карточки.
"""
from __future__ import annotations

from . import otchet_odnost as O
from .consts import DOC
from .otchet_metrika import otkl
from .otchet_tablicy import HS, pc, pct

CARD = DOC / "KARTOCHKA_STUPENEJ.md"
NO_PHRASE = "в карточке не найдено (добавить фразу в PHRASES)"
# круг -> дословные фрагменты карточки (заголовки ступеней круга)
PHRASES = {
    1: ("Т1. Базовая", "Т3. Сокращённые наборы", "Т4. Скользящее окно", "Т6. Общий выбор точки сетки", "Т12. Общий выбор по всем прошлым валидациям",
        "Т13. Опора — линейная HAR своей бумаги"),
    2: ("Круг 2 — ступени вокруг Т13", "Т14й (состав опоры, со скачком)", "Т14о2, Т14о3, Т14о4 (окно оценки опоры)", "Т14у50, Т14у75 (усадка опоры)",
        "Т14п4, Т14п122 (набор признаков деревьев)", "Формы Т2с"),
    3: ("Т15. Опора на компонентах дня t (состав опоры)", "Т15й. То же со скачком дня t"),
    4: ("Т16к (длинная компонента)", "Т16с (полудисперсия)", "Т16р (рыночная волатильность в опоре)"),
    5: ("Т17л (короткие лаги)", "Т17п (пол для малых RV)", "Т17о (объём)"),
    6: ("Т18г (границы объёма)", "Т18гп (границы объёма + пол для малых RV)", "Т18г12 (границы объёма + отбор признаков деревьев)", "Т18гп12"),
}
HEAD = ["круг", "что проверялось (фразы карточки)", "попытки", "лучшая пара круга"] + [f"h{h} {w}" for h in HS for w in ("full", "2019")] \
    + ["B пары", "планка", "накопленная B (все круги ≤ этого)"]
CSV_HEAD = ["krug", "chto_proveryalos", "popytki", "luchshaya_para"] + [f"h{h}_{w}_otkl_pct" for h in HS for w in ("full", "2019")] + ["B_pary_pct", "planka", "nakopl_B_pct"]
NARROW = ["круг", "лучшая пара", "B"]  # узкая таблица отчёта (строка не шире 60 знаков, X-019); подробности — `svodka/KRUGI.csv`


def phrase(k: int) -> str:
    return "; ".join(PHRASES[k]) if k in PHRASES else NO_PHRASE


def spans(nums: list) -> str:
    """[96, 97, 98, 337] -> «96–98, 337» (непрерывные отрезки номеров)."""
    out, nums = [], sorted(nums)
    for x in nums:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in out)


def rounds(pop: list, cs: list, T: dict) -> list:
    """[{k, phrase, attempts, pairs, best (Cand|None), B, cum (Cand|None), cum_B}] по кругам POPYTKI.csv; пары — только открытые (есть среди `cs`)."""
    krug = {(r["stupen"], r["forma"]): int(r["krug"]) for r in pop}
    out = []
    for k in sorted(set(krug.values())):
        best, cum = O.pick_a([c for c in cs if krug.get(c.key) == k], T), O.pick_a([c for c in cs if krug.get(c.key, 0) <= k], T)
        out.append({"k": k, "phrase": phrase(k), "attempts": spans([int(r["popytka"]) for r in pop if int(r["krug"]) == k]),
                    "pairs": sum(1 for v in krug.values() if v == k), "best": best, "cum": cum,
                    "B": None if best is None else O.mera(O.vklady(best.fact, T)), "cum_B": None if cum is None else O.mera(O.vklady(cum.fact, T))})
    return out


def table_rows(rs: list, T: dict) -> list:
    rows = []
    for r in rs:
        c = r["best"]
        six = [""] * (len(HS) * 2) if c is None else [f"{pct(otkl(c.fact[(w, h)], T[(w, h)]))} %" for h in HS for w in ("full", "test2019")]
        rows.append([r["k"], r["phrase"], f"{r['attempts']}; пар: {r['pairs']}", "нет кандидатов (только справки)" if c is None else f"{c.key[0]} · {c.key[1]}"] + six
                    + ["" if r["B"] is None else f"{pc(r['B'])} %", "" if r["B"] is None else O.planka(r["B"]),
                       "" if r["cum_B"] is None else f"{pc(r['cum_B'])} % ({r['cum'].key[0]} · {r['cum'].key[1]})"])
    return rows


def narrow_rows(rs: list) -> list:
    """Строки узкой таблицы «круг | лучшая пара | B» (то же, что столбцы 0, 3, 10 полной таблицы `table_rows`)."""
    return [[r["k"], "нет кандидатов" if r["best"] is None else f"{r['best'].key[0]} · {r['best'].key[1]}", "" if r["B"] is None else f"{pc(r['B'])} %"] for r in rs]


def detail_lines(rs: list) -> list:
    """По кругу — одна строка списка: что проверялось (фразы карточки), попытки, пары, накопленная B."""
    out = []
    for r in rs:
        cum = "" if r["cum_B"] is None else f"; накопленная B {pc(r['cum_B'])} % ({r['cum'].key[0]} · {r['cum'].key[1]})"
        out.append(f"- Круг {r['k']}: {r['phrase']}. Попытки {r['attempts']}; пар: {r['pairs']}{cum}.")
    return out
