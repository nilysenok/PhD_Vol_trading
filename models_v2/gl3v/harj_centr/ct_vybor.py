"""HARJ-CENTR: правило выбора кандидата — буквально по разделу «Правило выбора» карточки круга (действует на все круги центрирования 12–14), п. 2–5: клетка без планки 0 кандидатом не становится; кандидат — наименьшая D среди всех кругов;
если D нескольких клеток отличается от наименьшей меньше чем на 0,10 п.п. — больше доля соседей с шестью числами в ±2 % (по посчитанным; при равенстве — в ±3 %), затем меньше лагов, затем ближе к K11.Jl15 по числу изменённых осей.
Остановка: кандидат взял планку 2 и все его соседи посчитаны. Вторая картина (клетка на горизонт) — справочно. Вход — таблица `STUPENI.csv` кругов (`ct_sosedi.load_circles`), не память расчёта."""
from __future__ import annotations

import pandas as pd

from . import ct_sosedi as N, ct_spec as S

EQ_PP = 0.10  # группа равенства: D − наименьшая D < 0,10 п.п.


def n_changed(key: tuple) -> int:
    """Число осей (степень, набор лагов, окно, k_up), в которых ключ отличается от K11.Jl15."""
    a, b = N.rk(key), N.rk(S.BASE_KEY)
    return sum(x != y for x, y in zip(a, b))


def tie_key(r: dict, comp: dict) -> tuple:
    sm = N.summary(N.rows_of(N.key_of_row(r), comp))
    key = N.key_of_row(r)
    return (-sm["dolya2"], -sm["dolya3"], len(key[1]), n_changed(key), r["D_%"])


def select(df: pd.DataFrame, comp: dict) -> dict:
    """{'kand': строка | None, 'group': [строки], 'dmin': D, 'planka0': число клеток с планкой 0, 'comp': comp}; df — все клетки кругов (допущенные)."""
    cand = df[df["planka"].astype(str) != "нет"]
    if cand.empty:
        return {"kand": None, "group": [], "dmin": None, "planka0": 0}
    dmin = float(cand["D_%"].min())
    group = [r for r in cand.to_dict("records") if r["D_%"] - dmin < EQ_PP - 1e-12]
    order = sorted(range(len(group)), key=lambda i: (tie_key(group[i], comp), i))
    group = [group[i] for i in order]
    return {"kand": group[0], "group": group, "dmin": dmin, "planka0": len(cand)}


def stop(sel: dict, comp: dict) -> bool:
    """Остановка (п. 5): кандидат взял планку 2 и все его соседи посчитаны."""
    k = sel["kand"]
    if k is None or str(k["planka"]) != "2":
        return False
    return not N.summary(N.rows_of(N.key_of_row(k), comp))["ne_poschitano"]


def second_picture(df: pd.DataFrame) -> dict:
    """{h: строка с наименьшей D_h = max(|F_h|, |T_h|)} — справочно, кандидатом не считается."""
    out = {}
    for i, h in enumerate(S.HORIZONS):
        d = df[[f"otkl_full_h{h}_%", f"otkl_test2019_h{h}_%"]].abs().max(axis=1)
        j = int(d.idxmin())
        out[h] = (df.loc[j].to_dict(), float(d.loc[j]))
    return out
