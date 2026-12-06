"""HARJ-ITOG2: два чтения шести чисел базовой K11.Jl15 (блок 8, п. 1; расследование — `docs/plany/harj/CHTENIE/RASSLEDOVANIE.md`). Числа пересчитываются здесь функциями проекта (`i2_metr`), не переписываются.
Чтение А (каноническое, толкование дирижёра 06.12.2026 16:35): среднее по 17 бумагам QLIKE бумаги; строки с годом ДАТЫ прогноза 2017–2025 и rv > 0. Чтение Б (справочное, чат XGBoost): то же без строк с датой цели позже 31.12.2025.
Тест 2019 (отдельный прогон): строки прогнозов 2019 года; отсечка по цели в нём ничего не убирает — проверяется числом строк в таблице."""
from __future__ import annotations

import pandas as pd

from . import i2_metr as M, i2_spec as S

CUT = pd.Timestamp("2025-12-31")
H = S.HORIZONS
LABELS = {("F", h): f"h{h} full" for h in H} | {("T", h): f"h{h} т2019" for h in H}


def late_rows(d: pd.DataFrame, years) -> int:
    """Строки окна М17 (год даты прогноза в `years`, rv > 0) с датой цели позже 31.12.2025 — их чтение Б отбрасывает."""
    ok = pd.to_datetime(d["date"]).dt.year.isin(list(years)) & (d["rv"] > 0)
    return int((ok & (pd.to_datetime(d["tp"]) > CUT)).sum())


def numbers(Z: dict) -> dict:
    """{'А': (full, test), 'Б': (full, test), 'строк': {('F'|'T', h): число отброшенных строк}} — три full и три теста 2019 в двух чтениях."""
    fa, fb, ta, late = {}, {}, {}, {}
    for h in H:
        d, t = Z[("full", h)], Z[("test", h)]
        fa[h], ta[h] = M.m17(d), M.m17(t, years=[S.TEST_YEAR])
        fb[h] = M.m17(d[pd.to_datetime(d["tp"]) <= CUT])
        late[("F", h)], late[("T", h)] = late_rows(d, S.YEARS), late_rows(t, [S.TEST_YEAR])
    return {"А": (fa, ta), "Б": (fb, ta), "строк": late}


def table(Z: dict) -> pd.DataFrame:
    """Шесть чисел в двух чтениях: цель, факт и отклонение (факт / цель − 1, %) в А и в Б, разность Б − А и число строк, которые Б отбрасывает."""
    n = numbers(Z)
    (fa, ta), (fb, tb) = n["А"], n["Б"]
    da, db = S.deviations(fa, ta), S.deviations(fb, tb)
    va, vb = {**{("F", h): fa[h] for h in H}, **{("T", h): ta[h] for h in H}}, {**{("F", h): fb[h] for h in H}, **{("T", h): tb[h] for h in H}}
    goal = {**{("F", h): S.FULL_GOAL[h] for h in H}, **{("T", h): S.TEST_GOAL[h] for h in H}}
    return pd.DataFrame([{"число": LABELS[k], "цель": goal[k], "чтение_А": va[k], "откл_А_%": da[k], "чтение_Б": vb[k], "откл_Б_%": db[k], "Б_минус_А": vb[k] - va[k], "строк_отброшено_Б": n["строк"][k]} for k in LABELS])


def dist_both(tab: pd.DataFrame) -> tuple:
    """(D, D_Б): наибольшее по модулю из шести отклонений в чтении А и в чтении Б (три full — в Б, тест 2019 — тот же)."""
    return float(tab["откл_А_%"].abs().max()), float(tab["откл_Б_%"].abs().max())
