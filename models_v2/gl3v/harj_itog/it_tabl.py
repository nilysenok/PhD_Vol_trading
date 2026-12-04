"""HARJ-ITOG: таблицы пунктов 1, 2, 6 (тикеры, годы, сводка). Вход — словарь рядов Z[(имя, h, окно)] с именами sel (выбранная), f26 (формула 2.6), ex (точная версия)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import it_metr as M, it_spec as S

NAMES = {"sel": ("выбранная", S.SEL_ID), "f26": ("формула 2.6 по тикерам", S.F26_ID), "ex": ("точная версия", None)}


def n_params(name: str, h: int) -> tuple:
    """(параметров на бумагу и якорь, оценок на full): выбранная 5 на тикер (4 + 1 скачок), 765 = 5 × 17 × 9; точная версия — параметров на якорь (общая оценка пула со свободными членами), × 9 якорей."""
    if name == "sel":
        return f"{S.SELECTED.param} на тикер ({S.SELECTED.param * 17} на якорь)", S.SELECTED.estimates("full")
    if name == "f26":
        return f"{S.FORMULA26.param} на тикер ({S.FORMULA26.param * 17} на якорь)", S.FORMULA26.estimates("full")
    return f"{S.EXACT_PARAMS[h]} на якорь", S.EXACT_PARAMS[h] * 9


def tikery(Z: dict) -> pd.DataFrame:
    """Пункт 1: 17 бумаг × 3 горизонта, QLIKE dev и full, внизу строка М17 (среднее по 17)."""
    cols = {}
    for h in S.HORIZONS:
        for w in ("dev", "full"):
            cols[f"h{h}_{w}"] = M.per_ticker(Z[("sel", h, w)], w)
    t = pd.DataFrame(cols)
    t.loc["М17"] = t.mean()
    t.index.name = "бумага"
    return t.reset_index()


def goda(Z: dict, name: str = "sel") -> pd.DataFrame:
    """Пункт 2: по годам 2017–2025 в двух усреднениях рядом с целями таблицы 3.2; строки «итог»: М17 full проекта, среднее девяти годовых по бумагам, D1 (среднее девяти годовых пула)."""
    rows = []
    for h in S.HORIZONS:
        yr = M.year_rows(Z[(name, h, "full")], h)
        rows += [{"h": h, **r._asdict()} for r in yr.rename(columns=lambda c: c.replace(".", "_")).itertuples(index=False)]
        a = yr.attrs
        goal = float(np.mean(S.YEAR_GOAL[h]))
        rows += [{"h": h, "год": "итог", "по_бумагам_М17_года": a["M17_window"], "по_годам_пул_года": a["D1"], "цель_табл_3_2": goal},
                 {"h": h, "год": "среднее девяти годовых", "по_бумагам_М17_года": a["mean_of_years"], "по_годам_пул_года": a["D1"], "цель_табл_3_2": goal}]
    return pd.DataFrame(rows)


def svod(Z: dict, t2019: dict) -> pd.DataFrame:
    """Пункты 1 и 6: выбранная, формула 2.6 и точные версии отдельными строками: М17 dev / full, отклонение от цели, коридор, среднее девяти годовых, 2019 (строки общего ряда и отдельный прогон), параметры."""
    rows = []
    for name in ("sel", "f26", "ex"):
        for h in S.HORIZONS:
            fr = Z[(name, h, "full")]
            q, qd = M.m17_of(fr, "full"), M.m17_of(Z[(name, h, "dev")], "dev")
            ym = M.year_rows(fr, h).attrs
            par, est = n_params(name, h)
            lo, hi = S.CORRIDOR[h]
            sep = t2019.get((name, h), {}).get("test")
            rows.append({"версия": NAMES[name][0], "id": NAMES[name][1] or S.EXACT_ID[h], "h": h, "цель": S.TARGET[h], "коридор": f"{lo:.3f}–{hi:.3f}", "М17_dev": qd, "М17_full": q,
                         "отклонение_от_цели_%": 100.0 * (q / S.TARGET[h] - 1.0), "в_коридоре": S.in_corridor(q, h), "среднее_девяти_годовых_по_бумагам": ym["mean_of_years"],
                         "D1_среднее_девяти_годовых_пула": ym["D1"], "2019_строки_ряда_full": M.m17_of(fr, "full", years=[S.TEST_YEAR]), "2019_отдельный_прогон": sep if sep is not None else np.nan,
                         "параметров": par, "оценок_full": est})
    return pd.DataFrame(rows)
