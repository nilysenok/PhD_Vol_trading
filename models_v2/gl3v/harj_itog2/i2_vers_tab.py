"""HARJ-ITOG2: таблицы пакета версии сверх `i2_period`, `i2_period2`: доли замен и М17 без замен по годам (`PERIOD_FILTR_GODA.csv`) и устойчивость в периоде до 2025 (`USTOJCH_DO2025.csv`; период до 03.02.2026 — `PERIOD_USTOJCH.csv`).
Определения те же, что у базовой: доля замен = замены / все строки ряда за период (включая rv ≤ 0); М17 без замен — вариант А (замена только ŷ ≤ 0 и не конечных, ряд `f_nof`); «без года» считается по девяти годам 2017–2025 —
строка «без 2026» (сам период до 2025) исключением года не считается (`counts`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import i2_period as P, i2_spec as S, i2_ustojch as U

H = S.HORIZONS
NO_2026 = "2026"  # строка «без 2026» в таблицах периода до 03.02.2026: равна периоду до 2025, исключением года не считается


def filter_years(Zf: dict, Z26: dict) -> pd.DataFrame:
    """Для горизонта и года (2017–2025 и янв–фев 2026): строк, замен, доля замен, М17 года с фильтром и без замен (вариант А; пусто, если в рядах нет `f_nof`)."""
    rows = []
    for h in H:
        b = P.frame_b(P.prep(Zf[h]), Z26[h])
        has = "f_nof" in b.columns
        ym = P.year_m17(b)
        yn = P.year_m17(b.assign(f=b["f_nof"])) if has else None
        yr = b["date"].dt.year
        for y in P.YEARS_B:
            g = b[yr == y]
            n, z = int(len(g)), int(g["repl"].sum())
            rows.append({"h": h, "год": str(y) if y < P.Y26 else P.PER_26, "строк": n, "замен": z, "доля_замен_%": 100.0 * z / n if n else float("nan"), "М17_с_фильтром": float(ym.get(y, np.nan)),
                         "М17_без_замен_А": float(yn.get(y, np.nan)) if has else float("nan")})
    return pd.DataFrame(rows)


def ustojch_2025(Zf: dict, Zt: dict) -> pd.DataFrame:
    """Устойчивость в периоде до 2025 (без каждого года из девяти и без каждой бумаги из 17): строка «с фильтром» и, если в рядах есть `f_nof`, «без фильтра»; D — по шести числам (три full, три теста 2019)."""
    Z = {**{("full", h): Zf[h] for h in H}, **{("test", h): Zt[h] for h in H}}
    both = all("f_nof" in Zf[h].columns and "f_nof" in Zt[h].columns for h in H)
    parts = []
    for flt in S.FILTERS if both else S.FILTERS[:1]:
        parts += list(U.exclusions(*U.frames(Z, flt), flt))
    return pd.concat(parts, ignore_index=True)


def counted(u: pd.DataFrame) -> pd.DataFrame:
    """Строки таблицы устойчивости, входящие в счёт: без строки «без 2026» (вид «год», исключено «2026»)."""
    return u[~((u["вид"] == "год") & (u["исключено"].astype(str) == NO_2026))]


def counts(u: pd.DataFrame) -> pd.DataFrame:
    """Сколько исключений оставляют D не выше 2 / 3 / 5 % (допуск движка): по фильтру и виду; «всего» — без строки «без 2026» (девять лет, 17 бумаг)."""
    c = counted(u)
    return pd.DataFrame([{"фильтр": f, "исключения": k, **U.le_counts(g["D_%"])} for (f, k), g in c.groupby(["фильтр", "вид"], sort=False)])
