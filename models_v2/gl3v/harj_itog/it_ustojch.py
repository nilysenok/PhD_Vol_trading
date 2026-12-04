"""HARJ-ITOG: устойчивость (пункт 5). Без каждого года (9) и без каждой бумаги (17) — пересчёт М17 full без исключённого; блочный бутстрап по датам — функции `harj22.bootm` (стационарный Политис–Романо,
средний блок 44 дня = `mean_block(22)`, seed 2811, B = 9999, как в карточке `UPR8`); центровки нет. Интервалы — процентильные «как есть»."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj22 import bootm

from . import it_metr as M, it_spec as S


def boot_values(L: pd.DataFrame, resample_fn=None) -> np.ndarray:
    """М17* по B выборкам дат (NaN — выборка, где у бумаги нет строк)."""
    return bootm.m17_star(L, S.BOOT_H, S.BOOT_B, S.BOOT_SEED, resample_fn)


def boot_summary(x: np.ndarray, point: float, h: int) -> dict:
    """Интервалы 10–90 % и 2,5–97,5 %, доля выборок в коридоре ±5 % цели и доля с М17* ≤ цели, смещение; невалидные (NaN) — отдельно и не входят в доли."""
    v = x[np.isfinite(x)]
    lo, hi = S.CORRIDOR[h]
    q = {k: float(np.percentile(v, k)) for k in (2.5, 10, 50, 90, 97.5)}
    return {"h": h, "B": int(len(x)), "невалидных": int(len(x) - len(v)), "точка": point, "p2_5": q[2.5], "p10": q[10], "p50": q[50], "p90": q[90], "p97_5": q[97.5],
            "доля_в_коридоре": float(np.mean((v >= lo) & (v <= hi))), "доля_М17_не_выше_цели": float(np.mean(v <= S.TARGET[h])), "смещение": float(v.mean() - point), "sd": float(v.std(ddof=1))}


def jackknife(L: pd.DataFrame, h: int) -> tuple:
    """(таблица «без года», таблица «без бумаги»): исключение, М17 без него, отклонение от цели %, в коридоре; число выходов из коридора — в `attrs['выходов']`."""
    wy, wt = M.without_year(L), M.without_ticker(L)
    out = []
    for kind, vals in (("год", wy), ("бумага", wt)):
        df = pd.DataFrame({"h": h, "исключено": [str(k) for k in vals], "М17": list(vals.values())})
        df["отклонение_от_цели_%"] = 100.0 * (df["М17"] / S.TARGET[h] - 1.0)
        df["в_коридоре"] = [S.in_corridor(v, h) for v in df["М17"]]
        df.attrs["выходов"] = M.exits(vals, h)
        out.append(df)
    return tuple(out)
