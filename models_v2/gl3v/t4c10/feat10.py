"""Р7-K10, K10-0: признаки дня d цикла 10 (C10) — блоки G2, G4, G5, G11 карточки `C10_CARD_h1.md` (разд. 1); определения — `T4/C10/diag/e1_resid.py::build_features` без изменения смысла.

PIT (ARH10 разд. 1.4): признак дня d использует данные не позже закрытия d: доходности close_d / close_{d−n} (сессии бумаги в панели), объём_d против скользящего среднего окна ≤ d (22, min 10 / 250, min 60),
состав дня d (полудисперсия, доли утра и вечера, BV/RV, skew), склад M10 — строка даты d (`e5`, `e22` — скользящие средние e по 5 (min 3) и 22 (min 10) строкам бумаги ≤ d).
Блоки: G4 рычаг — r_n = ln close_d − ln close_{d−n}, rn_n = min(r_n, 0), n = 1, 5, 22; G5 объём — vol22, vol250; G2 — neg_sh = RS⁻/RV, morn_sh, even_sh, bv_rv = ln(BV/RV), rskew;
G11 — e, e5, e22, z2, z3, xD, xWs, lg. Нет значения (NaN) остаётся NaN: после стандартизации NaN → 0 (Д4, объявлено; доля NaN по признакам печатается в `kadr10`).
Close в панели не скорректирован на дивиденды: гэп отсечки попадает в r_n (риск ARH10 ❓ 2; контроль — строка INTg без G4). Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

G4 = ["r1", "r5", "r22", "rn1", "rn5", "rn22"]
G5 = ["vol22", "vol250"]
G2 = ["neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]
G11 = ["e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"]
ELL = ["ellL", "ellX"]
NEW = G4 + G5 + G2 + G11                  # 21 признак без каналов
INT_COLS = ELL + NEW                      # 23 признака INT
HG_COLS = NEW[:13]                        # G4 + G5 + G2 — 13 признаков деревьев HG
M10_COLS = ["e", "z2", "z3", "xD", "xWs", "lg"]
PANEL_COLS = ["date", "ticker", "rv", "rsv_neg", "rv_morning", "rv_evening", "bv", "rskew", "close", "volume"]


def build(panel: pd.DataFrame, m10: pd.DataFrame) -> pd.DataFrame:
    """Признаки NEW по строкам панели (date, ticker) — только прошлое и день d. `panel` — `common.data.load(..., features="mix")`, `m10` — склад M10 (date, ticker, M10_COLS)."""
    p = panel[PANEL_COLS].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    rv = p["rv"].clip(lower=1e-12)
    f = pd.DataFrame({"date": p["date"], "ticker": p["ticker"]})
    f["neg_sh"] = p["rsv_neg"] / rv
    f["morn_sh"] = p["rv_morning"] / rv
    f["even_sh"] = p["rv_evening"] / rv
    f["bv_rv"] = np.log((p["bv"] / rv).clip(lower=1e-6))
    f["rskew"] = p["rskew"]
    lc = np.log(p["close"].clip(lower=1e-12))
    for n in (1, 5, 22):
        r = lc - g["close"].transform(lambda s, n=n: np.log(s.clip(lower=1e-12)).shift(n))
        f[f"r{n}"], f[f"rn{n}"] = r, np.minimum(r, 0)
    lv = np.log(p["volume"].clip(lower=1))
    f["vol22"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(22, min_periods=10).mean())
    f["vol250"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(250, min_periods=60).mean())
    f = f.merge(m10[["date", "ticker"] + M10_COLS], on=["date", "ticker"], how="left").sort_values(["ticker", "date"]).reset_index(drop=True)
    gg = f.groupby("ticker", sort=False)
    f["e5"] = gg["e"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    f["e22"] = gg["e"].transform(lambda s: s.rolling(22, min_periods=10).mean())
    return f[["date", "ticker"] + NEW]
