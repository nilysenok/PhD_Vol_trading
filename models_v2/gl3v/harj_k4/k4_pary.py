"""HARJ-K4: список дефектных пар пятискачковых ступеней (`DEFEKT/PARY_5SKACHKOV.csv`): 24 пары на горизонт вместо 23 — окно регрессоров 23 строки (t−22…t), потому что значение скачка дефектного дня
стоит в `jump_lag22` строки j + 22. Пары берутся у движка (`k3_dvizhok.defect_flags`, ступень с пятью скачками), а не пересчитываются заново; существующие файлы `DEFEKT/` не меняются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S3

from . import k4_spec as S

NAME = "PARY_5SKACHKOV.csv"
COLS = ["бумага", "дата_t", "дата_цели", "горизонт", "причина", "дефектный_день", "k"]


def _reason(i: int, j: int, h: int) -> tuple:
    """Причина пары строки i при дефектной строке j: цель (i + h = j), окно регрессоров (0 ≤ i − j ≤ 21) или лаг скачка 22 (i − j = 22)."""
    if i + h == j:
        return "цель на дефектном дне", ""
    k = i - j
    return (f"дефектный день в окне, позиция k={k}" if k <= 21 else "дефектный день в лаге скачка 22 (i − j = 22)"), k


def pairs(p: pd.DataFrame, days: pd.DataFrame, h: int) -> pd.DataFrame:
    st = S3.BY_N["S3k"]  # пять скачков: win_rows = 23
    flag = D.defect_flags(p, days, st, h) & p[f"y{h}"].notna().to_numpy()
    rows = []
    for t, ix in p.groupby("ticker", sort=False).indices.items():
        dts = p["date"].to_numpy()[ix]
        for j in np.flatnonzero(np.isin(dts, days.loc[days["ticker"] == t, "date"].to_numpy())):
            for i in [i for i in range(max(j - h, 0), min(j + 23, len(ix))) if flag[ix[i]] and (i + h == j or 0 <= i - j <= 22)]:
                why, k = _reason(i, j, h)
                rows.append({"бумага": t, "дата_t": pd.Timestamp(dts[i]).date(), "дата_цели": pd.Timestamp(dts[i + h]).date(), "горизонт": h, "причина": why, "дефектный_день": pd.Timestamp(dts[j]).date(), "k": k})
    return pd.DataFrame(rows, columns=COLS)


def build(p: pd.DataFrame) -> str:
    days = D.scan_days(p)
    df = pd.concat([pairs(p, days, h) for h in S.HORIZONS], ignore_index=True)
    return df.to_csv(index=False)  # формат PARY.csv: те же 23 пары на горизонт плюс пара строки j + 22 (лаг скачка 22)


def cmd_pary() -> list:
    text = build(D.load_panel("full"))
    (S.DEFEKT / NAME).write_text(text, encoding="utf-8")
    return [f"{NAME}: {text.count(chr(10)) - 1} строк"]
