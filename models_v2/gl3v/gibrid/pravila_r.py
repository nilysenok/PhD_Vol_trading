"""Слой Р (Z15, карточка К13): прогнозы закрытых компонент других горизонтов на ту же дату d — входы пула более короткого горизонта. Обучения нет.

В пул h1 добавляются `f_h5_{harj,lgbm,xgb}` и `f_h22_{harj,lgbm,xgb}`, в пул h5 — `f_h22_{harj,lgbm,xgb}`; в h22 Р пуст. Ряд берётся из столбцов `f_harj`, `f_lgbm`, `f_xgb` панели `panel_r7` горизонта-источника по ключу (ticker, date);
строки — все строки панели периода (full; T2019: 2017–2018 из full, 2019 из T2019; 2026): флаг v_m17 касается цели строки (4 строки с целью в выходной), а не прогноза на дату d, поэтому по нему источник не фильтруется. Прогноз на дату d — значение на дату d, не следующей строки (мутация (г) — `SDVIG_R` = 1).
Проверка сдвига (Д1, `rasshir_sdvig`): корреляция ln f столбца с ln RV дня d + s, s = −2…+1; RV дней — из столбца `rv` панели h1 (RV дня tp). Максимум обязан быть на s = 0.
"""
from __future__ import annotations

import pandas as pd

from . import rasshir_sdvig as RS

DRUGIE = {1: (5, 22), 5: (22,), 22: ()}
MODELI = ("harj", "lgbm", "xgb")
SDVIG_R = 0  # строк вперёд по бумаге: 0 — прогноз той же даты


def imena(h: int) -> list:
    """Имена новых столбцов Р в пуле горизонта h."""
    return [f"f_h{g}_{m}" for g in DRUGIE[h] for m in MODELI]


def istochnik(g: int, period: str, pan) -> pd.DataFrame:
    """Прогнозы трёх компонент горизонта g по ключу (ticker, date): full — v_m17; T2019 — 2017–2018 из full и 2019 из T2019; Y2026 — full и строки 2026 года. `pan(period, h)` — панель."""
    c = ["ticker", "date", *[f"f_{m}" for m in MODELI]]
    f = pan("full", g)[c]
    if period == "full":
        return f
    if period == "T2019":
        t = pan("T2019", g)
        return pd.concat([f[f["date"].dt.year <= 2018], t[t["date"].dt.year == 2019][c]], ignore_index=True)
    return pd.concat([f, pan("Y2026", g)[c]], ignore_index=True)


def sobrat(h: int, df: pd.DataFrame, istochniki: dict, sdvig: int | None = None) -> pd.DataFrame:
    """Строки df (ticker, date, …) плюс столбцы Р по ключу; порядок строк df сохраняется. Нет строки источника — NaN (решает вызывающий). `sdvig` — мутация: значение следующей строки бумаги."""
    sd = SDVIG_R if sdvig is None else sdvig
    out = df
    for g in DRUGIE[h]:
        s = istochniki[g].sort_values(["ticker", "date"]).reset_index(drop=True)
        if s.duplicated(["ticker", "date"]).any():
            raise ValueError(f"повтор (ticker, date) в источнике h{g}")
        fc = [f"f_{m}" for m in MODELI]
        if sd:
            s[fc] = s.groupby("ticker")[fc].shift(-sd)
        out = out.merge(s.rename(columns={f"f_{m}": f"f_h{g}_{m}" for m in MODELI}), on=["ticker", "date"], how="left", validate="one_to_one")
    return out


def zapolnit(h: int, df: pd.DataFrame) -> tuple:
    """Одиночные пропуски столбцов Р (одна строка бумаги подряд; в full — LightGBM h22 в 4 строках: цель в выходной день) заполнены значением предыдущей строки той же бумаги (дата раньше d, будущего нет); длиннее одной строки — не заполняется.
    Возвращает (df, число заполненных ячеек)."""
    out, n = df.copy(), 0
    for c in imena(h):
        f = out.groupby("ticker")[c].ffill(limit=1)
        n += int(out[c].isna().sum() - f.isna().sum())
        out[c] = f
    return out, n


def otobrat(h: int, df: pd.DataFrame, strogo: bool) -> tuple:
    """Столбцы Р без пропусков в строках df (годятся в пул) и отброшенные; `strogo` (full) — пропуск есть: отказ; столбец должен быть положительным."""
    ok, bad = [], []
    for c in imena(h):
        if df[c].isna().any():
            if strogo:
                raise ValueError(f"в столбце {c} есть пропуски в строках периода")
            bad.append(c)
        elif not (df[c] > 0).all():
            raise ValueError(f"в столбце {c} есть значения ≤ 0")
        else:
            ok.append(c)
    return ok, bad


def proverka_sdviga(df: pd.DataFrame, cols, p1: pd.DataFrame) -> pd.DataFrame:
    """Корреляция ln f столбцов `cols` с ln RV дня d + s (s = −2…+1) и вердикт (`rasshir_sdvig`); `p1` — панель h1 (ticker, tp, rv): RV дня tp."""
    hist = pd.DataFrame(dict(ticker=p1["ticker"].to_numpy(), date=p1["tp"].to_numpy(), rv=p1["rv"].to_numpy()))
    return RS.korrelyaciya(df, list(cols), hist.drop_duplicates(["ticker", "date"]))
