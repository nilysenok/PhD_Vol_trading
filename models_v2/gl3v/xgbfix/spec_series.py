"""Лист С: загрузка рядов (только чтение). Печатные ряды режутся по дате прогноза ≤ 31.12.2025 при чтении parquet (`stat.series.read_frame`);
ряды версий — функциями проекта (среднее потерь зёрен, КЛ версии). Нет файла — `NoSeries` с причиной (в таблице «нет ряда»)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17_series as ms
from models_v2.gl3v.common import data
from models_v2.gl3v.lest_xg5 import frames as lest
from models_v2.gl3v.stat import series as S

NoSeries = S.NoSeries
HS = (1, 5, 22)
LAST_DATE = pd.Timestamp("2025-12-31")  # последняя дата прогноза, читаемая при загрузке
FEATURES = data.FEATURES_DISS  # панель диссертации (подменяется в тесте)
SPECS = {1: ("UPR8.XG1.I120", "KL1"), 5: ("LAD.XG5.XL6.К1", "KL1"), 22: ("UPR8.XG22.L6", "KL0")}  # текущие (PRAVILA п. 0.7)
I5 = ("UPR8.XG5.I5", "KL1")  # действующая в R14 простая h5, рядом с XL6·К1


def printed(model: str, h: int) -> list:
    """Печатный ряд диссертации `<model>_h<h>_annual.parquet` (WF): date, ticker, rv, f; строки ≥ 2026 не читаются."""
    return [S.read_frame(ms.WF / f"{model}_h{h}_annual.parquet")]


def printed_test2019(h: int) -> list:
    """Печатный ряд «тест 2019» (`test_2019/xgboost_h<h>.parquet`): модель обучена один раз, тест — 2019 год."""
    return [S.read_frame(ms.T19 / f"xgboost_h{h}.parquet")]


def current(h: int) -> list:
    """Текущая спецификация: h1 `UPR8.XG1.I120`, h5 `LAD.XG5.XL6.К1` (лестница, КЛ1), h22 `UPR8.XG22.L6`; кадры по зёрнам."""
    if h == 5:
        return lest.final("XL6", "К1", "full")
    sid, kl = SPECS[h]
    return S.version_frames(S.find_version(h, sid, kl), "full")


def current_raw(h: int) -> list:
    """Дополнение 04.12 (круг 2), после счёта: текущая версия БЕЗ калибровки («сырой» ряд, кадры по зёрнам): h5 — файлы ступени XL6 (dev + добавка) как есть; h1, h22 — версия манифеста с КЛ0."""
    if h == 5:
        return [pd.concat([S.read_frame(p) for p in grp], ignore_index=True) for grp in lest.files("XL6", "full")]
    return S.version_frames({**S.find_version(h, SPECS[h][0], SPECS[h][1]), "kl": "KL0"}, "full")


def current_i5() -> list:
    """`UPR8.XG5.I5` (КЛ1) — действующая простая h5 выпуска R14."""
    return S.version_frames(S.find_version(5, *I5), "full")


def har_version(h: int, role: str) -> dict | None:
    """Версия HAR-J манифеста FIX R14 с ролью `exact` | `simple` (модель строго `HAR-J`); нет — None; больше одной — ошибка."""
    got = [v for v in S.fix_versions(h) if v["model"] == "HAR-J" and v["role"] == role]
    if len(got) > 1:
        raise ValueError(f"h={h}: версий HAR-J с ролью {role}: {len(got)}")
    return got[0] if got else None


def har_frames(v: dict) -> list:
    """Кадры версии HAR-J (full); если файла нет в копии — `NoSeries` с путём."""
    return S.version_frames(v, "full")


def tp_of(h: int) -> pd.DataFrame:
    """Дата цели t⁺ каждой строки (date, ticker, tp): панель диссертации режется по дате прогноза ≤ 31.12.2025 ПРИ ЧТЕНИИ parquet (строки 2026 не материализуются),
    t⁺ = дата h-й следующей строки бумаги (как `data._add_targets`). У последних h строк бумаги следующих строк в обрезанной панели нет — tp = NaT (t⁺ после 31.12.2025)."""
    P = pd.read_parquet(FEATURES, columns=["date", "ticker"], filters=[("date", "<=", LAST_DATE)])
    P["date"] = pd.to_datetime(P["date"])
    P = P[P["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    P["tp"] = P.groupby("ticker", sort=False)["date"].shift(-h)
    return P[["date", "ticker", "tp"]]
