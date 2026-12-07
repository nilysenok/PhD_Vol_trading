"""М17 в двух периодах: 2017–2025, 2017 — 03.02.2026 (строки 2026 года добавлены к пулу) и январь–февраль 2026 отдельно. Чтение А: строка относится к году даты прогноза.

QLIKE и М17 — только импорт (`lgbm_h5a.score` → `common.evalq`, `common.m17`); второго определения нет. Потеря строки — среднее по кадрам (зёрна h5), QLIKE бумаги — среднее по её строкам,
М17 — среднее по 17 бумагам; строки с rv ≤ 0 вне счёта. Периоды различаются только набором лет: пул строк, не среднее по годам.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17 as _m17
from models_v2.gl3v.lgbm_h5a import score
from models_v2.gl3v.lgbm_nhp26 import guard, spec


def table(frames: list, col: str = "f") -> pd.DataFrame:
    """date, ticker, rv, year, a: потеря строки; кадры проверены на предел дат."""
    for i, f in enumerate(frames):
        guard.check_dates(f, f"кадр {i}")
    return score.table(frames, col)


def periods(L: pd.DataFrame) -> dict:
    """{full: М17 2017–2025, period: М17 2017 — 03.02.2026, jf: М17 янв–фев 2026 (NaN, если 2026 нет), n_jf: строк 2026, t_jf: бумаг 2026, n_full, n_period}."""
    yrs = set(L["year"])
    out = {"full": score.m17_of(L, spec.Y_FULL), "n_full": int(L["year"].isin(spec.Y_FULL).sum())}
    s26 = L[L["year"] == 2026]
    out |= {"n_jf": int(len(s26)), "t_jf": int(s26["ticker"].nunique())}
    if 2026 in yrs:
        out["period"] = score.m17_of(L, spec.Y_PERIOD)
        out["jf"] = _jf(L)
        out["n_period"] = int(L["year"].isin(spec.Y_PERIOD).sum())
    else:
        out |= {"period": float("nan"), "jf": float("nan"), "n_period": out["n_full"]}
    return out


def _jf(L: pd.DataFrame) -> float:
    try:
        return score.m17_of(L, [2026])
    except _m17.M17Refusal:
        return float("nan")  # бумаг в 2026 году не 17: число не определено, подмены нет


def harj_frame(h: int, y2026: bool) -> pd.DataFrame:
    """Ряд новой HAR-J K14: full (`ryady/`) или якорь 2026 (`ryady_2026/`); предикат даты при чтении."""
    d = spec.HARJ / ("ryady_2026" if y2026 else "ryady") / f"{spec.HARJ_NAME}{'_Y2026' if y2026 else ''}_h{h}.parquet"
    f = pd.read_parquet(d, columns=["ticker", "date", "tp", "f", "rv"], filters=[("date", "<", spec.UNTIL)])
    f["date"] = pd.to_datetime(f["date"])
    return guard.check_dates(f, d.name)


def harj_periods(h: int) -> dict:
    full, y26 = harj_frame(h, False), harj_frame(h, True)
    return periods(table([pd.concat([full[full["date"].dt.year <= 2025], y26], ignore_index=True)]))
