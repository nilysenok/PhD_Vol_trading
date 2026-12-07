"""Лист ИТ-Л3: метрики версии и HAR-J K14 в двух периодах («до 2025» — даты прогноза 2017–2025; «до 03.02.2026» — те же строки плюс даты прогноза 2026 года с датой цели не позже 03.02.2026).

Чтение А (каноническое, `st26_metrika`): год ДАТЫ прогноза, rv > 0, цель известна; М17 — среднее по 17 бумагам среднего QLIKE бумаги по ВСЕМ строкам периода (не среднее годовых — как у HAR-J `ITOG2/ITOG.md`, п. 11).
Версия по горизонтам — из `VYBOR_K11.csv` (ступень и форма читаются из файла). Строки версии: ячейки якорей 2017–2025 (копии в `period2/cells/`) и 2026; цели конца декабря 2025 — из расширенной матрицы
(`st30_reestr.fill_targets`; заполнено 17 / 85 / 374). Тест 2019 от периода не зависит. Отложенная выборка не читается: строка с датой цели позже `LIMIT` в расчёт не входит (`select_period`).
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from . import ocenka, st26_metrika as MK
from .consts import DOC
from .st39_data import LIMIT, MATRIX_P2, P2_CELLS

VYBOR = DOC / "krug_11/VYBOR_K11.csv"
HARJ = MK.K14_DIR.parent  # …/ITOG2 (копия HAR-J: только чтение)
K14_2026 = HARJ / "ryady_2026"
YEARS_P1, YEARS_P2 = tuple(range(2017, 2026)), tuple(range(2017, 2027))
GOALS = (("h1 full", 1, "full", 0.390), ("h1 т2019", 1, "t19", 0.270), ("h5 full", 5, "full", 0.930), ("h5 full+", 5, "full", 0.700), ("h5 т2019", 5, "t19", 0.385),
         ("h22 full", 22, "full", 1.100), ("h22 full+", 22, "full", 0.855), ("h22 т2019", 22, "t19", 0.459))  # цели: krug_11/CELI_K11.csv
K14_GOALS = {(1, "full"): 0.480, (5, "full"): 0.740, (22, "full"): 0.900, (1, "t19"): 0.297, (5, "t19"): 0.413, (22, "t19"): 0.456}  # цели HAR-J (ZAPISKA_CHATAM.md)


def vybor() -> dict:
    """{h: (ступень, форма, строка файла)} из `VYBOR_K11.csv`."""
    with open(VYBOR, newline="") as f:
        return {int(r["h"]): (r["stupen"], r["forma"], r) for r in csv.DictReader(f, delimiter=";")}


def select_period(fr: pd.DataFrame, limit: pd.Timestamp = LIMIT) -> pd.DataFrame:
    """Строки чтения А с датой цели не позже `limit` (строка с более поздней целью в расчёт не входит)."""
    a = MK.select(fr, "A")
    return a[a["tdate"] <= limit]


def m17(fr: pd.DataFrame, years, limit: pd.Timestamp = LIMIT) -> float:
    return MK.mean_qlike(select_period(fr, limit), years)


def numbers(fr: pd.DataFrame) -> dict:
    """{full_p1 (2017–2025), full_p2 (до 03.02.2026), t19, jan_feb (2026), n_p1, n_p2, n_jan}: М17 чтения А."""
    s = select_period(fr)
    return {"full_p1": MK.mean_qlike(s, YEARS_P1), "full_p2": MK.mean_qlike(s, YEARS_P2), "t19": MK.mean_qlike(s, [MK.TEST_YEAR]), "jan_feb": MK.mean_qlike(s, [2026]),
            "n_p1": int(MK.year_of(s).isin(YEARS_P1).sum()), "n_p2": int(MK.year_of(s).isin(YEARS_P2).sum()), "n_jan": int((MK.year_of(s) == 2026).sum())}


def targets_p2(h: int) -> pd.DataFrame:
    """Цели расширенной матрицы (ticker, date, tp, rv) — для строк, у которых в ячейках цели нет (конец декабря 2025)."""
    m = pd.read_parquet(MATRIX_P2, columns=["ticker", "date", f"y{h}", f"tp{h}"])
    return m[m[f"y{h}"].notna()].rename(columns={f"tp{h}": "tp", f"y{h}": "rv"}).reset_index(drop=True)


def version_frame(stage: str, form: str, h: int, root: Path = P2_CELLS) -> tuple:
    """(ряд формы версии (date, ticker, rv, f, tdate) за якоря 2017–2026, заполнено целей, строк без цели)."""
    from . import st14_forms, st30_reestr, st35_stages
    st35_stages.register()
    st14_forms.enable()
    rows = ocenka.read_stage(stage, h, YEARS_P2, None, root)
    if rows is None:
        raise FileNotFoundError(f"{stage} h{h}: ячейки якорей 2017–2026 в {root} не готовы")
    rows, got, left = st30_reestr.fill_targets(rows, targets_p2(h))
    return MK.form_series(rows, forms=(form,))[form], got, left


def k14_frame(h: int, harj_dir: Path = MK.K14_DIR, y2026: Path = K14_2026) -> pd.DataFrame:
    """Ряд K14 (full 2017–2025 и ряды января–февраля 2026) в виде (date, ticker, rv, f, tdate); файлы HAR-J — только чтение."""
    a = pd.read_parquet(harj_dir / MK.k14_file(h))
    b = pd.read_parquet(y2026 / MK.k14_file(h).replace(f"_h{h}.", f"_Y2026_h{h}."))
    return pd.concat([a, b], ignore_index=True).rename(columns={"tp": "tdate"})[["date", "ticker", "rv", "f", "tdate"]]


def k14_t19(h: int, harj_dir: Path = MK.K14_DIR) -> float:
    """М17 теста 2019 у K14 — отдельный прогон HAR-J (`…_T2019_h{h}.parquet`; в записке 0.298536 / 0.407206 / 0.462513)."""
    fr = pd.read_parquet(harj_dir / MK.k14_file(h).replace(f"_h{h}.", f"_T2019_h{h}.")).rename(columns={"tp": "tdate"})
    return MK.mean_qlike(select_period(fr[["date", "ticker", "rv", "f", "tdate"]]), [MK.TEST_YEAR])


def vnum(row: dict, col: str) -> float:
    """Число из `VYBOR_K11.csv` (десятичная запятая)."""
    return float(row[col].replace(",", "."))


def keys_match(ver: pd.DataFrame, k14: pd.DataFrame) -> dict:
    """Строки января–февраля 2026: ключи (бумага, дата) версии с целью и K14 совпадают; rv совпал до 1e-12 (отн.)."""
    a = ver[(ver["date"].dt.year == 2026) & ver["rv"].notna()].set_index(["ticker", "date"])
    b = k14[k14["date"].dt.year == 2026].set_index(["ticker", "date"])
    same = a.index.equals(b.index) if len(a) == len(b) else False
    if not same:
        same = set(a.index) == set(b.index)
    j = a.join(b, how="inner", lsuffix="_v", rsuffix="_k")
    rel = float((j["rv_v"] / j["rv_k"] - 1.0).abs().max()) if len(j) else float("nan")
    return {"n_ver": len(a), "n_k14": len(b), "keys": bool(same), "rv_rel": rel}


def status(fact: float, goal: float) -> str:
    return "взята" if fact <= goal else "не взята"


def deviation(fact: float, goal: float) -> float:
    return MK.deviation(fact, goal)
