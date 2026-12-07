"""Лист ИТ-Л2 (блок X-026, после взятия целей): чистые функции рядов прогнозов и дневных потерь версии XGBoost для линии гибрида — схема как у рядов HAR-J K14 (`ITOG2/ryady/README.md`).

Ряд: `ticker, date, tp, f, rv, step, repl, opora`. `f` — прогноз RV версии в её форме (форма применена: exp(ŷ + c·s²)); `opora` — прогноз опоры без деревьев в ТОЙ ЖЕ форме (ячейки `T28{o}_0`, свои s²);
`rv` — цель (для строк конца декабря 2025 — из панели, `st26_cel`); `tp` — дата цели; `step` — год даты прогноза (якорь); `repl` — строка, где ŷ версии побитно равен ŷ опоры (запрет поправки на выходных
и якорь без обучающих строк: деревьев нет), у K14 — «заменён фильтром» (другая причина, тот же столбец). Потери: плюс `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0 и при пустой цели), `god` (год даты
прогноза), `v_m17` (строка входит в М17, чтение А: год даты в окне, rv > 0, цель известна), `tp_le_2025` (дата цели не позже 31.12.2025, чтение Б); у теста 2019 — `rol` (всегда `test2019`).
Здесь нет чтения файлов: ячейки и панель читает `st38_ryady`. Прежние файлы пакета не меняются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["ticker", "date"]
SERIES_COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl", "opora"]
LOSS_EXTRA = ["loss", "god", "v_m17", "tp_le_2025"]
YEARS_FULL = tuple(range(2017, 2026))
TEST_YEAR = 2019
TMAX_B = pd.Timestamp("2025-12-31")
EPS = 1e-10  # нижняя обрезка f, как `consts.EPS` пакета (сверяется тестом с самим пакетом)
SHIFT = {"exp": ("none", 0.0), "T2a": ("s2_tr", 0.5), "T2b": ("s2_val", 0.5), "T2p": ("s2_tr", 0.25), "T2v": ("s2_v", 0.5)}


def apply_form(rows: pd.DataFrame, form: str, eps: float = EPS) -> np.ndarray:
    """Прогноз RV формы: exp(ŷ + c·s²), c и s² — по `SHIFT` (T2a — 0,5·s²-обуч.; T2v — 0,5·s²-остатков валидации лет якорей `s2_v`), снизу обрезка `eps`. Форма не из списка — KeyError."""
    col, c = SHIFT[form]
    add = 0.0 if col == "none" else c * rows[col].to_numpy(dtype=float)
    return np.clip(np.exp(rows["yhat"].to_numpy(dtype=float) + add), eps, None)


def fill_targets(rows: pd.DataFrame, tp_rv: pd.DataFrame) -> pd.DataFrame:
    """Цель и её дата в пустых `rv`, `tdate` — из `tp_rv` (ticker, date, tp, rv; строки конца декабря 2025 из панели); заданные не меняются."""
    t = tp_rv.set_index(KEY)
    idx = pd.MultiIndex.from_frame(rows[KEY])
    out = rows.copy()
    empty = out["rv"].isna().to_numpy() | out["tdate"].isna().to_numpy()
    for col, src in (("rv", "rv"), ("tdate", "tp")):
        new = t[src].reindex(idx).to_numpy()
        out[col] = np.where(empty, new, out[col].to_numpy())
    out["tdate"] = pd.to_datetime(out["tdate"])
    return out


def make_series(rows_v: pd.DataFrame, rows_o: pd.DataFrame, form: str, tp_rv: pd.DataFrame, eps: float = EPS) -> pd.DataFrame:
    """Ряд версии: строки ячеек версии и опоры (ticker, date, tdate, rv, yhat, s2_tr, s2_val[, s2_v]) → таблица `SERIES_COLS`, порядок (бумага, дата). Наборы ключей различаются или есть дубли — ValueError."""
    for r in (rows_v, rows_o):
        if r.duplicated(KEY).any():
            raise ValueError("дубли ключа (ticker, date) в строках ячеек")
    v, o = fill_targets(rows_v, tp_rv).sort_values(KEY).reset_index(drop=True), fill_targets(rows_o, tp_rv).sort_values(KEY).reset_index(drop=True)
    if len(v) != len(o) or not (v[KEY].to_numpy() == o[KEY].to_numpy()).all():
        raise ValueError("ключи версии и опоры различаются")
    return pd.DataFrame({"ticker": v["ticker"].to_numpy(), "date": v["date"].to_numpy(), "tp": v["tdate"].to_numpy(), "f": apply_form(v, form, eps), "rv": v["rv"].to_numpy(dtype=float),
                         "step": v["date"].dt.year.to_numpy(dtype="int64"), "repl": v["yhat"].to_numpy() == o["yhat"].to_numpy(), "opora": apply_form(o, form, eps)})


def qlike(rv, f) -> np.ndarray:
    """QLIKE = r − ln r − 1, r = rv / f; NaN (пусто) при rv ≤ 0, пустом rv или f ≤ 0."""
    rv, f = np.asarray(rv, dtype=float), np.asarray(f, dtype=float)
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(f) & (f > 0)
    r = np.where(ok, rv, 1.0) / np.where(ok, f, 1.0)
    return np.where(ok, r - np.log(r) - 1.0, np.nan)


def make_losses(series: pd.DataFrame, years=YEARS_FULL, rol: str | None = None) -> pd.DataFrame:
    """Файл потерь: столбцы ряда + `loss`, `god`, `v_m17` (год даты прогноза в `years`, rv > 0, цель известна), `tp_le_2025` (дата цели не позже 31.12.2025); `rol` — столбец роли (тест 2019). Строки rv ≤ 0 остаются."""
    d = series[SERIES_COLS].copy()
    d["loss"] = qlike(d["rv"], d["f"])
    d["god"] = d["date"].dt.year.to_numpy(dtype="int64")
    d["v_m17"] = d["god"].isin(list(years)).to_numpy() & (d["rv"] > 0).to_numpy() & d["tp"].notna().to_numpy()
    d["tp_le_2025"] = (d["tp"] <= TMAX_B).to_numpy()
    if rol is not None:
        d["rol"] = rol
    return d


def year_slice(frame: pd.DataFrame, year: int = TEST_YEAR, rol: str | None = None) -> pd.DataFrame:
    """Строки одного года даты прогноза (тест 2019 — тот же прогон, что full); `rol` — столбец роли. Для потерь `v_m17` пересчитан на окно одного года."""
    d = frame[frame["date"].dt.year == year].reset_index(drop=True)
    if "loss" in d:
        d["v_m17"] = (d["god"] == year).to_numpy() & (d["rv"] > 0).to_numpy() & d["tp"].notna().to_numpy()
    if rol is not None:
        d["rol"] = rol
    return d


def m17(losses: pd.DataFrame, reading: str = "A") -> float:
    """М17 по файлу потерь: среднее по бумагам среднего loss бумаги по строкам `v_m17` (чтение Б — ещё `tp_le_2025`), как в README HAR-J."""
    sel = losses["v_m17"] & losses["tp_le_2025"] if reading == "B" else losses["v_m17"]
    return float(losses[sel].groupby("ticker")["loss"].mean().mean())


def d_series(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Ряд d_t по рецепту README HAR-J: `a` — версия, `b` — база сравнения; общие строки окна М17 (v_m17 у обоих), вес 1 / (17 · n бумаги), сумма по бумагам даты. Сумма = М17(b) − М17(a) на общих строках."""
    m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
    m = m[m["v_m17_a"] & m["v_m17_b"]]
    n = m.groupby("ticker")["loss_a"].transform("size")
    return ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()


def m17_common(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """(М17(a), М17(b)) на общих строках окна М17 — для сверки с суммой `d_series`."""
    m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
    m = m[m["v_m17_a"] & m["v_m17_b"]]
    g = m.groupby("ticker")[["loss_a", "loss_b"]].mean().mean()
    return float(g["loss_a"]), float(g["loss_b"])
