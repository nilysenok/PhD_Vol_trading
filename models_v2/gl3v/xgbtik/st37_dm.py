"""Лист ИТ-Л1: чистые расчёты сравнения версии с базой (HAR-J K14) в чтении А — без чтения файлов.

Ряд (`series`) — кадр ticker, date (дата прогноза), tdate (дата цели), rv, loss; строки чтения А: цель известна (rv, tdate заданы), rv > 0 (`to_series`; потеря QLIKE = r − ln r − 1, r = rv / f).
Общая таблица (`wide`) — общие строки рядов по (ticker, date); факт rv и дата цели у всех рядов обязаны совпасть (иначе отказ). Окна — по году ДАТЫ прогноза: full 2017–2025;
bez2022 — full без года даты 2022; 2019 — даты 2019 года; dev — даты 2017–2021 и цель не позже 31.12.2021 (только М17).
М17 — среднее по 17 бумагам среднего дневной потери бумаги; не 17 бумаг — отказ. Ряд d_t (рецепт `ITOG2/ryady/README.md`): вес строки 1 / (17 · n бумаги), сумма по бумагам даты;
сумма ряда = М17(a) − М17(b); отрицательная разность — версия a лучше базы b. DM — `sravn_core.dm_hac` (Ньюи–Уэст, лаг max(5, h − 1), N(0,1)) и справочно `sravn_core.p_project` (тест проекта).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import sravn_core as C

N_TICKERS = 17
YEARS_FULL = tuple(range(2017, 2026))
CUT_DEV = pd.Timestamp("2021-12-31")
WINDOWS = ("full", "bez2022", "2019")  # окна теста; dev — только М17
REL_TOL = 1e-9
Refusal = C.Refusal


def to_series(fr: pd.DataFrame) -> pd.DataFrame:
    """Строки чтения А ряда прогноза (ticker, date, tdate, rv, f): цель известна, rv > 0; потеря QLIKE; не конечная потеря — отказ; дубли ключа — отказ."""
    ok = fr["rv"].notna() & fr["tdate"].notna() & (fr["rv"] > 0)
    out = fr.loc[ok, ["ticker", "date", "tdate", "rv"]].copy()
    out["loss"] = C.qlike(fr.loc[ok, "rv"], fr.loc[ok, "f"])
    if not np.isfinite(out["loss"].to_numpy()).all():
        raise Refusal("потеря строки не конечна (прогноз ≤ 0 или не число)")
    if out.duplicated(["ticker", "date"]).any():
        raise Refusal("дубли ключа (бумага, дата прогноза)")
    return out.reset_index(drop=True)


def wide(series: dict) -> pd.DataFrame:
    """Общие строки рядов {имя: ряд}: ticker, date, tdate, rv и loss_<имя>; порядок (дата, бумага). Факт rv (отн. 1e-9) и дата цели у рядов обязаны совпасть."""
    names = list(series)
    W = None
    for k in names:
        s = series[k].rename(columns={"loss": f"loss_{k}", "rv": f"rv_{k}", "tdate": f"tdate_{k}"})
        W = s if W is None else W.merge(s, on=["ticker", "date"], how="inner")
    k0 = names[0]
    for k in names[1:]:
        rel = (W[f"rv_{k}"] - W[f"rv_{k0}"]).abs() / W[f"rv_{k0}"]
        if len(rel) and float(rel.max()) > REL_TOL:
            raise Refusal(f"rv: расхождение рядов {k0} и {k} {float(rel.max()):.3e}")
        if (W[f"tdate_{k}"] != W[f"tdate_{k0}"]).any():
            raise Refusal(f"дата цели: ряды {k0} и {k} расходятся")
    W = W.rename(columns={f"rv_{k0}": "rv", f"tdate_{k0}": "tdate"})
    keep = ["ticker", "date", "tdate", "rv"] + [f"loss_{k}" for k in names]
    return W[keep].sort_values(["date", "ticker"]).reset_index(drop=True)


def mask(W: pd.DataFrame, w: str) -> pd.Series:
    """Строки окна w по году ДАТЫ прогноза (цель — только в dev)."""
    y = W["date"].dt.year
    full = y.between(YEARS_FULL[0], YEARS_FULL[-1])
    if w == "full":
        return full
    if w == "bez2022":
        return full & (y != 2022)
    if w == "2019":
        return y == 2019
    if w == "dev":
        return (y <= 2021) & (W["tdate"] <= CUT_DEV)
    raise KeyError(w)


def per_ticker(S: pd.DataFrame, cols) -> pd.DataFrame:
    """Средний дневной QLIKE каждой бумаги окна по столбцам cols."""
    return S.groupby("ticker")[list(cols)].mean()


def m17(q: pd.Series) -> float:
    """М17: среднее по 17 бумагам; не 17 или пустое значение — отказ."""
    if len(q) != N_TICKERS or q.isna().any():
        raise Refusal(f"бумаг {len(q)} из {N_TICKERS}: М17 не считается")
    return float(q.mean())


def m17_of(W: pd.DataFrame, name: str, w: str) -> float:
    return m17(per_ticker(W[mask(W, w)], [f"loss_{name}"])[f"loss_{name}"])


def d_series(S: pd.DataFrame, a: str, b: str) -> pd.Series:
    """d_t по датам прогноза: сумма по строкам даты (потеря a − потеря b) / (17 · n бумаги); сумма ряда = М17(a) − М17(b)."""
    n = S.groupby("ticker")["date"].transform("size")
    return ((S[f"loss_{a}"] - S[f"loss_{b}"]) / (N_TICKERS * n)).groupby(S["date"]).sum().sort_index()


def evaluate(W: pd.DataFrame, a: str, b: str, h: int, w: str) -> dict:
    """Числа окна w для пары (a — версия, b — база): строки, даты, М17 обеих, разность, разность в %, DM и оба p, число бумаг «a лучше»."""
    S = W[mask(W, w)]
    q = per_ticker(S, [f"loss_{a}", f"loss_{b}"])
    ma, mb = m17(q[f"loss_{a}"]), m17(q[f"loss_{b}"])
    d = d_series(S, a, b).to_numpy()
    r = C.dm_hac(d, C.lag_of(h))
    return {"okno": w, "n_rows": len(S), "n_dates": len(d), "m17_a": ma, "m17_b": mb, "razn": ma - mb, "razn_pct": 100.0 * (ma / mb - 1.0), "sum_d": float(d.sum()),
            "dm": r["dm"], "p_nw": r["p_two"], "p_proekt": C.p_project(d, h), "lag": r["lag"], "n_luchshe": int((q[f"loss_{a}"] < q[f"loss_{b}"]).sum())}


def metrics(W: pd.DataFrame, name: str) -> dict:
    """М17 ряда в окнах full, bez2022, 2019 и dev."""
    return {w: m17_of(W, name, w) for w in WINDOWS + ("dev",)}


def chain(W: pd.DataFrame, names: list, h: int) -> list:
    """Шаги цепочки names[0] → names[1] → …: по каждому соседнему шагу и окну — `evaluate` (a — следующий, b — предыдущий; шаг в % и DM на разности потерь)."""
    return [dict(evaluate(W, a, b, h, w), shag=f"{b}>{a}") for b, a in zip(names, names[1:]) for w in WINDOWS]


def by_year(W: pd.DataFrame, names: list) -> pd.DataFrame:
    """М17 года (среднее по бумагам года) по рядам names, 2017–2025: строки года; бумаг в году не 17 — nan."""
    rows = []
    for y in YEARS_FULL:
        S = W[W["date"].dt.year == y]
        q = per_ticker(S, [f"loss_{k}" for k in names]) if len(S) else None
        full17 = q is not None and len(q) == N_TICKERS
        rows.append({"god": y, "n_rows": len(S), **{k: float(q[f"loss_{k}"].mean()) if full17 else float("nan") for k in names}})
    return pd.DataFrame(rows)


def by_ticker(W: pd.DataFrame, a: str, b: str, windows=("full", "2019")) -> pd.DataFrame:
    """QLIKE бумаги в окнах: <окно>_a, <окно>_b, <окно>_pct (a против b, %)."""
    parts = []
    for w in windows:
        q = per_ticker(W[mask(W, w)], [f"loss_{a}", f"loss_{b}"]).rename(columns={f"loss_{a}": f"{w}_a", f"loss_{b}": f"{w}_b"})
        q[f"{w}_pct"] = 100.0 * (q[f"{w}_a"] / q[f"{w}_b"] - 1.0)
        parts.append(q)
    return pd.concat(parts, axis=1)


def holm3(ps: list) -> list:
    """Поправка Холма на три горизонта окна (`sravn_core.holm_family`); не конечный p — отказ."""
    return C.holm_family(ps)
