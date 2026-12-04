"""Лист С (X-003): чистые расчёты таблиц по кадрам (date, ticker, rv, f) — без чтения файлов.

Одно определение метрик (Д7): QLIKE шкалы О, М17 и D1 — только функции проекта (`common.evalq`, `common.m17`), DM — `stat.core`, Холм — `common.stats`.
Среднее потерь зёрен (№ 221 а), а не первое зерно и не среднее прогнозов. Разница, % = 100·(М17 XGBoost / М17 базы − 1): отрицательная — XGBoost лучше.
Модуль импортирует только проект (абсолютные импорты): мутант теста — его копия во временном каталоге.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.common.m17_table import _own_L, _pair_L
from models_v2.gl3v.common.stats import holm
from models_v2.gl3v.stat import core

YEARS = tuple(range(2017, 2026))
STRICT_END = pd.Timestamp("2025-12-31")
WINDOWS = {"full": YEARS, "2022-2025": (2022, 2023, 2024, 2025), "2019": (2019,)}
M_HOLM = 6  # основная таблица: 2 спецификации × 3 горизонта


def own_L(frames: list) -> pd.DataFrame:
    """Потери ряда на его собственных строках: кадры зёрен -> среднее ПОТЕРЬ (a). Строки вне 2017–2025 отброшены."""
    return _own_L(core.clip_frames(frames))


def pair_L(fa: list, fb: list) -> pd.DataFrame:
    """Потери пары на общих строках (дата × бумага): a — XGBoost, b — база."""
    return _pair_L(core.clip_frames(fa), core.clip_frames(fb))


def attach_tp(L: pd.DataFrame, tp: pd.DataFrame, h: int | None = None) -> pd.DataFrame:
    """Дата цели t⁺ строки (из панели). Строка, которой нет в панели, — отказ. Пустое t⁺ (панель обрезана по 31.12.2025 при чтении, t⁺ позже) допустимо только при заданном h
    и только у последних h строк каждой бумаги панели; такие строки остаются с NaT и выпадают из строгого full (`strict`)."""
    out = L.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", indicator=True)
    if (out["_merge"] != "both").any():
        raise ValueError(f"строки без записи в панели t⁺: {int((out['_merge'] != 'both').sum())}")
    out = out.drop(columns="_merge")
    n_nat = tp.groupby("ticker")["tp"].apply(lambda s: int(s.isna().sum()))
    if out["tp"].isna().any() and (h is None or (n_nat > h).any()):
        raise ValueError(f"t⁺ не найдено у {int(out['tp'].isna().sum())} строк (допустимо только последние h строк бумаги, h задан: {h})")
    return out


def strict(L: pd.DataFrame) -> pd.DataFrame:
    """Строгое full: дата ЦЕЛИ t⁺ ≤ 31.12.2025 (без 85 пар с целью в 2026)."""
    return L[L["tp"] <= STRICT_END]


def year_table(L: pd.DataFrame, col: str = "a") -> pd.DataFrame:
    """По годам 2017–2025: число строк, годовое значение пулом (слагаемое D1) и М17 года (среднее по 17 бумагам)."""
    pool = evalq.by_year(L, [col])[col]
    yr, cnt = m17.m17_by_year(L, [col], YEARS)
    n = L.groupby("year").size()
    return pd.DataFrame([{"year": y, "n_rows": int(n[y]), "n_tickers": int(cnt[y]), "pool": float(pool[y]), "m17_year": float(yr.loc[y, col])}
                         for y in YEARS if y in n.index])


def totals(L: pd.DataFrame, years=YEARS, col: str = "a") -> dict:
    """Итог окна: число строк, D1 (среднее годовых значений пулом), М17 (среднее по бумагам от средней потери бумаги)."""
    return {"n_rows": int(L["year"].isin(list(years)).sum()), "D1": float(evalq.d1(L, [col], years)[col]),
            "M17": float(m17.m17(m17.per_ticker(L, [col], years))[col])}


def ticker_table(L: pd.DataFrame, years=YEARS, col: str = "a") -> pd.DataFrame:
    """По бумагам: число строк и средняя потеря бумаги за окно (слагаемое М17)."""
    sub = L[L["year"].isin(list(years))]
    return pd.DataFrame({"n_rows": sub.groupby("ticker").size(), "q": m17.per_ticker(L, [col], years)[col]})


def dev_pct(x: float, target: float) -> float:
    """Отклонение от цели, %: 100·(x/цель − 1); положительное — выше (хуже) цели."""
    return 100.0 * (x / target - 1.0)


def rel_pct(m_x: float, m_base: float) -> float:
    """Разница, % = 100·(М17 XGBoost / М17 базы − 1); отрицательная — XGBoost лучше (база — знаменатель)."""
    return 100.0 * (m_x / m_base - 1.0)


def word(rel: float) -> str:
    """Слово по знаку разницы: < 0 — «лучше», > 0 — «хуже», 0 — «равно»."""
    return "лучше" if rel < 0 else ("хуже" if rel > 0 else "равно")


def p_rev(p1: float) -> float:
    """Односторонний p обратной гипотезы (базa лучше XGBoost): 1 − p1."""
    return 1.0 - p1


def p_two(p1: float) -> float:
    """Двусторонний p: 2·min(p1, 1 − p1)."""
    return min(1.0, 2.0 * min(p1, 1.0 - p1))


def dm_row(L: pd.DataFrame, h: int, years) -> dict:
    """DM проекта `stat.core.dm_m17` на окне `years` таблицы пары: статистика, p трёх видов, М17 обеих, разница %, число строк и дат."""
    Lw = L[L["year"].isin(list(years))].reset_index(drop=True)
    r = core.dm_m17([], [], h, "full", L=Lw)
    ok = not r["degenerate"]
    p1 = float(r["p1"]) if ok else float("nan")
    return {"n_rows": r["n_rows"], "T": r["T"], "lag": r["lag"], "m17_x": r["m17_a"], "m17_base": r["m17_b"],
            "rel_pct": rel_pct(r["m17_a"], r["m17_b"]), "dm": r["dm"], "dm_hln": r["dm_hln"],
            "p_one": p1, "p_rev": p_rev(p1) if ok else p1, "p_two": p_two(p1) if ok else p1}


def holm_main(p_one: list) -> list:
    """Холм по основным строкам (m = 6 всех гипотез семейства): строки без ряда в `p_one` — None, считаются p = 1 (проектное `m > len(p)`)."""
    got = [(i, p) for i, p in enumerate(p_one) if p is not None and np.isfinite(p)]
    adj = holm(np.array([p for _, p in got]), M_HOLM) if got else []
    out = [None] * len(p_one)
    for (i, _), a in zip(got, adj):
        out[i] = float(a)
    return out


def y_check(fa: list, fb: list) -> dict:
    """Цель на общих строках: доля точных совпадений, доля совпадений rtol 1e-9, максимум абсолютного и относительного расхождения (по всем кадрам пары)."""
    a, n_eq, n_close, n, mabs, mrel, n0 = fa[0], 0, 0, 0, 0.0, 0.0, None
    for b in fb:
        m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"))
        d = (m["rv_a"] - m["rv_b"]).abs()
        n0 = len(m) if n0 is None else min(n0, len(m))
        n += len(m)
        n_eq += int((d == 0).sum())
        n_close += int(np.isclose(m["rv_a"], m["rv_b"], rtol=1e-9, atol=0).sum())
        if len(m):
            mabs, mrel = max(mabs, float(d.max())), max(mrel, float((d / m["rv_b"].abs()).max()))
    return {"n_common": n0 or 0, "share_equal": n_eq / n if n else float("nan"), "share_close": n_close / n if n else float("nan"),
            "max_abs": mabs, "max_rel": mrel}
