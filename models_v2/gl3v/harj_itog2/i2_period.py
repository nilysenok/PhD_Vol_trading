"""HARJ-ITOG2: два периода рядом (блок 7 п. 2, блок 8; толкования дирижёра 06.12.2026). «До 2025» — даты прогноза 2017–2025 (на них заданы цели); «до 03.02.2026» — те же строки плюс прогнозы 2026 года с датой цели не позже 03.02.2026
(якорь 2026 по правилу `harj_gl3/g3_god2026.py`). «Среднее по бумагам» — М17 (среднее по 17 бумагам среднего QLIKE бумаги по всем строкам периода). «Среднее по годам» — среднее девяти годовых М17 2017–2025; неполный 2026 год в него не входит
и идёт отдельной строкой «янв–фев 2026». Год — по дате прогноза. Доля замен — замены / все строки ряда (включая rv ≤ 0). Чтение Б (чат XGBoost): без строк с датой цели позже 31.12.2025.
Модуль не знает версии: на входе кадры рядов (`date, ticker, rv, f, tp, repl`; `f_nof` — если есть, для «без замен»)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17 as P17
from models_v2.gl3v.harj_pod import pd_metr as PM

from . import i2_metr as M, i2_spec as S

LAST = pd.Timestamp("2026-02-03")  # последняя дата основной панели; с 02.03.2026 — отложенная выборка
CUT = pd.Timestamp("2025-12-31")
Y26 = 2026
YEARS_B = S.YEARS + (Y26,)
PER_A, PER_B, PER_26 = "до 2025", "до 03.02.2026", "янв–фев 2026"
PLANKI = ((0, 2.0), (1, 1.5), (2, 1.0))  # планки блока 8: D ≤ 2 / 1,5 / 1 % по шести числам
H = S.HORIZONS


class PeriodError(Exception):
    """Нарушена граница периода: дата позже 03.02.2026 или в рядах 2026 есть год не 2026."""


def prep(fr: pd.DataFrame) -> pd.DataFrame:
    d = fr.copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d


def rows26(fr: pd.DataFrame) -> pd.DataFrame:
    """Ряд якоря 2026: дата прогноза — 2026 год, дата цели не позже 03.02.2026 (строки с более поздней целью в период не входят)."""
    d = prep(fr)
    if len(d) and (d["date"].max() > LAST or not (d["date"].dt.year == Y26).all()):
        raise PeriodError("в рядах 2026 есть дата прогноза не 2026 года или позже 03.02.2026")
    return d[d["tp"] <= LAST].reset_index(drop=True)


def frame_b(full: pd.DataFrame, y26: pd.DataFrame) -> pd.DataFrame:
    """Строки периода до 03.02.2026: full (2017–2025) и якорь 2026; нужны общие столбцы; год — по дате прогноза."""
    a, b = prep(full), rows26(y26)
    cols = [c for c in a.columns if c in b.columns]
    d = pd.concat([a[cols], b[cols]], ignore_index=True)
    if d["tp"].max() > LAST:
        raise PeriodError("дата цели позже 03.02.2026 в периоде")
    return d


def year_m17(fb: pd.DataFrame) -> pd.Series:
    """М17 года (по бумагам) для 2017–2026; год по дате прогноза."""
    L = M.loss_table(fb, years=YEARS_B)
    return P17.m17_by_year(L, ["a"], list(YEARS_B))[0]["a"]


def mean9(ys: pd.Series) -> float:
    """Среднее девяти годовых 2017–2025; 2026 в среднее не входит."""
    s = ys.reindex(list(S.YEARS))
    if len(s) != 9 or s.isna().any():
        raise ValueError("в среднем по годам не девять лет")
    return float(s.mean())


def m17_or_nan(fr: pd.DataFrame, years, col: str = "f") -> float:
    d = fr.assign(f=fr[col]) if col != "f" else fr
    try:
        return M.m17(d, years=list(years))
    except (P17.M17Refusal, ValueError, KeyError):
        return float("nan")


def six(Zf: dict, Zt: dict, Z26: dict) -> dict:
    """{'A': (full, test), 'B': (full, test), 'god': (full, test), 'ЧБ': (full, test)}: по горизонтам. A — до 2025; B — до 03.02.2026; god — среднее по годам (девять лет; у теста один год — само число);
    ЧБ — чтение Б (без целей позже 31.12.2025; от периода не зависит). Тест 2019 — отдельный прогон, от периода не зависит."""
    t = {h: M.m17(Zt[h], years=[S.TEST_YEAR]) for h in H}
    fa, fb, fg, fc = {}, {}, {}, {}
    for h in H:
        d = prep(Zf[h])
        fa[h] = M.m17(d, years=S.YEARS)
        b = frame_b(d, Z26[h])
        fb[h], fg[h] = M.m17(b, years=YEARS_B), mean9(year_m17(b))
        fc[h] = M.m17(d[d["tp"] <= CUT], years=S.YEARS)
    return {"A": (fa, t), "B": (fb, t), "god": (fg, t), "ЧБ": (fc, t)}


def plank(d: float):
    """Наивысшая держащаяся планка блока 8 (2 — самая строгая) или None; граница включается (допуск движка)."""
    ok = [n for n, lim in PLANKI if d <= lim + PM.EPS_BAND]
    return max(ok) if ok else None


def chisla_table(Zf: dict, Zt: dict, Z26: dict) -> pd.DataFrame:
    """Шесть чисел: цель; чтения А (до 2025, до 03.02.2026, среднее по годам) и Б; отклонения, %. D и планки — в `d_table`."""
    s = six(Zf, Zt, Z26)
    dev = {k: S.deviations(*v) for k, v in s.items()}
    rows = []
    for kind, key, goal in (("full", "F", S.FULL_GOAL), ("тест 2019", "T", S.TEST_GOAL)):
        for h in H:
            i = 0 if key == "F" else 1
            r = {"h": h, "число": kind, "цель": goal[h]}
            for tag, name in (("A", "до_2025"), ("B", "до_03.02.2026"), ("god", "среднее_по_годам_9"), ("ЧБ", "чтение_Б")):
                r[name] = s[tag][i][h]
                r[f"откл_{name}_%"] = dev[tag][(key, h)]
            rows.append(r)
    return pd.DataFrame(rows)


def d_table(Zf: dict, Zt: dict, Z26: dict) -> pd.DataFrame:
    """D (наибольшее по модулю из шести отклонений) и планка блока 8 по чтениям и периодам."""
    s = six(Zf, Zt, Z26)
    names = {"A": "чтение А, до 2025", "B": "чтение А, до 03.02.2026", "god": "среднее по годам (9 лет)", "ЧБ": "чтение Б (оба периода)"}
    rows = []
    for k, name in names.items():
        d = S.dist(*s[k])
        p = plank(d)
        rows.append({"чтение_период": name, "D_%": d, "планка": "нет" if p is None else p, "планка_0_держится": d <= 2.0 + PM.EPS_BAND})
    return pd.DataFrame(rows)


def tickers_table(Zf: dict, Z26: dict, Zd: dict = None) -> pd.DataFrame:
    """17 бумаг × горизонты: QLIKE бумаги до 2025, среднее по годам (девять лет), до 03.02.2026, янв–фев 2026 (и dev, если ряды заданы). Внизу — среднее по 17."""
    rows = []
    for h in H:
        d = prep(Zf[h])
        b = frame_b(d, Z26[h])
        qa, qb = M.per_ticker(d, years=S.YEARS), M.per_ticker(b, years=YEARS_B)
        L = M.loss_table(d, years=S.YEARS)
        qg = L.groupby(["ticker", "year"])["a"].mean().unstack().mean(axis=1)
        q26 = M.loss_table(rows26(Z26[h]), years=[Y26]).groupby("ticker")["a"].mean()
        qd = M.per_ticker(Zd[h], "dev") if Zd else None
        for t in list(qa.index) + ["М17"]:
            f = (lambda s, t=t: float(s.mean()) if t == "М17" else float(s.get(t, np.nan)))  # noqa: E731
            rows.append({"h": h, "бумага": t, "dev": f(qd) if qd is not None else np.nan, "до_2025": f(qa), "среднее_по_годам_9": f(qg), "до_03.02.2026": f(qb), "янв–фев_2026": f(q26)})
    return pd.DataFrame(rows)


def years_table(Zf: dict, Z26: dict) -> pd.DataFrame:
    """По годам 2017–2025 и 2026 (янв–фев): М17 года, пул строк года, строк, дат прогноза, замен и их доля (замены / все строки, включая rv ≤ 0); итоги: до 2025, среднее по годам, до 03.02.2026."""
    rows = []
    for h in H:
        d = prep(Zf[h])
        b = frame_b(d, Z26[h])
        ym, yr = year_m17(b), b["date"].dt.year
        L = M.loss_table(b, years=YEARS_B)
        pool = L.groupby("year")["a"].mean()
        for y in YEARS_B:
            g = b[yr == y]
            rows.append(_yrow(h, str(y) if y < Y26 else PER_26, ym.get(y, np.nan), float(pool.get(y, np.nan)), g))
        rows.append(_yrow(h, "до 2025 (М17)", M.m17(d, years=S.YEARS), float(M.loss_table(d, years=S.YEARS)["a"].mean()), d))
        rows.append(_yrow(h, "среднее по годам (9)", mean9(ym), float(pool.reindex(list(S.YEARS)).mean()), d))
        rows.append(_yrow(h, "до 03.02.2026 (М17)", M.m17(b, years=YEARS_B), float(L["a"].mean()), b))
    return pd.DataFrame(rows)


def _yrow(h: int, label: str, m17v: float, pool: float, g: pd.DataFrame) -> dict:
    n, z = int(len(g)), int(g["repl"].sum())
    return {"h": h, "строка": label, "М17": m17v, "пул_строк": pool, "дат": int(g["date"].nunique()), "строк": n, "замен": z, "доля_замен_%": 100.0 * z / n if n else float("nan")}


def filter_table(Zf: dict, Z26: dict) -> pd.DataFrame:
    """Фильтр в трёх периодах (до 2025, янв–фев 2026, до 03.02.2026): прогнозов, замен, доля, строк rv ≤ 0, М17 с фильтром и без замен (вариант А; пусто, если в рядах нет `f_nof`)."""
    rows = []
    for h in H:
        d = prep(Zf[h])
        z = rows26(Z26[h])
        b = frame_b(d, Z26[h])
        for name, fr, ys in ((PER_A, d, S.YEARS), (PER_26, z, (Y26,)), (PER_B, b, YEARS_B)):
            n, k = int(len(fr)), int(fr["repl"].sum())
            nof = m17_or_nan(fr, ys, "f_nof") if "f_nof" in fr.columns else float("nan")
            rows.append({"h": h, "период": name, "прогнозов": n, "замен": k, "доля_замен_%": 100.0 * k / n if n else float("nan"), "строк_rv_не_больше_0": int((fr["rv"] <= 0).sum()),
                         "М17_с_фильтром": m17_or_nan(fr, ys), "М17_без_замен_А": nof})
    return pd.DataFrame(rows)
