"""H22-61…63 (В18-STAC): классификация 211 внешних столбцов матрицы и правило преобразования — записаны до счёта (REGISTR.md), после просмотра не меняются.

Классы внешнего столбца (одно правило на класс):
  S — стационарный по природе (RV, индекс волатильности, доходность / ln-приращение, приращение макро, ряды от RV): остаётся как есть;
  L — уровень положительной величины (цена, значение индекса, курс, M2, CPI-индекс): u = ln x;
  R — уровень ставки или величины, способной быть ≤ 0 (ставки, доходности облигаций, безработица, PMI, WTI): u = x;
  D — производная уровня (lag1, ma5, ma22, vol22 от L / R ряда): собственного столбца не даёт — её информация в базовом уровне.
Каждый базовый уровень L / R даёт 4 стационарных столбца (все окна — назад от дня d по сессиям даты, включая d): u(t) − u(t−5), u(t) − u(t−22), u(t) − u(t−66),
u(t) − среднее u за последние 252 сессии (минимум 22 наблюдения). Сессии — различные даты панели dev; ряд внешнего столбца на дату один у всех бумаг (проверяется).
Ступени: H22-61 — 23 собственных + внешние по правилу; H22-62 — то же + чистота: 16 «заглядывающих» RVI / CNYRUB_TOM (кроме lag1) заменены значением на 1 сессию раньше,
eem (8) и m2_ru (4) исключены; H22-63 — только 23 собственных. «ID» — тождественная матрица 234 (известный ответ, не кандидат).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

STAGES = ("H22-61", "H22-62", "H22-63")
BS = tuple(range(0, 9))  # b = 0 — полный набор строк; b = 1…8 — возмущения по схеме H22-60 (`lgbm_h22bag.define.drop_rows`)
FEATS = ("d5", "d22", "d66", "dev252")
W_DIFF, W_DEV, MIN_DEV = (5, 22, 66), 252, 22
IDX = ("MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG")
IDX_SUF = ("lag1", "ret1", "ret5", "ret22", "ma5", "ma22", "vol22")
YH_LN, YH_LIN, YH_VOL = ("brent", "sp500", "gold", "dxy", "eem"), ("wti", "tbill_3m", "treasury_10y", "treasury_5y"), "vix"
YH_RET, YH_LEV = ("ret1", "ret5", "ret22"), ("lag1", "ma5", "ma22", "vol22")
MAC_LN, MAC_LIN = ("cpi_ru", "cpi_us", "m2_ru", "si_fut"), ("unemp_us", "pmi_ru", "key_rate_cbr", "fed_rate")
LEVEL_REASON = {"L": "уровень положительной величины (цена, индекс, курс, индекс цен): ln-вид", "R": "уровень ставки или величины, способной быть ≤ 0: линейный вид"}


def classify(name: str) -> tuple:
    """(класс S|L|R|D, базовый ряд, причина) внешнего столбца; неизвестное имя — ValueError."""
    for x in IDX:
        if name == f"rv_{x}":
            return "S", name, "RV индекса — стационарный ряд"
        if name == f"close_{x}":
            return ("S", name, "индекс волатильности (подразумеваемая): стационарен по природе, как RV") if x == "RVI" else ("L", name, LEVEL_REASON["L"])
        if name.startswith(f"idx_{x}_rv_annualized_") and name[len(f"idx_{x}_rv_annualized_"):] in IDX_SUF:
            return "S", name, "функция ряда RV индекса (lag1, приращение, средняя, вол-ть) — стационарна"
    for b in YH_LN + YH_LIN + (YH_VOL,):
        if name == b:
            return (("S", name, "индекс волатильности США: стационарен по природе, как RV") if b == YH_VOL else ("L", name, LEVEL_REASON["L"]) if b in YH_LN else ("R", name, LEVEL_REASON["R"]))
        if name.startswith(f"yahoo_{b}_"):
            suf = name[len(f"yahoo_{b}_"):]
            if suf in YH_RET:
                return "S", b, "доходность (ln-приращение) — стационарна"
            if b == YH_VOL and suf in YH_LEV:
                return "S", b, "функция ряда волатильности — стационарна"
            if suf in YH_LEV:
                return "D", b, "производная уровня (lag1 / средняя / разброс уровня): информация в базовом уровне"
    for m in MAC_LN + MAC_LIN:
        k = "L" if m in MAC_LN else "R"
        if name == m:
            return k, name, LEVEL_REASON[k]
        if name == f"{m}_lag1":
            return "D", m, "производная уровня (lag1): информация в базовом уровне"
        if name in (f"{m}_diff1", f"{m}_diff22"):
            return "S", m, "приращение уровня — стационарно"
    raise ValueError(f"столбец {name!r} не классифицирован")


def ext_cols() -> list:
    """211 внешних столбцов матрицы в порядке config.json."""
    return [c for c in data.feature_cols() if c not in data.OWN_FEATURES]


def flagged(c: str) -> bool:
    """16 столбцов аудита: значение дня d RVI / CNYRUB_TOM (кроме lag1) строится по барам дня, включая вечер (VERIFY_PRIZN, п. 2)."""
    return ("RVI" in c or "CNYRUB_TOM" in c) and not c.endswith("_lag1")


def excluded(c: str) -> bool:
    """H22-62: eem (8, пересчёт истории задним числом) и m2_ru (4, дата публикации неизвестна)."""
    return c == "eem" or c.startswith("yahoo_eem_") or c == "m2_ru" or c.startswith("m2_ru_")


def dup_of_lag1(c: str) -> bool:
    """rv_RVI / rv_CNYRUB_TOM на 1 сессию раньше — это уже имеющийся столбец idx_*_rv_annualized_lag1 (совпадение точное, проверено): второй раз не добавляется."""
    return c in ("rv_RVI", "rv_CNYRUB_TOM")


@dataclass(frozen=True)
class Out:
    name: str    # имя выходного столбца
    src: str     # исходный столбец матрицы (ряд даты)
    kind: str    # S | L | R | own
    shift: int   # сдвиг назад в сессиях до преобразования (0 или 1)
    feat: str    # raw | d5 | d22 | d66 | dev252


def plan(stage: str, cols: list) -> list:
    """Выходные столбцы ступени в порядке исходной матрицы; уровень заменяется своими 4 столбцами на месте, D — отброшен."""
    out = []
    for c in cols:
        if c in data.OWN_FEATURES:
            out.append(Out(c, c, "own", 0, "raw"))
            continue
        if stage == "ID":
            out.append(Out(c, c, "S", 0, "raw"))
            continue
        if stage == "H22-63" or (stage == "H22-62" and excluded(c)):
            continue
        kind = classify(c)[0]
        sh = 1 if stage == "H22-62" and flagged(c) else 0
        lab = c + ("__s1" if sh else "")
        if kind == "S" and not (sh and dup_of_lag1(c)):
            out.append(Out(lab, c, "S", sh, "raw"))
        elif kind in ("L", "R"):
            out += [Out(f"{lab}__{f}", c, kind, sh, f) for f in FEATS]
    return out


def level_feature(x: pd.Series, kind: str, feat: str) -> pd.Series:
    """Стационарный вид уровня x (индекс — отсортированные даты-сессии): только значения с позиций ≤ t (окна назад)."""
    u = np.log(x.where(x > 0)) if kind == "L" else x.astype(float)
    if feat == "dev252":
        return u - u.rolling(W_DEV, min_periods=MIN_DEV).mean()
    return u - u.shift(int(feat[1:]))


def derive(x: pd.Series, o: Out) -> pd.Series:
    """Ряд выходного столбца по ряду даты-источника."""
    x = x.shift(o.shift) if o.shift else x
    return x if o.feat == "raw" else level_feature(x, o.kind, o.feat)


def table() -> pd.DataFrame:
    """KLASSIFIKACIYA.csv: 211 строк — класс, база, выходные столбцы по ступеням, причина."""
    rows, cols = [], data.feature_cols()
    plans = {s: plan(s, cols) for s in STAGES}
    for c in ext_cols():
        kind, base, why = classify(c)
        r = {"признак": c, "класс": "стационарный" if kind == "S" else "уровень", "правило": kind, "база": base, "причина": why}
        for s in STAGES:
            r[s] = ";".join(o.name for o in plans[s] if o.src == c) or ("нет столбца (информация в базовом уровне)" if kind == "D" and s != "H22-63" else "исключён")
        pure = "заменён существующим столбцом idx_*_rv_annualized_lag1 (тот же ряд на 1 сессию раньше)" if dup_of_lag1(c) else "заменён значением на 1 сессию раньше"
        r["чистота_H22-62"] = "исключён (eem / m2_ru)" if excluded(c) else (pure if flagged(c) else "без изменений")
        rows.append(r)
    return pd.DataFrame(rows)
