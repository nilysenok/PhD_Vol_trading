"""Р7-K9, K9-1: ступени и контроли цикла 9 (формулы карточек `C9_CARD_h{1,5,22}.md`, разд. 3), чистые функции на ln-рядах кадра. Ничего не пишет, реестра нет.

h1: HG1 = ln HH½ + (ū_c(D) − ū(D)) — календарный класс t⁺ (1 / 3 / иначе дня), PIT помесячно по закрытым парам t⁺ < начала месяца D (панель 17 бумаг, среднее ln, класс < 150 пар — 0,
до 252 закрытых дат — 0); контроль HG1p — класс сдвинут на 252 сессии бумаги без переноса (первые 252 — класс 0).
h5: F5c = ⅔ ln P5½ + ⅓ ln HH½(d) (HH½ — гибрид h1 C8 той же даты d); F5cp — ln HH½ сдвинут на 252 (первые 252 — ln P5½); F5cL — «тот же уровень»: ln P5½ + ⅓ m̄, m̄ — среднее
ln(HH½/P5½) по 252 прошлым строкам бумаги (строки < d, минимум 60, иначе 0), y не используется; абляции A1 = ⅔ ln P5½ + ⅓ ln P₁ (каскад без M10), A2 = ln P5½ + ⅓(ln HH½ − ln P₁) (только M10-поправка).
h22: HS22 = ⅔ ln M22 + ⅓ ln P5½(d); HS22p — P5½ сдвинут на 252 (первые 252 — M22); HS22L — ln M22 + ⅓ m̄, m̄ — среднее ln(P5½/M22) по 252 прошлым строкам.
Состояние σ (F5cs): PIT-терциль σ бумаги, `pit_state_sigma`. Сдвиг везде — по строкам бумаги в порядке даты, без переноса (не `np.roll`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SHIFT, KAPPA = 252, 1.0 / 3.0
MIN_CLASS, MIN_DATES, LEV_MIN = 150, 252, 60


def qlike(y, lnf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def m17_of(tk, y, lnf) -> float:
    """М17: равновзвешенное среднее по бумагам средней QLIKE бумаги (как `common.m17`; здесь — быстрая версия для проверок)."""
    q = qlike(y, lnf)
    return float((np.bincount(tk, q) / np.bincount(tk)).mean())


def order_of(tk, d) -> list:
    """Индексы строк каждой бумаги в порядке даты."""
    tk, d = np.asarray(tk), np.asarray(d, "datetime64[ns]")
    out = []
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        if len(np.unique(d[i])) != len(i):
            raise ValueError(f"у бумаги {t} повторяются даты")
        out.append(i)
    return out


def shifted(x, tk, d, k: int = SHIFT, fill=0.0) -> np.ndarray:
    """Значение строки i — значение той же бумаги k сессий раньше; первые k сессий бумаги — `fill` (число или массив). Без переноса с конца ряда (не `np.roll`)."""
    x = np.asarray(x, float)
    out = np.array(np.broadcast_to(np.asarray(fill, float), x.shape))
    for i in order_of(tk, d):
        if len(i) > k:
            out[i[k:]] = x[i[:-k]]
    return out


def lev_mean(diff, tk, d, win: int = SHIFT, min_periods: int = LEV_MIN) -> np.ndarray:
    """m̄: среднее `diff` по `win` прошлым строкам бумаги (строки строго раньше d), не меньше `min_periods`, иначе 0. y не используется."""
    diff = np.asarray(diff, float)
    out = np.zeros(len(diff))
    for i in order_of(tk, d):
        v = pd.Series(diff[i]).shift(1).rolling(win, min_periods=min_periods).mean().fillna(0.0).to_numpy()
        out[i] = v
    return out


def pit_state_sigma(tk, d, tp, y, min_hist: int = 250, win: int = 22) -> tuple:
    """PIT-состояние σ: rv_m строки d — среднее y пар с t⁺ ≤ d из `win` последних (не меньше win/2); терциль ln rv_m по собственным прошлым датам бумаги (< d), не меньше
    `min_hist` дат; иначе 1 (средний). -> (состояние 0/1/2, ln rv_m)."""
    y, tpa, da = np.asarray(y, float), np.asarray(tp, "datetime64[ns]"), np.asarray(d, "datetime64[ns]")
    st, lrv = np.ones(len(y), int), np.full(len(y), np.nan)
    for i in order_of(tk, d):
        tps_all, ys_all, di = tpa[i], y[i], da[i]
        o = np.argsort(tps_all, kind="stable")
        tps, ys = tps_all[o], ys_all[o]
        cs = np.concatenate([[0.0], np.cumsum(ys)])
        hi = np.searchsorted(tps, di, side="right")
        lo = np.maximum(hi - win, 0)
        cnt = hi - lo
        lv = np.log(np.where(cnt >= win // 2, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan))
        lrv[i] = lv
        for j in range(min_hist, len(i)):
            past = lv[:j]
            past = past[~np.isnan(past)]
            if len(past) >= min_hist and not np.isnan(lv[j]):
                q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
                st[i[j]] = 0 if lv[j] <= q1 else (2 if lv[j] > q2 else 1)
    return st, lrv


def class_level(tk, d, tp, y, lnf, cls, min_dates: int = MIN_DATES, min_n: int = MIN_CLASS) -> tuple:
    """Уровень по классу, PIT помесячно: для месяца D пул — пары с t⁺ < начала D (панель); ū_c — среднее u = ln(y/F) пула класса c (класс < min_n пар — общий ū),
    ū — среднее u пула. До min_dates закрытых дат — 0. -> (ū_c по строкам, ū по строкам)."""
    tpa, da = np.asarray(tp, "datetime64[ns]"), np.asarray(d, "datetime64[ns]")
    per = da.astype("datetime64[M]")
    u = np.log(np.asarray(y, float)) - np.asarray(lnf, float)
    cls = np.asarray(cls)
    lcs, lca = np.zeros(len(u)), np.zeros(len(u))
    for P in np.unique(per):
        rows = per == P
        pool = tpa < P.astype("datetime64[ns]")
        if len(np.unique(tpa[pool])) < min_dates:
            continue
        ca = float(u[pool].mean())
        lca[rows] = ca
        for s in np.unique(cls):
            m = pool & (cls == s)
            lcs[rows & (cls == s)] = float(u[m].mean()) if m.sum() >= min_n else ca
    return lcs, lca


def hg1(fr: dict, cls=None) -> np.ndarray:
    """h1: ln F = ln HH½ + (ū_c − ū) по классу `cls` (по умолчанию — календарный класс кадра)."""
    lcs, lca = class_level(fr["tk"], fr["d"], fr["tp"], fr["y"], fr["b0"], fr["cls"] if cls is None else cls)
    return fr["b0"] + lcs - lca


def hg1p(fr: dict) -> np.ndarray:
    """Контроль h1: класс сдвинут на 252 сессии бумаги без переноса (распределение классов сохранено, привязка к календарю снята; первые 252 — класс 0)."""
    return hg1(fr, shifted(fr["cls"], fr["tk"], fr["d"], fill=0.0).astype(int))


def f5c(p5, hh) -> np.ndarray:
    return (2.0 * np.asarray(p5, float) + np.asarray(hh, float)) / 3.0


def f5cp(fr: dict, hh=None) -> np.ndarray:
    hh = fr["hh"] if hh is None else hh
    return f5c(fr["b0"], shifted(hh, fr["tk"], fr["d"], fill=fr["b0"]))


def f5cl(fr: dict, hh=None) -> np.ndarray:
    hh = fr["hh"] if hh is None else hh
    return fr["b0"] + KAPPA * lev_mean(np.asarray(hh) - fr["b0"], fr["tk"], fr["d"])


def a1(fr: dict) -> np.ndarray:
    return f5c(fr["b0"], fr["p1"])


def a2(fr: dict) -> np.ndarray:
    return fr["b0"] + KAPPA * (fr["hh"] - fr["p1"])


def hs22(fr: dict, p5=None) -> np.ndarray:
    p5 = fr["p5"] if p5 is None else p5
    return (2.0 * fr["b0"] + np.asarray(p5, float)) / 3.0


def hs22p(fr: dict, p5=None) -> np.ndarray:
    p5 = fr["p5"] if p5 is None else p5
    return (2.0 * fr["b0"] + shifted(p5, fr["tk"], fr["d"], fill=fr["b0"])) / 3.0


def hs22l(fr: dict, p5=None) -> np.ndarray:
    p5 = fr["p5"] if p5 is None else p5
    return fr["b0"] + KAPPA * lev_mean(np.asarray(p5) - fr["b0"], fr["tk"], fr["d"])


def ladder_series(fr: dict) -> dict:
    """Все ступени, контроли и абляции без параметров горизонта кадра: имя -> ln F. F5cs (процедура R) — `proc.py`."""
    h = fr["h"]
    if h == 1:
        return {"HG1": hg1(fr), "HG1p": hg1p(fr)}
    if h == 5:
        return {"F5c": f5c(fr["b0"], fr["hh"]), "F5cp": f5cp(fr), "F5cL": f5cl(fr), "A1": a1(fr), "A2": a2(fr)}
    return {"HS22": hs22(fr), "HS22p": hs22p(fr), "HS22L": hs22l(fr)}


EXPECT = {  # просмотр ARH9 (`T4/C9/diag/d4_cal.py`, `d5_cascade.py`, `d6_extra.py`): М17 dev, 5 знаков
    (1, "HG1"): 0.26803, (5, "F5c"): 0.36094, (5, "A1"): 0.36278, (5, "F5cL"): 0.36384, (22, "HS22"): 0.49577, (22, "HS22L"): 0.50252,
}


def check() -> int:
    from models_v2.gl3v.t4c9 import kadr9 as I
    bad = 0
    for h in I.HS:
        fr = I.frame_dev(h)
        ser = ladder_series(fr)
        for nm, v in ser.items():
            m = m17_of(fr["tk"], fr["y"], v)
            exp = EXPECT.get((h, nm))
            ok = exp is None or abs(round(m, 5) - exp) < 1.5e-5
            bad += not ok
            print(f"h{h} {nm}: М17 dev {m:.5f}" + ("" if exp is None else f" (ARH9 {exp:.5f}) " + ("совпало" if ok else "РАСХОЖДЕНИЕ")))
        if h == 5:
            ident = np.abs(ser["F5c"] - (ser["A1"] + ser["A2"] - fr["b0"])).max()
            print(f"тождество F5c = A1 + A2 − P5½: max |разность| {ident:.2e}")
            bad += ident > 1e-12
    print("OK" if not bad else f"расхождений: {bad}")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(check())
