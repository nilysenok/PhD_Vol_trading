"""Р11-K1P: потолок идеального знания дивидендного гэпа (толкование (137) п. 3, Ж-325). Верхняя граница, не результат; в выпуск не входит; реестра нет (оракул ничего не выбирает).

Оракул: на дате гэпа t⁺ (первый торговый день после last_cum) известен фактический g = ln(1 − D/P), D — сумма выплат бумаги на эту дату (календарь репозитория: годные строки свода `godna_korr` = 1,
**все** события — без строгого набора Д8 и без отсева PIT по дате рекомендации или утверждения; DPS VTBR приведён к единицам цен), P — закрытие основной сессии предыдущей сессии **своей бумаги** (накануне гэпа).
Прогноз F = F⁰ + g² на строке, где t⁺ = дата гэпа.
↺ Шкала О: цель h5/h22 — RV одного дня t + h (`common.data.pairs`, y{h}), а не среднее окна; поэтому «Σ g² в окне цели [d+1, d+h]» сводится к g² единственного дня t⁺ = d + h; гэпы на днях d+1…d+h−1 цель не затрагивают.
Прочее — как в `t4k1`: слой в уровнях (`layer.apply`), события и календарь — `t4k1.events`, `t4k1.inp`. Здесь нет чтения файлов, кроме вызовов входов `inp`/`events` из `rep`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4k1 import ctl as C, events as E, layer as L

EPOCH = pd.Timestamp("1900-01-01")        # «известно всегда»: отсева по дате рекомендации нет


def all_events(path=E.EV.SVOD, read_end: pd.Timestamp = E.READ_END, corp=E.CORP) -> pd.DataFrame:
    """Все годные события свода (godna_korr = 1, DPS > 0, реестр < read_end), в том числе без даты рекомендации; единицы приведены; дата доступности = EPOCH."""
    s = pd.read_csv(path, parse_dates=["record_date", "announce_pit"])
    s = s[(s["record_date"] < read_end) & (s["godna_korr"].astype(int) == 1) & (s["dps_rub"] > 0)]
    ev = s.rename(columns={"dps_rub": "dps"})[E.COLS].reset_index(drop=True)
    return E.fix_units(ev, E.split_factors(corp)).assign(announce_pit=EPOCH)


def prev_close(ev: pd.DataFrame, cal_t: dict, close: pd.DataFrame) -> pd.DataFrame:
    """Событие + закрытие предыдущей сессии своей бумаги перед датой гэпа (`p`); нет сессии или закрытия — NaN."""
    ix = close.set_index(["ticker", "date"])["close"]
    p = []
    for r in ev.itertuples(index=False):
        c = cal_t[r.ticker]
        j = int(np.searchsorted(c, np.datetime64(r.gap), side="left")) - 1
        p.append(float(ix.get((r.ticker, pd.Timestamp(c[j])), np.nan)) if j >= 0 else np.nan)
    return ev.assign(p=p)


def g2_by_day(ev: pd.DataFrame) -> pd.DataFrame:
    """(ticker, gap) -> g² = ln(1 − ΣDPS/P)²; события одной бумаги на один день суммируются; нет цены или D ≥ P — g² = 0."""
    s = ev.groupby(["ticker", "gap"], as_index=False).agg(dps=("dps", "sum"), p=("p", "first"))
    x = s["dps"].to_numpy(float) / s["p"].to_numpy(float)
    ok = np.isfinite(x) & (x < 1.0)
    return s.assign(g2=np.where(ok, np.log1p(-np.where(ok, x, 0.0)) ** 2, 0.0))[["ticker", "gap", "g2"]]


def oracle_g2(fr: pd.DataFrame, ev_p: pd.DataFrame, shift: int = 0, cal: np.ndarray | None = None) -> np.ndarray:
    """g² оракула по строкам (ticker, tp). `shift` ≠ 0 — мутант «g со сдвигом дня»: g остаётся, но кладётся на сессию общего календаря `cal` со сдвигом shift."""
    g = ev_p
    if shift:
        g = C.shift_gap(ev_p, cal, shift)
    t = g2_by_day(g)
    m = fr[["ticker", "tp"]].reset_index(drop=True).assign(i=np.arange(len(fr))).merge(t, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    out = np.zeros(len(fr))
    out[m["i"].to_numpy(int)] = m["g2"].to_numpy(float)
    return out


def qlike_row(y, lf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lf, float))
    return r - np.log(r) - 1.0


def m17_q(ticker, year, q, years) -> float:
    """М17 по потерям строк: среднее по бумагам средних потерь строк лет `years` (год — по дате строки)."""
    d = pd.DataFrame({"t": np.asarray(ticker), "y": np.asarray(year), "q": np.asarray(q, float)})
    return float(d[d["y"].isin(list(years))].groupby("t")["q"].mean().mean())


def delta_pct(m_base: float, m_new: float) -> float:
    """Плюс — новый лучше базы."""
    return 100.0 * (m_base - m_new) / m_base


def layered(lb0, g2) -> np.ndarray:
    return L.apply(lb0, g2)


def contributions(ticker, q0, q1, years_mask) -> np.ndarray:
    """Вклад строки в разность М17: (q0 − q1) / (число строк бумаги в окне × число бумаг); вне окна 0. Сумма вкладов = М17(q0) − М17(q1)."""
    d = pd.DataFrame({"t": np.asarray(ticker), "m": np.asarray(years_mask, bool)})
    n = d[d["m"]].groupby("t")["m"].size()
    k = d["t"].map(n).fillna(1).to_numpy(float)
    return np.where(d["m"], (np.asarray(q0, float) - np.asarray(q1, float)) / (k * len(n)), 0.0)
