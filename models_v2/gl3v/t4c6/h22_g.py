"""Р5-C6H22: расчёты Г карточки `C6_CARD_h22.md` до регистрации — только свойства входов dev (дата и t⁺ < 2022), QLIKE кандидатов не считается.

  python3 -W ignore -m models_v2.gl3v.t4c6.h22_g      (печатает; неизвестный флаг — отказ)

Р-Г5: даты тревог SB 2014-06…2021-12 (PIT), строки dev с b = 1, закрытые пары с b = 1 до 2017-01-01; условие ≥ 500 строк.
ZY: закрытых наблюдений каждой бумаги к первой дате dev (≥ 500); строки кадра без Ȳ; сверка истории RV с рядом H на общих датах.
Свойства входов: смещение ln F⁰ относительно ln Ȳ по годам (вход, не потеря); доля строк с b = 1 по годам.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c4 import frame as FR4
from models_v2.gl3v.t4c5 import px
from models_v2.gl3v.t4c6 import h22_lvl as L, h22_sb as SB

DEV0 = pd.Timestamp("2017-01-01")
H = 22


def load_hist(tickers: list) -> pd.DataFrame:
    """RV «с разрывом» по барам M10 (px, чтение < 2022): (ticker, t, y), y > 0."""
    out = []
    for t in tickers:
        v = px.rv_variants(px.bars_all(t, "dev"))["with_gap"]
        v = v[v > 0]
        out.append(pd.DataFrame({"ticker": t, "t": v.index, "y": v.to_numpy(float)}))
    return pd.concat(out, ignore_index=True)


def hist_vs_series(fr, hist: pd.DataFrame) -> float:
    """Доля общих (бумага, дата) с совпадением истории и ряда H в 1e-9 (до пересечения — только справка)."""
    j = fr.drop_duplicates(["ticker", "tp"]).rename(columns={"tp": "t"}).merge(hist, on=["ticker", "t"], suffixes=("", "_h"))
    return float(((j["y_h"] / j["y"] - 1).abs() <= 1e-9).mean()) if len(j) else float("nan")


def pairs_before(obs: pd.DataFrame, al: pd.Series, cut: pd.Timestamp) -> int:
    """Закрытые пары (d, t⁺ = d + 22 наблюдения бумаги) с t⁺ < cut и b_d = 1."""
    n = 0
    for _, g in obs.groupby("ticker"):
        t = g["t"].to_numpy("datetime64[ns]")
        d, tp = t[:-H], t[H:]
        n += int(SB.signal(d[tp < np.datetime64(cut)], al).sum())
    return n


def compute() -> dict:
    fr = FR4.base_frame(22, "dev")
    tk = sorted(fr["ticker"].unique())
    hist = load_hist(tk)
    obs = L.rv_obs(fr, hist)
    m = SB.mkt_level(obs)
    u = SB.std_u(m.to_numpy(float))
    al = SB.alarms(m)
    d = fr["date"].to_numpy("datetime64[ns]")
    b = SB.signal(d, al)
    yr = fr["date"].dt.year.to_numpy()
    own = L.level_own(fr, obs)
    lf = fr["ll"].to_numpy(float)
    first = fr.groupby("ticker")["date"].min()
    n_cl = {t: int((obs[obs["ticker"] == t]["t"] <= first[t]).sum()) for t in tk}
    ok = np.isfinite(own)
    return dict(
        n_rows=len(fr), n_tickers=len(tk), hist_match=hist_vs_series(fr, hist), n_sessions=len(m), first_u=str(m.index[np.isfinite(u)][0].date()),
        alarm_dates=[str(x.date()) for x in al.index[al.to_numpy()]], rows_b1=int(b.sum()), cond=SB.condition(b), pairs_b1_pre2017=pairs_before(obs, al, DEV0),
        closed_at_dev0=n_cl, rows_no_level=int((~ok).sum()), rows_b1_year={int(k): int(v) for k, v in pd.Series(b).groupby(yr).sum().items()},
        bias_year={int(k): float(v) for k, v in pd.Series(np.where(ok, np.log(np.where(ok, own, 1.0)) - lf, np.nan)).groupby(yr).mean().items()},
    )


def render(r: dict) -> str:
    c = r["closed_at_dev0"]
    lines = [f"строк dev {r['n_rows']}, бумаг {r['n_tickers']}; история RV совпадает с рядом H на общих датах: {r['hist_match']}",
             f"сессий m_t {r['n_sessions']}, первое u: {r['first_u']}", f"тревог SB {len(r['alarm_dates'])}: {', '.join(r['alarm_dates'])}",
             f"строк dev с b = 1: {r['rows_b1']}; условие ≥ {SB.MIN_ROWS}: {'ДА' if r['cond'][1] else 'НЕТ — SB не исполняется'}",
             f"закрытых пар с b = 1 до 2017-01-01: {r['pairs_b1_pre2017']}", f"строки b = 1 по годам: {r['rows_b1_year']}",
             f"ZY: закрытых наблюдений к первой дате dev: min {min(c.values())}, max {max(c.values())}, бумаг < {L.MIN_Y}: {sum(v < L.MIN_Y for v in c.values())}; строк без Ȳ: {r['rows_no_level']}",
             f"среднее ln Ȳ − ln F⁰ по годам (вход, не потеря): { {k: round(v, 4) for k, v in r['bias_year'].items()} }"]
    return "\n".join(lines)


def false_alarms(seeds=range(1, 6), n_days: int = 1100) -> list:
    """Тревоги на синтетике без сдвигов (iid ln y; те же константы SB): (тревог, сессий с u). Свойство детектора, не данных."""
    from models_v2.gl3v.t4c6 import h22_syn as W
    out = []
    for s in seeds:
        fr, _ = W.world(n_days=n_days, dyn=0.0, nz=0.3, seed=s)
        m = SB.mkt_level(L.rv_obs(fr))
        out.append((int(SB.alarms(m).sum()), int(np.isfinite(SB.std_u(m.to_numpy(float))).sum())))
    return out


def main(a: list) -> None:
    if a == ["--syn"]:
        print("iid-мир без сдвигов, (тревог, сессий с u) по seed 1–5:", false_alarms())
    elif a:
        raise SystemExit(f"неизвестный аргумент {a[0]!r}: допустим только --syn")
    else:
        print(render(compute()))


if __name__ == "__main__":
    main(sys.argv[1:])
