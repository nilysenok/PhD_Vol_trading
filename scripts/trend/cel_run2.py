"""Т-004, Л20: счёт точек круга 2 — позиции по бумагам (движок `cel_strat2`), фильтр (SMA 200/50/100), отбор бумаг и веса (`cel_sel`), составная точка G,
показатели обоими исполнениями (`cel_run.eval_wides`), K по соседям из сетки (с базами круга 1), реестр с новыми столбцами.
Для точек круга 1 `wides2` отдаёт то же, что `cel_run.wides` (позиции по движку круга 1)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_sel as SEL  # noqa: E402
import cel_strat2 as S2  # noqa: E402

COLS2 = R.COLS + ["krug", "fam", "base", "wts"]


def as_p2(pt):
    """Точка круга 1 (только длинные) как P2 без элементов — для проверки: движок круга 2 без элементов = движок круга 1."""
    return pt if isinstance(pt, G2.P2) else G2.P2(name=pt.name, strat=pt.strat, fam="", base="", tf=pt.tf, a=pt.a, b=pt.b, filt=pt.filt)


def filter_flag(mk, pt, t, b):
    if pt.filt == "f0":
        return None
    if pt.sma == 200:
        return b.fown if pt.filt == "own" else b.fmkt
    return D.flag_sma(mk, pt.tf, t, pt.filt, pt.sma)


def state_ticker(mk, pt, t):
    """Позиция после закрытия каждого бара бумаги t (0 / 0,5 / 1), с фильтром. Отбор бумаг и веса — выше (`wides2`)."""
    pt = as_p2(pt)
    b = mk.bars[pt.tf][t]
    bd = mk.bars["D"][t]
    with np.errstate(invalid="ignore"):
        if pt.kind == "mtf" and pt.strat == "S3":
            ent, hold = S2.s3_mtf_arrays(b, bd, pt.a, pt.m_exit)
            s = S2.run_engine(ent, hold, b.c)
        elif pt.kind == "mtf":
            s = S2.s4_mtf_state(b, bd, pt.a, pt.b)
        elif pt.strat == "S3":
            ent, hold = S2.s3_arrays(b, pt.a, pt.m_exit, pt.o("conf", 1), pt.o("vol", 0.0))
            atr = S2.atr_of(b, pt.a) if (pt.o("stop") or pt.o("part")) else None
            s = S2.run_engine(ent, hold, b.c, atr, None, None, pt.o("stop"), pt.o("time"), pt.o("part"))
        else:
            ent, hold = S2.s4_arrays(b, pt.a, pt.b, pt.o("conf", 1))
            atr = S2.atr_of(b, pt.a) if pt.o("part") else None
            xexit = (b.c < S2.day_level(b, bd, "min", pt.o("chan"))) if pt.o("chan") else None
            s = S2.run_engine(ent, hold, b.c, atr, b.didx, xexit, 0, pt.o("time"), pt.o("part"))
    fl = filter_flag(mk, pt, t, b)
    return s if fl is None else s * (fl > 0)


def weight_k(top, wts):
    """Множитель позиции бумаги в расчёте «среднее по 17»: вес 1/N отобранной бумаги = (1/17) × 17/N; без пометки (веса 1/17) — 1. Сумма весов ≤ 1."""
    return 17.0 / top if (top and wts == "1/N") else 1.0


def selected_states(mk, pt, st):
    """Отбор бумаг месяца и веса: позиция × маска отбора × k (k = 17/N при весах 1/N, иначе 1)."""
    top, prof = pt.o("top"), pt.o("prof")
    if not (top or prof):
        return st
    if top:
        sel = SEL.top_select(mk, top)
    else:
        nets = {}
        for t, s in st.items():
            sr = M.bar_series(mk.bars[pt.tf][t], s)
            nets[t] = (mk.bars[pt.tf][t].days, sr["g_close"] - sr["cost"])
        sel = SEL.prof_select(mk, nets, prof)
    k = weight_k(top, pt.wts)
    return {t: s * SEL.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t)) * k for t, s in st.items()}


def wides2(mk, pt, gchoice=None):
    """Пара Wide (close, next) точки любого круга."""
    if not isinstance(pt, G2.P2):
        return R.wides(mk, pt)
    if pt.kind == "g":
        return SEL.wides_g(mk, pt.strat, (gchoice if gchoice is not None else SEL.load_g())[pt.strat])
    st = selected_states(mk, pt, {t: state_ticker(mk, pt, t) for t in mk.bars[pt.tf]})
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in st.items()}
    return M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")


# ───────────── G: выбор на разработке и справочная проверка ─────────────
def g_choice(mk, kr, log=print):
    """Выбор G на разработке (2015-01-05 … 30.12.2021) и справочная проверка внутри разработки: выбор по 2015–2018, оценка на 2019–2021 против общей точки,
    выбранной так же (наименьшая мера портфеля на 2015–2018). Возвращает ({strat: {бумага: имя}}, info)."""
    cache, choice, info = {}, {}, {}
    h1, h2 = R.WIN["h1"], R.WIN["h2"]
    for strat in ("S3", "S4"):
        choice[strat] = SEL.select_g(mk, strat, lambda w: M.rows_of(w, *R.WIN["full"]), cache)
        c1 = SEL.select_g(mk, strat, lambda w: M.rows_of(w, *h1), cache)
        wc, wn = SEL.wides_g(mk, strat, c1)
        comp = R.eval_wides(wc, wn, kr, strat, win={"full": h2})
        best = None
        for pt in SEL.long_points(strat):
            wcp, _ = R.wides(mk, pt, cache)
            v = M.indicators(wcp, M.rows_of(wcp, *h1), kr, D.TICKERS)
            key = (round(max(M.lags(strat, v).values()), 9), pt.complexity())
            best = (key, pt) if best is None or key < best[0] else best
        wcp, wnp = R.wides(mk, best[1], cache)
        com = R.eval_wides(wcp, wnp, kr, strat, win={"full": h2})
        info[strat] = {"выбор_2015_2018": c1, "составная_2019_2021": {k: com_ for k, com_ in comp.items()}, "общая_точка_2015_2018": best[1].name,
                       "общая_2019_2021": {k: v for k, v in com.items()}}
        log(f"  G {strat}: составная на 2019–2021 мера {comp['mera']:.3f}, общая {best[1].name} {com['mera']:.3f}")
    return choice, info


# ───────────── реестр круга 2 ─────────────
def add_k2(df2, df1):
    """K и допуск точек круга 2: соседи — по сетке семейства (базы — точки круга 1, их мера берётся из реестра круга 1)."""
    mera = {**dict(zip(df1["name"], df1["mera"])), **dict(zip(df2["name"], df2["mera"]))}
    k = {n: float(np.mean([mera[n]] + [mera[m] for m in G2.neighbours_names(n)])) for n in df2["name"]}
    df2 = df2.assign(K=df2["name"].map(k))
    df2["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df2.itertuples()]
    return df2


def run_krug2(mk, kr, df1, gchoice, log=print):
    rows, t0 = [], time.time()
    for i, pt in enumerate(G2.krug2(), start=len(df1) + 1):
        wc, wn = wides2(mk, pt, gchoice)
        r = R.eval_wides(wc, wn, kr, pt.strat)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b, **r,
                     "krug": 2, "fam": pt.fam, "base": pt.base, "wts": pt.wts})
        if (i - len(df1)) % 10 == 0:
            log(f"  {i - len(df1)}/{len(G2.krug2())}  {time.time() - t0:.0f} с")
    return add_k2(pd.DataFrame(rows), df1)[COLS2]


def split_reestr(df):
    """(круг 1, круг 2): строки без столбца `krug` — круг 1."""
    kr = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[kr == 1], df[kr == 2]


def append_reestr2(df2, path=R.REESTR):
    """Дозапись круга 2: добавляются столбцы krug, fam, base, wts (у строк круга 1: 1, пусто, пусто, 1/17); значения круга 1 не меняются; повтор имени — отказ."""
    old = pd.read_csv(path, float_precision="round_trip")
    if "krug" not in old:
        old = old.assign(krug=1, fam="", base="", wts="1/17")
    dup = set(old["name"]) & set(df2["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    pd.concat([old, df2[COLS2]], ignore_index=True)[COLS2].to_csv(path, index=False, float_format="%.10g")
