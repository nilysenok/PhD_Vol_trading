"""Т-004, Л23: счёт точек круга 5 — U и Y (отбор круга 4, `cel_sel4`), V, W, X (`cel_sel5`), веса 1/N (scale = 17/N), показатели обоими исполнениями, `dd_port`, K по соседям, реестр.
Точки кругов 1–4 — `cel_run4.wides4`. Для W рядом считаются длинная и короткая стороны отдельно (доходность, экспозиция) и доля дней медвежьего состояния рынка по годам (`sides_info`)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel5 as SEL5  # noqa: E402

COLS5 = R4.COLS4
YEARS = range(2015, 2022)


def wides5(mk, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: V, W, X — здесь (длинная + короткая часть); U, Y и точки кругов 1–4 — `cel_run4.wides4`."""
    if not isinstance(pt, G5.P5):
        return R4.wides4(mk, pt, gchoice, cache)
    lg, sg = SEL5.sides5(mk, pt, cache)
    return _pair(mk, pt, {t: lg[t] + sg[t] for t in lg})


def _pair(mk, pt, pos):
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def side_wides(mk, pt, cache=None):
    """Wide (close) длинной и короткой частей точки W: комиссия — за |Δ позиции| каждой части (сумма равна комиссии целого: обе части не меняются на одном баре в одну сторону)."""
    lg, sg = SEL5.sides5(mk, pt, cache)
    return _pair(mk, pt, lg)[0], _pair(mk, pt, sg)[0]


def side_stats(w, rows):
    """Доходность (%/год, как `ret`: среднее по бумагам суммы доходности после комиссии за дни окна на год) и экспозиция (%, как `expo`) части позиции; без округления."""
    ret, expo = [], []
    for j in range(M.NT):
        m = rows & w.M[:, j]
        if m.sum() >= 30:
            ret.append(float((w.G[m, j] - w.C[m, j]).sum()) / max(m.sum() / AI.BPY, 0.01) * 100)
            expo.append(float(np.abs(w.P[m, j]).mean()) * 100)
    return (float(np.mean(ret)), float(np.mean(expo))) if ret else (0.0, 0.0)


def bear_share(mk, s, years=YEARS):
    """Доля сессий года (календарь дневных баров), когда флаг рынка прошлого завершённого дня равен −1 (медвежье) и 0 (не определён): {год: (медвежье, не определён)}."""
    dates, close = mk.ref["idx"]
    fl = D.asof_flag(dates, D.day_flags(dates, close, s), mk.cal["D"], True)
    yr = mk.cal["D"].astype("datetime64[Y]").astype(int) + 1970
    return {int(y): (float((fl[yr == y] < 0).mean()), float((fl[yr == y] == 0).mean())) for y in years if (yr == y).any()}


def sides_info(mk, cache=None):
    """{"bear": {S: {год: [медвежье, не определён]}}, "sides": {имя W-точки: {ret_long, ret_short, expo_long, expo_short}}} — окно оценки 2015 … 30.12.2021 (для документа)."""
    out = {"bear": {str(s): {str(y): list(v) for y, v in bear_share(mk, s).items()} for s in G5.SMAS}, "sides": {}}
    for pt in G5.krug5():
        if pt.fam != "W":
            continue
        wl, ws = side_wides(mk, pt, cache)
        rows = M.rows_of(wl, *R.WIN["full"])
        (rl, el), (rs, es) = side_stats(wl, rows), side_stats(ws, rows)
        out["sides"][pt.name] = {"ret_long": rl, "ret_short": rs, "expo_long": el, "expo_short": es}
    return out


def add_k5(df5, df_prev):
    """K и допуск точек круга 5: соседи — по сетке круга 5 (мера соседа — из круга 5 или из реестра: точки круга 4 — узлы семейства U)."""
    mera = {**dict(zip(df_prev["name"], df_prev["mera"])), **dict(zip(df5["name"], df5["mera"]))}
    k = {n: float(np.mean([mera[n]] + [mera[m] for m in G5.neighbours_names(n)])) for n in df5["name"]}
    df5 = df5.assign(K=df5["name"].map(k))
    df5["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df5.itertuples()]
    return df5


def run_krug5(mk, kr, df_prev, log=print):
    """62 точки круга 5 на разработке; номера — после последней строки реестра."""
    rows, t0, n0, cache = [], time.time(), len(df_prev), {}
    pts = G5.krug5()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides5(mk, pt, None, cache)
        r = R.eval_wides(wc, wn, kr, pt.strat)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "LS" if pt.shorts else "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **r, "krug": 5, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_k5(pd.DataFrame(rows), df_prev)[COLS5]


def append_reestr5(df5, path=R.REESTR):
    """Дозапись круга 5 в конец файла (строки 1–650 не читаются и не переписываются); нужен столбец dd_port; повтор имени и номера не подряд — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port"])
    dup = set(old["name"]) & set(df5["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df5["num"]) != list(range(len(old) + 1, len(old) + len(df5) + 1)):
        raise SystemExit("реестр: номера круга 5 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df5[COLS5].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split5(df):
    """(круги 1–4, круг 5)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 4], df[k == 5]
