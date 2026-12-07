"""Круг 11 (лист К11-Л1): движок якорей для семи опор круга 11 (`st34_reg`: ограничение скачка «c», общие наклоны «x»; части K14 и круга 10 вызываются, не копируются).

Имя: `l` + свои регрессоры (0 — нет; p — sn0, v0, пол; x — как p, но общие наклоны) + `c` + окно (62 | e) + график (k | g | m). Строка с датой t получает прогноз регрессии якоря D, оценённой только по парам
с целью, закрытой до D (`st31_reg.train_mask`: график k — дата пары раньше 01.01.(y−1); g — D = 01.01.y; m — D = 1-е число месяца строки, окно 62 месяца назад от D), одинаково для строк обучения и оценки.
Раннего старта нет: меньше 100 пригодных пар — строка без опоры (`net`). Столбцы — как у `st31_engine`: ticker, date, h, f, opora (= ln f), repl, yakor (год строки), pravilo (имя | net), n_par.
Прогноз строк года y считается блоком всех строк бумаги этого года, затем берутся строки месяца якоря: матричное умножение BLAS при разном числе строк округляет по-разному (последний знак),
а `lpc62m` в январе обязан совпасть с `lpc62g` побитно, и `lpc62g` — с `lp62g` круга 10 там, где скачок не ограничен.
Сведения: info["fits"] {(год, месяц | 0, бумага): {n, coef, floor, v0b, stats, jmax}}, info["clip"] — булев массив: у строки хотя бы один скачок ограничен."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st25_k14 as K, st31_reg as G, st34_reg as R

NAMES = ("lpc62k", "lpc62g", "lpc62m", "l0c62g", "lxc62g", "lxc62m", "lpceg")


def parse(name: str) -> tuple:
    """`lpc62m` → ('p', '62', 'm'); иное имя — ValueError."""
    if name not in NAMES:
        raise ValueError(f"опора {name!r}: одна из {NAMES}")
    return name[1], name[3:-1], name[-1]


def fits_of(pr, own: str, raw, yln, groups: list, tm: np.ndarray) -> dict:
    """Регрессии якоря по бумагам {бумага: fit} (x — одна общая регрессия, остальные — своя у бумаги)."""
    parts = {t: R.part(pr, own, raw, yln, ix[tm[ix]], ix) for t, ix in groups}
    if own == "x":
        return R.fit_common(parts)
    return {t: f for t, f in ((t, R.fit_single(q)) for t, q in parts.items() if q is not None) if f is not None}


def forecast(p: pd.DataFrame, name: str, h: int, pr=None, check=None) -> tuple:
    """Опора `name` на ВСЕ строки панели (отсортирована по бумаге и дате) для горизонта h. Возвращает (кадр, сведения)."""
    own, win, graph = parse(name)
    pr = G.prep(p) if pr is None else pr
    check = R.pit_check if check is None else check
    raw = p[f"y{h}"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        yln = np.log(raw + G.EPS)
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    yr, mon = p["date"].dt.year.to_numpy(), p["date"].dt.month.to_numpy()
    base = pr.okw & np.isfinite(raw) & np.isfinite(yln) & ~pd.isna(tp) & ~K.defect_pairs(p, h)
    f, opora, repl = np.full(len(p), np.nan), np.full(len(p), np.nan), np.zeros(len(p), bool)
    npar, clip, rule, fits = np.zeros(len(p), int), np.zeros(len(p), bool), np.full(len(p), "net", dtype=object), {}
    groups = list(p.groupby("ticker", sort=False).indices.items())
    for y in np.unique(yr):
        for mo in (range(1, 13) if graph == "m" else (None,)):
            sel = {t: ix[(yr[ix] == y) & ((mon[ix] == mo) if mo else True)] for t, ix in groups}
            if not any(len(s) for s in sel.values()):
                continue
            d = R.anchor_date(int(y), mo)
            fit = fits_of(pr, own, raw, yln, groups, G.train_mask(date, tp, base, d, "k" if graph == "k" else "g", win))
            for t, ix in groups:
                if t not in fit or not len(sel[t]):
                    continue
                check(date, tp, fit[t].tr, int(y), mo, graph, win)
                block = ix[yr[ix] == y]
                z, bad, over = R.predict(pr, own, fit[t], block)
                keep = np.isin(block, sel[t])
                te, fz = block[keep], G.to_f(z[keep])
                f[te], opora[te], repl[te], rule[te], npar[te], clip[te] = fz, np.log(fz), bad[keep], name, fit[t].n, over[keep]
                v = fit[t]
                fits[(int(y), mo or 0, t)] = {"n": v.n, "coef": v.b.tolist(), "floor": v.floor, "v0b": v.v0b, "stats": v.stats, "jmax": v.jmax.tolist()}
    fr = pd.DataFrame({"ticker": tk, "date": p["date"].to_numpy(), "h": np.int64(h), "f": f, "opora": opora, "repl": repl, "yakor": yr.astype(np.int64),
                       "pravilo": rule.astype(str), "n_par": npar.astype(np.int64)})
    return fr, {"fits": fits, "clip": clip}
