"""Круг 10 (лист К10-Л1): движок якорей для опор `l{0,s,p}{62,e}{k,g}` — части K14 (`st25_k14`: окна, скачки, дефектные дни, PitError) и прежней опоры (`st12_har`) вызываются, не копируются.

Строка с датой t года y получает прогноз регрессии якоря D = 01.01.y (по бумаге отдельно), оценённой только по парам с целью, закрытой до D, и датой пары раньше границы графика (`st31_reg.train_mask`);
одинаково для строк обучения, валидации и прогноза. Раннего старта нет: меньше 100 пригодных пар — строки года без опоры (`net`). Столбцы — как у `st28_ryad`: ticker, date, h, f, opora (= ln f), repl, yakor (год строки),
pravilo (имя опоры | net), n_par. Имя опоры: `l` + свои регрессоры + окно + график (`lp62g`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st25_k14 as K, st31_reg as G

NAMES = tuple(f"l{o}{w}{g}" for o in G.OWN for w in G.WINS for g in G.GRAPHS)


def parse(name: str) -> tuple:
    """`lp62g` → ('p', '62', 'g'); иное имя — ValueError."""
    if name not in NAMES:
        raise ValueError(f"опора {name!r}: одна из {NAMES}")
    return name[1], name[2:-1], name[-1]


def forecast(p: pd.DataFrame, name: str, h: int, pr=None, check=None) -> tuple:
    """Опора `name` на ВСЕ строки панели (отсортирована по бумаге и дате) для горизонта h. Возвращает (кадр, сведения {(год, бумага): {n, coef, floor, v0b, stats}})."""
    own, win, graph = parse(name)
    pr = G.prep(p) if pr is None else pr
    check = G.pit_check if check is None else check
    raw = p[f"y{h}"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        yln = np.log(raw + G.EPS)
    date, tp, tk, yr = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy(), p["date"].dt.year.to_numpy()
    base = pr.okw & np.isfinite(raw) & np.isfinite(yln) & ~pd.isna(tp) & ~K.defect_pairs(p, h)
    f, repl, npar = np.full(len(p), np.nan), np.zeros(len(p), bool), np.zeros(len(p), int)
    opora, rule, info = np.full(len(p), np.nan), np.full(len(p), "net", dtype=object), {}
    groups = list(p.groupby("ticker", sort=False).indices.items())
    for y in np.unique(yr):
        d = pd.Timestamp(int(y), 1, 1)
        m = G.train_mask(date, tp, base, d, graph, win)
        for t, ix in groups:
            te = ix[yr[ix] == y]
            if not len(te):
                continue
            cand = ix[m[ix]]
            fit = G.fit(pr, own, raw, yln, cand, ix)
            if fit is None:
                continue
            check(date, tp, fit.tr, d, graph, win)
            z, bad = G.predict(pr, own, fit, te)
            fz = G.to_f(z)
            f[te], opora[te], repl[te], rule[te], npar[te] = fz, np.log(fz), bad, name, fit.n
            info[(int(y), t)] = {"n": fit.n, "coef": fit.b.tolist(), "floor": fit.floor, "v0b": fit.v0b, "stats": fit.stats}
    fr = pd.DataFrame({"ticker": tk, "date": p["date"].to_numpy(), "h": np.int64(h), "f": f, "opora": opora, "repl": repl, "yakor": yr.astype(np.int64),
                       "pravilo": rule.astype(str), "n_par": npar.astype(np.int64)})
    return fr, info
