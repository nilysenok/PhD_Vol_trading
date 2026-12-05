"""Т-004, Л21: счёт точек круга 3 — правила I, J, J+I (`cel_strat3`), элементы круга 2 на барах из часовых (`cel_run2`), веса 1/N с просадкой единичной позиции, реестр.
Позиции правил I/J — вещественные −1 / 0 / +1; комиссия, исполнения, показатели — те же `cel_metr`. Дозапись реестра — текстовая (строки круга 1–2 не переписываются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid3 as G3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_strat3 as S3  # noqa: E402


def wides3(mk, pt, gchoice=None):
    """Пара Wide (close, next) точки любого круга: правила круга 3 — здесь, элементы круга 2 и точки кругов 1–2 — `cel_run2.wides2`; веса 1/N → scale = 17/N."""
    if not isinstance(pt, G3.P3):
        return R2.wides2(mk, pt, gchoice)
    if pt.rule:
        ser = {t: M.bar_series(mk.bars[pt.tf][t], S3.state_rule(mk, pt, t)) for t in mk.bars[pt.tf]}
        return M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc, wn = R2.wides2(mk, pt, gchoice)
    if pt.wts == "1/N":
        wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def add_k3(df3, df_prev):
    """K и допуск точек круга 3: соседи — по сетке круга 3 (мера соседа из круга 3 или, для существующей точки, из реестра)."""
    mera = {**dict(zip(df_prev["name"], df_prev["mera"])), **dict(zip(df3["name"], df3["mera"]))}
    k = {n: float(np.mean([mera[n]] + [mera[m] for m in G3.neighbours_names(n)])) for n in df3["name"]}
    df3 = df3.assign(K=df3["name"].map(k))
    df3["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df3.itertuples()]
    return df3


def run_krug3(mk, kr, df_prev, log=print):
    """107 точек круга 3 на разработке; номера — после последней строки реестра."""
    rows, t0, n0 = [], time.time(), len(df_prev)
    pts = G3.krug3()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides3(mk, pt)
        r = R.eval_wides(wc, wn, kr, pt.strat)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "LS" if pt.shorts else "L", "filt": pt.filt,
                     "a": pt.a, "b": pt.b, **r, "krug": 3, "fam": pt.fam, "base": pt.base, "wts": pt.wts})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_k3(pd.DataFrame(rows), df_prev)[R2.COLS2]


def append_reestr3(df3, path=R.REESTR):
    """Дозапись круга 3 в конец файла (строки 1–441 не читаются и не переписываются); повтор имени — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num"])
    dup = set(old["name"]) & set(df3["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df3["num"]) != list(range(len(old) + 1, len(old) + len(df3) + 1)):
        raise SystemExit("реестр: номера круга 3 должны идти подряд после последней строки")
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df3[R2.COLS2].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split3(df):
    """(круги 1–2, круг 3)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 2], df[k == 3]


def uses_dh(*pts):
    """Точка круга 3 — для ворот нужен рынок `cel_dannye3` (дневные бары из часовых)."""
    return any(isinstance(p, G3.P3) for p in pts)
