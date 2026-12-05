"""Описательно, только у принятой по (i)–(viii) строки (после вердикта): что она делает на 85 строках хвоста 2019 года (d в 2019, t⁺ в 2020) и на бумаге MTLR.

Сравнение итоговых прогнозов строки (G, после КЛ1 → срез) с `H5-7.SREZ` над GF175 (G базы), среднее по зёрнам. Общий уровень даты — среднее по 17 бумагам даты от ln(G_кандидата / G_базы);
собственная часть MTLR — её ln-отношение минус общая часть той же даты (разбор H5R3: печатная модель держала общий уровень хвоста выше GF175 на ln 0,61, ×1,84).
Выборов по этому описанию нет: числа ничего не меняют в вердикте. У непринятых строк не считается.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge
from models_v2.gl3v.lgbm_h5v import fit, spec, tables

FMT = "%.6f"


def describe(base: list, cand: list) -> dict:
    """base, cand — кадры зёрен после `judge.staged_frames` (ключи совпадают); числа по 85 строкам хвоста."""
    key = base[0]
    mask = judge.tail_mask(key)
    if int(mask.sum()) != spec.S5.TAIL_ROWS:
        raise ValueError(f"хвост 2019: {int(mask.sum())} строк, ожидалось {spec.S5.TAIL_ROWS}")
    lr = np.mean([np.log(c["G"].to_numpy(float) / b["G"].to_numpy(float)) for b, c in zip(base, cand)], axis=0)
    t = key.loc[mask, ["date", "ticker", "rv"]].assign(lr=lr[mask])
    by_date = t.groupby("date")["lr"].transform("mean")
    m = (t["ticker"] == "MTLR").to_numpy()
    b, c = judge.seed_pairs(base, cand)
    Lb, Lc = judge.losses(b, "F"), judge.losses(c, "G")
    lg = lambda fr, col: float(np.mean([np.log(f.loc[mask, "rv"].to_numpy(float)[m] / f.loc[mask, col].to_numpy(float)[m]).mean() for f in fr]))  # noqa: E731
    q = lambda L: float(L.loc[mask & (L["ticker"] == "MTLR").to_numpy(), "L"].mean())  # noqa: E731
    return {"строк хвоста": int(mask.sum()), "дат": int(t["date"].nunique()), "общий уровень даты: ср. ln(G кандидата / G базы)": float(by_date.mean()), "множитель общего уровня": float(np.exp(by_date.mean())),
            "MTLR: ср. ln(G кандидата / G базы)": float(t.loc[m, "lr"].mean()), "MTLR: собственная часть (минус общая)": float((t["lr"] - by_date)[m].mean()),
            "MTLR: ср. ln(RV/G), база": lg(b, "F"), "MTLR: ср. ln(RV/G), кандидат": lg(c, "G"), "MTLR: QLIKE хвоста, база": q(Lb), "MTLR: QLIKE хвоста, кандидат": q(Lc),
            "вклад хвоста в М17, база": judge.contrib(Lb, judge.tail_mask(Lb)), "вклад хвоста в М17, кандидат": judge.contrib(Lc, judge.tail_mask(Lc)),
            "хвост без MTLR, база": float(Lb.loc[judge.tail_mask(Lb) & (Lb["ticker"] != "MTLR").to_numpy(), "L"].sum() / 16 / (Lb["ticker"] == "AFLT").sum()),
            "хвост без MTLR, кандидат": float(Lc.loc[judge.tail_mask(Lc) & (Lc["ticker"] != "MTLR").to_numpy(), "L"].sum() / 16 / (Lc["ticker"] == "AFLT").sum())}


def run(paths) -> int:
    acc = tables.accepted_list()
    if not acc:
        print("tail: принятых строк нет — описание не требуется")
        return 0
    P, A = judge.base_world(paths, [])
    base_raw = fit.load_raw("B0", paths)[0]
    base, res = judge.staged_frames(base_raw, P, A), []
    for stage, row in acc:
        d = describe(base, judge.staged_frames(tables.raw_row(stage, row, paths), P, A))
        print(f"tail {stage} / {row}:", d)
        res.append({"ступень": stage, "строка": row, **d})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "TAIL.csv", index=False, float_format=FMT)
    return 0
