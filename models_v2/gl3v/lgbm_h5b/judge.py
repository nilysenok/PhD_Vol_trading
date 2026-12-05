"""Судья листа: кадры кандидатов (КЛ1 PIT и срез `H5-7.SREZ` — `lgbm_h5a`, импорт без правки), метрики и условия (i)–(vii) PORYADOK.md разд. 6.

Знак: плюс — кандидат лучше базы (QLIKE ниже). База — ряд `H5-7.SREZ` из ряда GF175 (кадры с G), кандидат — тот же слой над рядом с рыночными входами. Метрики воспроизводят
`gipotezy_h5_r2/diag/r2score.py` (проверка G4: GF175 → H5-7 даёт числа круга 2). Файлов не пишет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.lgbm_h5a import dev as HD, frames as HF, layer as HL, read as HR, spec as HS
from models_v2.gl3v.lgbm_h5b import spec


def h5a_paths(paths: spec.Paths) -> HS.Paths:
    return HS.Paths(root=paths.root, ref_root=paths.ref_root)


def base_world(paths: spec.Paths, log: list) -> tuple:
    """(панель date, ticker, rv, tp, y; якорь m252) — панель с предикатом даты при чтении."""
    P = HF.panel(h5a_paths(paths), HS.CUT_DEV, False, log)
    return P, HL.anchor_m252(P)


def staged_frames(raw: list, P: pd.DataFrame, A: pd.DataFrame) -> list:
    """Сырые ряды зёрен (date, ticker, rv, tp, f) → кадры с F (КЛ1 PIT), m252, G (срез), w, npairs."""
    fr = [HL.attach(HR.guard_frame(HF.seed_frame(d[["date", "ticker", "rv", "f"]], P), spec.CUT, False, f"зерно {i}"), A) for i, d in enumerate(raw)]
    return HD.staged(fr)


def qlike(rv, F) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def losses(frames: list, col: str) -> pd.DataFrame:
    """date, ticker, rv, tp, L (среднее QLIKE по зёрнам); строки rv ≤ 0 — вне (как `evalq.align`)."""
    b = frames[0]
    for f in frames[1:]:
        if not ((f["date"].to_numpy() == b["date"].to_numpy()).all() and (f["ticker"].to_numpy() == b["ticker"].to_numpy()).all()):
            raise ValueError("ключи зёрен различаются")
    ok = b["rv"].to_numpy(float) > 0
    L = b.loc[ok, ["date", "ticker", "rv", "tp"]].copy()
    L["L"] = np.mean([qlike(f["rv"].to_numpy(float)[ok], f[col].to_numpy(float)[ok]) for f in frames], axis=0)
    return L.reset_index(drop=True)


def m17(L: pd.DataFrame, drop: str | None = None) -> float:
    g = L[L["ticker"] != drop].groupby("ticker")["L"].mean() if drop else L.groupby("ticker")["L"].mean()
    if len(g) != (16 if drop else 17):
        raise ValueError(f"бумаг {len(g)}")
    return float(g.mean())


def eff(a: float, b: float) -> float:
    return 100.0 * (1.0 - a / b)


def year_m17(L: pd.DataFrame) -> pd.Series:
    return L.assign(y=L["date"].dt.year).groupby(["y", "ticker"])["L"].mean().groupby(level=0).mean()


def tail_mask(L: pd.DataFrame) -> np.ndarray:
    """85 строк хвоста 2019 года: d в 2019 году, t⁺ в 2020 году."""
    return ((L["date"].dt.year == 2019) & (pd.to_datetime(L["tp"]) > spec.TAIL_FROM)).to_numpy()


def dm_p(Lb: pd.DataFrame, Lc: pd.DataFrame) -> float:
    if np.array_equal(Lb["L"].to_numpy(), Lc["L"].to_numpy()):
        return float("nan")
    L = pd.DataFrame({"date": Lb["date"], "ticker": Lb["ticker"], "b": Lb["L"].to_numpy(), "c": Lc["L"].to_numpy()})
    return float(stats.dm(L, "b", "c", spec.H)["nw"]["p1"])


def contrib(L: pd.DataFrame, mask) -> float:
    n = L.groupby("ticker")["L"].size()
    return float((L["L"].where(np.asarray(mask), 0.0).groupby(L["ticker"]).sum() / n).mean())


def seed_pairs(base: list, cand: list) -> tuple:
    """(кадры базы со столбцом F = G базы, кадры кандидата с F = G базы и G кандидата): единая форма для `metrics`."""
    b = [f.assign(F=f["G"].to_numpy(float)) for f in base]
    c = [cf.assign(F=bf["G"].to_numpy(float)) for bf, cf in zip(base, cand)]
    return b, c


def metrics(base: list, cand: list) -> dict:
    """base — кадры зёрен со столбцом F, cand — те же ключи со столбцом G (потери базы по F, кандидата по G)."""
    Lb, Lc = losses(base, "F"), losses(cand, "G")
    mb, mc, yb, yc = m17(Lb), m17(Lc), year_m17(Lb), year_m17(Lc)
    ey = {int(y): eff(yc[y], yb[y]) for y in spec.YEARS}
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    tail = tail_mask(Lb)
    if int(tail.sum()) != spec.TAIL_ROWS:
        raise ValueError(f"хвост 2019: {int(tail.sum())} строк, ожидалось {spec.TAIL_ROWS}")
    seeds = [eff(m17(losses([c], "G")), m17(losses([b], "F"))) for b, c in zip(base, cand)]
    q = ~((Lb["tp"] >= pd.Timestamp("2020-02-01")) & (Lb["tp"] <= pd.Timestamp("2020-04-30"))).to_numpy()
    ch = np.concatenate([(c["G"].to_numpy() != c["F"].to_numpy()) for c in cand])
    lr = np.concatenate([np.log(c["G"].to_numpy() / c["F"].to_numpy()) for c in cand])
    out = {"М17 база": mb, "М17 dev": mc, "эффект dev, %": eff(mc, mb)}
    out |= {f"год {y}, %": ey[y] for y in spec.YEARS}
    out |= {"лет лучше из 5": int(sum(v > 0 for v in ey.values())), "худший год, %": float(min(ey.values())), "бумаг лучше из 17": int((tc < tb).sum()), "p DM": dm_p(Lb, Lc)}
    out |= {f"зерно {s}, %": v for s, v in zip(spec.SEEDS, seeds)}
    out |= {"эффект без хвоста 2019, %": eff(m17(Lc[~tail]), m17(Lb[~tail])), "эффект без MTLR, %": eff(m17(Lc, "MTLR"), m17(Lb, "MTLR")), "эффект только MTLR, %": eff(float(tc["MTLR"]), float(tb["MTLR"])),
            "эффект вне t⁺ 2020-02…04, %": eff(m17(Lc[q]), m17(Lb[q])), "вклад хвоста 2019 в эффект, п. М17": contrib(Lb, tail) - contrib(Lc, tail),
            "доля строк меняет": float(ch.mean()), "ср. множитель G/F (все)": float(np.exp(lr.mean())), "ср. |ln G/F| (все)": float(np.abs(lr).mean())}
    return out


def conditions(m: dict, ctrl: dict) -> dict:
    e = m["эффект dev, %"]
    return {"(i)": e >= spec.MIN_EFF, "(ii)": m["лет лучше из 5"] >= spec.MIN_YEARS and m["худший год, %"] >= spec.WORST, "(iii)": m["бумаг лучше из 17"] >= spec.MIN_TICK,
            "(iv)": bool(m["p DM"] < spec.P_DM), "(v)": all(m[f"зерно {s}, %"] > 0 for s in spec.SEEDS),
            "(vi)": m["эффект без хвоста 2019, %"] >= 0 and m["эффект без MTLR, %"] >= 0, "(vii)": e > 0 and all(v < spec.HALF * e for v in ctrl.values())}


def verdict(cond: dict) -> str:
    bad = [k for k, v in cond.items() if not v]
    return "принята" if not bad else "отказ " + " ".join(bad)


def control_effect(base: list, ctrl: list) -> float:
    """Эффект контроля к базе H5-7 (плюс — контроль лучше базы)."""
    b, c = seed_pairs(base, ctrl)
    return eff(m17(losses(c, "G")), m17(losses(b, "F")))


def by_ticker(base: list, cand: list, name: str) -> pd.DataFrame:
    tb, tc = losses(base, "F").groupby("ticker")["L"].mean(), losses(cand, "G").groupby("ticker")["L"].mean()
    return pd.DataFrame({"ступень": name, "бумага": tb.index, "QLIKE база": tb.to_numpy(), "QLIKE ступень": tc.to_numpy(), "эффект, %": (100.0 * (1.0 - tc / tb)).to_numpy()})


def by_year(base: list, cand: list, name: str) -> pd.DataFrame:
    """Риск для full по годам dev: доля изменённых строк, средний множитель G/F, |ln G/F|, эффект года."""
    yr, Lb, Lc, rows = base[0]["date"].dt.year.to_numpy(), losses(base, "F"), losses(cand, "G"), []
    yb, yc = year_m17(Lb), year_m17(Lc)
    for y in spec.YEARS:
        m = yr == y
        lr = np.concatenate([np.log(c["G"].to_numpy()[m] / c["F"].to_numpy()[m]) for c in cand])
        rows.append({"ступень": name, "год": y, "доля строк меняет": float((lr != 0).mean()), "ср. множитель G/F": float(np.exp(lr.mean())), "ср. |ln G/F|": float(np.abs(lr).mean()), "эффект года, %": eff(yc[y], yb[y])})
    return pd.DataFrame(rows)
