"""G4 (Г5b, Г5c, Г2, Г5d): диагностика по сохранённым рядам без обучения — разложение потери члена, рыночная компонента прогноза, диапазоны входов, деревья.
Ряды: действующие члены (R/data/regen/gl3v/T3: T3c3.NOES.h22.s42 — F3, T3c11.M22.h22.s42 — MON; только dev) и ряды листа `h22s` (b00, зерно 42)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

YEARS = (2017, 2018, 2019, 2020, 2021)
T3 = L.R / "data/regen/gl3v/T3"
SAVED = {"F3": "T3c3.NOES.h22.s42", "MON": "T3c11.M22.h22.s42"}


def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(tick, q):
    return float(pd.Series(q).groupby(np.asarray(tick)).mean().mean())


def stage_raw(stage: str, member: str, Y: int):
    fs = sorted(L.H22S.glob(f"{stage}.{member}.y{Y}.s42.b00.*.npy"), key=lambda p: p.stat().st_mtime)
    return np.load(fs[-1]) if fs else None, len(fs)


def actual_f(member: str, Y: int, pr: pd.DataFrame, test: np.ndarray):
    d = pd.read_parquet(T3 / f"{SAVED[member]}.parquet")
    L.guard_dates(d, "date", "ряд действующего члена")
    d = d[d["date"].dt.year == Y]
    key = pd.MultiIndex.from_frame(pr.loc[test, ["date", "ticker"]])
    s = d.set_index(["date", "ticker"])["f"].reindex(key)
    return s.to_numpy()


def decomp(pr, test, lnf):
    """Раскладка прогноза: смещение, qlike при подогнанном масштабе, рыночная компонента (среднее по бумагам на дату) и поперечная."""
    d = pr.loc[test, ["date", "ticker", "y"]].reset_index(drop=True)
    d["lnf"], d["lny"] = lnf, np.log(d["y"].to_numpy() + 1e-10)
    f = np.exp(lnf)
    q = qlike(d["y"].to_numpy(), f)
    c = float(np.mean(d["y"].to_numpy() / f))  # масштаб, минимизирующий средний QLIKE
    q_adj = qlike(d["y"].to_numpy(), f * c)
    g = d.groupby("date")
    mf, my = g["lnf"].mean(), g["lny"].mean()
    dm = d.assign(rf=d["lnf"] - g["lnf"].transform("mean"), ry=d["lny"] - g["lny"].transform("mean"))
    cs = float(dm.groupby("date").apply(lambda x: np.corrcoef(x["rf"], x["ry"])[0, 1] if x["rf"].std() > 0 else np.nan).mean())
    return {"M17": m17(d["ticker"], q), "M17_масштаб_подогнан": m17(d["ticker"], q_adj), "смещение_ln(y/f)": float((d["lny"] - d["lnf"]).mean()),
            "corr_рынок(дата)": float(np.corrcoef(mf, my)[0, 1]), "rmse_рынок": float(np.sqrt(((mf - my) ** 2).mean())), "sd_рынок_f": float(mf.std()), "sd_рынок_y": float(my.std()),
            "ac1_рынок_f": float(mf.autocorr(1)), "ac1_рынок_y": float(my.autocorr(1)), "corr_поперечная": cs}


def main() -> None:
    pn = L.load_panel()
    pr, X, y, cols = L.own_matrix61(pn)
    pr["tp"] = pr["tp22"]
    rows = []
    for Y in YEARS:
        test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
        lnf = {}
        for mem in SAVED:
            lnf[("234", mem)] = np.log(actual_f(mem, Y, pr, test))
            for st in ("H22-61", "H22-63"):
                raw, n = stage_raw(st, mem, Y)
                lnf[(st, mem)] = raw
        for stg in ("234", "H22-61", "H22-63"):
            for mem in ("F3", "MON", "ENS"):
                v = (lnf[(stg, "F3")] + lnf[(stg, "MON")]) / 2 if mem == "ENS" else lnf[(stg, mem)]
                rows.append({"шаг": Y, "ступень": stg, "член": mem, **decomp(pr, test, v)})
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G4_razlozhenie_proglozov.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(t[t["член"] == "ENS"].to_string(index=False))
        print(t[(t["член"] == "F3") & t["шаг"].isin([2019, 2021])].to_string(index=False))
    # деревья: действующие члены (паспорта) против 61 / 63
    tr = []
    for mem, stem in SAVED.items():
        steps = json.loads((T3 / f"{stem}.json").read_text())["steps"]
        for s in steps:
            if s["year"] in YEARS:
                tr.append({"ступень": "234", "член": mem, "шаг": s["year"], "деревьев": s["n_trees"]})
    meta = pd.read_csv(L.REPO / "docs/plany/lgbm/gipotezy_h22_r11/STAC_META.csv")
    m0 = meta[(meta.b == 0) & (meta.seed == 42) & meta.stage.isin(["H22-61", "H22-63"])]
    tr += [{"ступень": r.stage, "член": r.member, "шаг": r.year, "деревьев": r.n_trees} for r in m0.itertuples()]
    tt = pd.DataFrame(tr).pivot_table(index=["член", "шаг"], columns="ступень", values="деревьев")
    tt.to_csv(L.OUT / "G4_derevya_nabory.csv")
    print("деревья (b = 0, зерно 42; потолок 1471):\n", tt.to_string())
    # Г5b: диапазон входов тест против обучение (мой X), по блокам
    names = np.array(cols)
    blocks = {"own23": [i for i, c in enumerate(cols) if c in L.own_cols()], "sta140": [i for i, c in enumerate(cols) if "__" not in c and c not in L.own_cols()],
              "new108": [i for i, c in enumerate(cols) if "__" in c]}
    lv_raw = [c for c in L.ext_cols() if L.my_class(c) == "lvl"]
    rr = []
    for Y in YEARS:
        fit = np.flatnonzero((pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)).to_numpy())
        test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
        for bn, idx in blocks.items():
            lo, hi = X[fit][:, idx].min(0), X[fit][:, idx].max(0)
            out = ((X[test][:, idx] < lo) | (X[test][:, idx] > hi)).mean()
            sd_tr, sd_te = X[fit][:, idx].std(0), X[test][:, idx].std(0)
            rr.append({"шаг": Y, "блок": bn, "вне_диапазона_обучения_%": round(100 * float(out), 2), "медиана_sd_тест/sd_обучение": round(float(np.median(sd_te / np.where(sd_tr > 0, sd_tr, np.nan))), 3)})
        lv = pr[lv_raw].to_numpy(float)
        lo, hi = np.nanmin(lv[fit], 0), np.nanmax(lv[fit], 0)
        out = ((lv[test] < lo) | (lv[test] > hi))
        out = np.where(np.isnan(lv[test]), False, out).mean()
        rr.append({"шаг": Y, "блок": "lv27_уровни_как_есть(из панели)", "вне_диапазона_обучения_%": round(100 * float(out), 2), "медиана_sd_тест/sd_обучение": np.nan})
    r = pd.DataFrame(rr)
    r.to_csv(L.OUT / "G4_diapazon.csv", index=False)
    print(r.pivot_table(index="блок", columns="шаг", values="вне_диапазона_обучения_%").to_string())
    print(r.pivot_table(index="блок", columns="шаг", values="медиана_sd_тест/sd_обучение").to_string())


if __name__ == "__main__":
    main()
