"""full 2017–2025 и 2022–2025: свои ряды вариантов на кадрах full (кадры автора — только вход данных), своя значимость (131) против сильнейшей самостоятельной."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
import own as O
import sigown as SG
from models_v2.gl3v.t4abl import frames as FR  # только вход данных full
from models_v2.gl3v.stat import final_rows as RW, series as S  # только загрузка рядов самостоятельных моделей (снимок R10)

T4 = O.T4
SNAP = json.loads((O.ROOT / "docs/otchety/gl3v/STAT/INPUTS/final_FIX.json").read_text(encoding="utf-8"))
fam = SG.family_rows()
only = sys.argv[1:]  # необязательно: ограничить горизонты


def fill(x, base):
    return np.where(np.isnan(x), base, x)


def f5c(p, hh):
    return (2.0 * np.asarray(p, float) + np.asarray(hh, float)) / 3.0


def h1_series(fr, joint):
    d, tp, y = np.asarray(fr["d"], "datetime64[ns]"), np.asarray(fr["tp"], "datetime64[ns]"), np.asarray(fr["y"], float)
    tk, x13, p5 = np.asarray(fr["tk"]), np.asarray(fr["x13"], float), np.asarray(fr["p5"], float)
    anc = {"hh": np.asarray(fr["b0"], float), "B": np.asarray(fr["lb0"], float), "N": np.asarray(fr["llin"], float),
           "L": 0.5 * np.asarray(fr["f2f"], float) + 0.5 * np.asarray(fr["llin"], float), "J": np.asarray(fr["lk"], float)}
    yrs = range(2017, 2026)

    def run(anchor="hh", drop=(), ell5=True, trees=True):
        off = anc[anchor]
        if not trees:
            return off.copy()
        cols = [c for c in O.HG if c not in set(drop)]
        X = x13[:, [O.HG.index(c) for c in cols]]
        if ell5:
            X = np.column_stack([X, p5 - off])
        return O.walk_trees(d, tp, tk, y, off, X, 1, yrs) if X.shape[1] else off.copy()

    S_ = {"BASE": run(), "T0": run(trees=False), "L0": run(ell5=False)}
    for g, cols in O.GROUPS.items():
        S_[g] = run(drop=tuple(cols))
    for c in O.HG:
        S_["F_" + c] = run(drop=(c,))
    for k, a in (("A_B", "B"), ("A_N", "N"), ("A_L", "L"), ("A_J", "J")):
        S_[k] = run(anchor=a)
    S_["JOINT"] = run(drop=joint)
    return S_


def h5_series(fr):
    f0, l4, hh = (np.asarray(fr[k], float) for k in ("f0", "l4", "hh"))
    f0r, l4r = np.asarray(fr["f0raw"], float), np.asarray(fr["l4raw"], float)
    p5s = 0.5 * f0 + 0.5 * l4
    g = lambda n: np.asarray(fr["h1_" + n], float)  # noqa: E731
    return {"BASE": f5c(p5s, hh), "X_HH": p5s.copy(), "X_F0": f5c(l4, hh), "X_L": f5c(f0, hh), "KL_F0": f5c(0.5 * f0r + 0.5 * l4, hh), "KL_L": f5c(0.5 * f0 + 0.5 * l4r, hh),
            "HH_B": f5c(p5s, fill(g("lb0"), hh)), "HH_N": f5c(p5s, fill(g("llin"), hh)), "HH_D": f5c(p5s, fill(0.5 * g("f2f") + 0.5 * g("llin"), hh)), "HH_J": f5c(p5s, fill(g("lk"), hh))}


def h22_series(fr):
    xk, lf3, p = (np.asarray(fr[k], float) for k in ("xkc", "lf3", "p5s"))
    f0, l4, f0r, l4r = (np.asarray(fr[k], float) for k in ("f0", "l4", "f0raw", "l4raw"))
    mix = lambda q: (2.0 * (0.5 * xk + 0.5 * lf3) + q) / 3.0  # noqa: E731
    return {"BASE": mix(p), "X_P5": 0.5 * xk + 0.5 * lf3, "X_X": (2.0 * lf3 + p) / 3.0, "X_L": (2.0 * xk + p) / 3.0, "P_F0": mix(fill(f0, p)), "P_L": mix(fill(l4, p)),
            "KL_F0": mix(fill(0.5 * f0r + 0.5 * l4, p)), "KL_L": mix(fill(0.5 * f0 + 0.5 * l4r, p))}


dev = pd.read_csv(HERE / "V_H1_DEV.csv")
joint = tuple(r.id[2:] for r in dev.itertuples() if r.id.startswith("F_") and r.cls == "кандидат")
rows = []
for h in (1, 5, 22):
    if only and str(h) not in only:
        continue
    t0 = time.time()
    fr = FR.frame(h, "full")
    V = {1: lambda: h1_series(fr, joint), 5: lambda: h5_series(fr), 22: lambda: h22_series(fr)}[h]()
    stored = pd.read_parquet(T4 / f"T4ABLH{h}.full_h{h}.parquet")
    key = fr["key"][["date", "ticker"]].copy()
    key["date"] = pd.to_datetime(key["date"])
    st = key.merge(stored.assign(date=lambda x: pd.to_datetime(x["date"])), on=["date", "ticker"], how="left", validate="one_to_one")
    assert len(st) == len(key) and st["lnf_BASE"].notna().all()
    y = np.asarray(fr["y"], float)
    tp = pd.to_datetime(stored["tp"])
    oos = stored[(stored["y"] > 0) & (pd.to_datetime(stored["date"]).dt.year.between(2017, 2025)) & (tp >= pd.Timestamp("2022-01-01"))]
    oos_keys = pd.MultiIndex.from_frame(oos[["date", "ticker"]].assign(date=lambda x: pd.to_datetime(x["date"])))
    snap_ctx = S.use_snapshot(SNAP)
    snap_ctx.__enter__()
    bases = {m: RW.base_frames(h, m, "full", "exact")[0] for m in SG.MODELS}
    print(f"h{h}: данные и базы загружены за {time.time() - t0:.1f} с", flush=True)
    res = {}
    for vid, v in V.items():
        bit = bool(np.array_equal(O.bits(v), O.bits(st["lnf_" + vid].to_numpy(float)))) if ("lnf_" + vid) in st else None
        md = float(np.nanmax(np.abs(v - st["lnf_" + vid].to_numpy(float)))) if ("lnf_" + vid) in st else None
        df = pd.DataFrame({"date": key["date"], "ticker": key["ticker"], "rv": y, "f": np.exp(v)})
        r = SG.evaluate(h, df, oos_keys, bases, fam)
        res[vid] = r
        rows.append(dict(h=h, id=vid, bit_vs_author_full=bit, maxdiff_author_full=md, strongest=r["strongest"], m17_full=r["m17"], m17_oos=r["m17_oos"], p_holm=r["p_holm"], p_boot=r["p_boot"],
                         p_holm_oos=r["p_holm_oos"], full_yes=r["full_yes"], oos_yes=r["oos_yes"]))
        print(h, vid, "bit", bit, round(time.time() - t0, 1), flush=True)
    snap_ctx.__exit__(None, None, None)
    base = res["BASE"]
    for rw in rows:
        if rw["h"] == h:
            v = res[rw["id"]]
            rw["gate_ok"] = not ((base["full_yes"] and not v["full_yes"]) or (base["oos_yes"] and not v["oos_yes"]))
    # сверка с сохранённой значимостью автора
    sj = json.loads((T4 / f"T4ABLH{h}.sig_h{h}.json").read_text(encoding="utf-8"))
    for rw in rows:
        if rw["h"] == h:
            a = sj["rows"][rw["id"]]
            rw["auth_p_holm"] = a["by_base"][a["strongest"] if "strongest" in a else sj["strongest"]]["p_holm"]
            rw["auth_p_boot"] = a["by_base"][sj["strongest"]]["p_boot"]
            rw["auth_p_holm_oos"] = a["by_base"][sj["strongest"]]["p_holm_oos"]
            rw["auth_full_yes"], rw["auth_oos_yes"], rw["auth_gate_ok"] = a["full_yes"], a["oos_yes"], a["gate"]["ok"]
R = pd.DataFrame(rows)
pd.set_option("display.width", 300)
print(R.round(5).to_string())
R.to_csv(HERE / f"V_FULL{''.join(only)}.csv", index=False)
