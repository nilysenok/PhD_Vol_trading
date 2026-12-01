"""REB: тест 2019 — срез 2019 рядов (маршрут A: ряды T2019/*.parquet; маршрут B: срез исходных рядов версии)."""
import json
import os

import numpy as np
import pandas as pd

import reb_lib as L

T19 = L.ROOT + "data/regen/gl3v/T2019/"


def units():
    with open(L.GL + "TAB/T2019/T2019_FIX_SNAP.json", encoding="utf-8") as f:
        u = json.load(f)["units"]
    return {(x["id"], x["h"]): x for x in u}


def year_slice(seeds, year=2019):
    return [s[s["date"].dt.year == year] for s in seeds]


def route_a(uid, h):
    p = T19 + "%s_h%d.parquet" % (uid, h)
    df = pd.read_parquet(p)
    fc = [c for c in df.columns if c.startswith("f_s")]
    return [pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "y": df["rv"].astype("float64"),
                          "f": df[c].astype("float64")}) for c in fc]


def route_b(unit):
    files = list(unit["series"])
    h = unit["h"]
    kl = unit["kl"]
    use = [f for f in files if ".dev." not in f]
    kal = [f for f in use if "/KAL/" in f]
    if kal:
        use = kal
    first = pd.read_parquet(L.ROOT + use[0]).columns.tolist()
    if "f_s0" in first:
        df = pd.concat([pd.read_parquet(L.ROOT + f) for f in use]).drop_duplicates(["date", "ticker"], keep="last")
        fc = [c for c in df.columns if c.startswith("f_s")]
        return [pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "y": df["rv"].astype("float64"),
                              "f": df[c].astype("float64")}) for c in fc]
    by = {}
    for f in use:
        by.setdefault(L._seed_of(f), []).append(f)
    out = []
    for sd, fl in sorted(by.items()):
        df = pd.concat([pd.read_parquet(L.ROOT + f) for f in fl]).drop_duplicates(["date", "ticker"], keep="last")
        if "lnf" in df.columns:
            s = pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "y": df["y"].astype("float64"),
                              "f": np.exp(df["lnf"].astype("float64"))})
            calibrated = False
        elif "F0" in df.columns:
            s = pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "y": df["y"].astype("float64"),
                              "f": df["F0"].astype("float64")})
            calibrated = False
        else:
            s = pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "y": df["rv"].astype("float64"),
                              "f": df["f"].astype("float64")})
            calibrated = "c" in df.columns
        if kl == "KL1" and not calibrated:
            s = L._apply_kl1(s, h)
        elif kl not in ("KL0", "KL1") and not calibrated:
            raise ValueError("КЛ %s не реализована (%s)" % (kl, unit["id"]))
        out.append(s)
    return out


def m17_2019(seeds):
    lf = L.loss_frame(year_slice(seeds))
    return L.m17(lf), len(lf)


def m7_2019(model, h):
    seeds, _f = L.load_m7(model, h)
    return m17_2019(seeds)
