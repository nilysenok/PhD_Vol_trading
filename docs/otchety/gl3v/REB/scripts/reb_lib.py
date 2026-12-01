"""REB: собственная реализация загрузки рядов и метрик (без tab3/fig4/svod/stat/common/kal).

Определения: TAB/MET_SPEC.md, KAL/PROTOKOL_KAL.md §1, M17/M17.md.
"""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v/"
GL = ROOT + "docs/otchety/gl3v/"
REB = GL + "REB/"
CUT = pd.Timestamp("2025-12-31")          # дата прогноза <= CUT (M17 full)
LIMIT = pd.Timestamp("2026-03-02")        # данные >= LIMIT не читаются
MODELS = ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]
HS = [1, 5, 22]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def snapshot():
    with open(GL + "TAB/TAB3_SNAPSHOT.json", encoding="utf-8") as f:
        return json.load(f)


def manifest(h):
    with open(GL + "FIX/FIX_h%d.json" % h, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- метрики
def qlike_loss(y, f):
    """QLIKE = r - ln r - 1, r = y/f (шкала О)."""
    r = np.asarray(y, dtype="float64") / np.asarray(f, dtype="float64")
    return r - np.log(r) - 1.0


def valid(df):
    return (df["y"] > 0) & (df["f"] > 0) & np.isfinite(df["y"]) & np.isfinite(df["f"])


def window(df, cut=CUT):
    return df[(df["date"] <= cut) & (df["date"] >= pd.Timestamp("2017-01-01"))]


def loss_frame(seeds):
    """seeds: список DataFrame(date,ticker,y,f). Возвращает DataFrame(date,ticker,loss,y,f) —
    потеря усреднена по зёрнам, среднее прогноза по зёрнам (для RMSE/MAE: потери усредняются
    в квадратах/модулях, поэтому храним отдельные столбцы).
    Общие ключи зёрен: пересечение (дата, бумага) с y>0 и f>0 во всех зёрнах."""
    frames = []
    for i, s in enumerate(seeds):
        s = window(s)
        s = s[valid(s)]
        s = s.drop_duplicates(["date", "ticker"], keep="last")
        s = s.set_index(["date", "ticker"])
        frames.append(s)
    idx = frames[0].index
    for s in frames[1:]:
        idx = idx.intersection(s.index)
    y = frames[0].loc[idx, "y"].to_numpy(dtype="float64")
    L = np.zeros(len(idx))
    SQ = np.zeros(len(idx))
    AB = np.zeros(len(idx))
    for s in frames:
        f = s.loc[idx, "f"].to_numpy(dtype="float64")
        ys = s.loc[idx, "y"].to_numpy(dtype="float64")
        L += qlike_loss(ys, f)
        SQ += (ys - f) ** 2
        AB += np.abs(ys - f)
    n = len(frames)
    out = pd.DataFrame({"loss": L / n, "sq": SQ / n, "ab": AB / n, "y": y}, index=idx)
    out = out.reset_index()
    return out


def m17(lf, tickers_expected=17):
    g = lf.groupby("ticker")["loss"].mean()
    if len(g) != tickers_expected:
        raise ValueError("бумаг %d, ожидалось %d" % (len(g), tickers_expected))
    return float(g.mean())


def d1(lf):
    """D1: среднее годовых pooled QLIKE (исходный способ диссертации)."""
    yr = lf["date"].dt.year
    return float(lf.groupby(yr)["loss"].mean().mean())


def rmse_mae(lf):
    """RMSE, MAE x1e4 — пул строк, уровни RV."""
    return 1e4 * float(np.sqrt(lf["sq"].mean())), 1e4 * float(lf["ab"].mean())


def restrict(lf, keys):
    k = pd.MultiIndex.from_frame(lf[["date", "ticker"]])
    return lf[k.isin(keys)].reset_index(drop=True)


def keyset(lf):
    return pd.MultiIndex.from_frame(lf[["date", "ticker"]])


# ---------------------------------------------------------------- КЛ1 (PROTOKOL_KAL §1)
def kl1_factor(df, tp):
    """df: date,ticker,y,f (сырые), tp: Series (date,ticker)->дата цели.
    Множитель на дату d: exp(s^2/2), s^2 = дисперсия (ddof=1) e = ln(y/f) по закрытым парам
    (t+ <= d), все бумаги, y>0, окно расширяющееся с 2017; < 60 закрытых пар -> 1.
    Возвращает массив c для строк df (в их порядке)."""
    d = df.copy()
    d["tp"] = [tp.get((a, b), pd.NaT) for a, b in zip(d["date"], d["ticker"])]
    if d["tp"].isna().any():
        raise ValueError("нет t+ у %d строк" % int(d["tp"].isna().sum()))
    ok = (d["y"] > 0) & (d["f"] > 0)
    e = np.where(ok, np.log(d["y"].to_numpy(dtype="float64") / d["f"].to_numpy(dtype="float64")), np.nan)
    d["e"] = e
    pairs = d[ok].sort_values("tp")
    tps = pairs["tp"].to_numpy()
    ev = pairs["e"].to_numpy(dtype="float64")
    cs = np.concatenate([[0.0], np.cumsum(ev)])
    cq = np.concatenate([[0.0], np.cumsum(ev * ev)])
    dates = np.array(sorted(d["date"].unique()))
    cmap = {}
    for dd in dates:
        k = int(np.searchsorted(tps, np.datetime64(dd), side="right"))
        if k < 60:
            cmap[dd] = 1.0
            continue
        s1 = cs[k]
        s2 = cq[k]
        var = (s2 - s1 * s1 / k) / (k - 1)
        cmap[dd] = float(np.exp(var / 2.0))
    return d["date"].map(cmap).to_numpy(dtype="float64")


_TP = {}


def tp_map(h):
    """Календарь t+ (date,ticker)->tp из рядов с готовым tp (только чтение)."""
    if h in _TP:
        return _TP[h]
    src = {1: "data/regen/gl3v/T1/T1s5.Z.K1E1.KL0.full.h1.parquet",
           5: "data/regen/gl3v/T1/T1S7.h5.Z.E2P6.KL1.full.parquet",
           22: "data/regen/gl3v/UPR8/UPR8.HJ22.N1_full.parquet"}[h]
    df = pd.read_parquet(ROOT + src, columns=["date", "ticker", "tp"])
    _TP[h] = df.set_index(["date", "ticker"])["tp"].to_dict()
    return _TP[h]


# ---------------------------------------------------------------- загрузка версий
def _read(rel):
    df = pd.read_parquet(ROOT + rel)
    return df


def _std(df, ycol, fcol):
    return pd.DataFrame({"date": df["date"], "ticker": df["ticker"],
                         "y": df[ycol].astype("float64"), "f": df[fcol].astype("float64")})


def _seed_of(path):
    m = re.search(r"_s(\d+)\.parquet$", path) or re.search(r"\.s(\d+)\.parquet$", path)
    return m.group(1) if m else "0"


def load_version(h, v):
    """Возвращает список зёрен DataFrame(date,ticker,y,f) с применённой КЛ версии.
    v — запись версии снимка (files, kl)."""
    files = list(v["files"])
    kl = v["kl"]
    cols = {f: list(pd.read_parquet(ROOT + f).columns) for f in files[:1]}
    first = cols[files[0]]
    # KAL.* : калиброванный f_s0 (КЛ уже применена)
    if "f_s0" in first:
        out = []
        df = _read(files[0])
        out.append(_std(df, "rv", "f_s0"))
        return out
    if "F0" in first:
        # сырые зёрна, возможно несколько окон на зерно
        by = {}
        for f in files:
            by.setdefault(_seed_of(f), []).append(f)
        seeds = []
        for sd, fl in sorted(by.items()):
            df = pd.concat([_read(f) for f in fl]).drop_duplicates(["date", "ticker"], keep="last")
            seeds.append(_std(df, "y", "F0"))
        if kl == "KL0":
            return seeds
        if kl != "KL1":
            raise ValueError("КЛ %s не реализована независимо" % kl)
        return [_apply_kl1(s, h) for s in seeds]
    if "rv" in first and "f" in first:
        by = {}
        for f in files:
            if "/T3/" in f and ".full." not in f and re.search(r"\.h\d+\.s\d+\.parquet$", f):
                pass
            by.setdefault(_seed_of(f), []).append(f)
        seeds = []
        for sd, fl in sorted(by.items()):
            df = pd.concat([_read(f) for f in fl]).drop_duplicates(["date", "ticker"], keep="last")
            seeds.append(_std(df, "rv", "f"))
        if kl == "KL1" and "c" not in first and not _already_cal(files):
            seeds = [_apply_kl1(s, h) for s in seeds]
        return seeds
    raise ValueError("неизвестная схема %s" % files[0])


def _already_cal(files):
    return False


def _apply_kl1(s, h):
    s = window(s).reset_index(drop=True)
    c = kl1_factor(s, tp_map(h))
    t = s.copy()
    t["f"] = t["f"].to_numpy() * c
    return t


def load_m7(model, h):
    key = {"GJR-GARCH": "GJR-GARCH", "LSTM": "LSTM", "GRU": "GRU"}[model]
    f = snapshot()["m7"]["%s|%d" % (key, h)][0]
    df = _read(f)
    return [_std(df, "y", "f")], f


def load_hybrid(h):
    sn = snapshot()["hyb_h%d" % h]
    df = _read(sn["files"][0])
    return [pd.DataFrame({"date": df["date"], "ticker": df["ticker"],
                          "y": df["y"].astype("float64"),
                          "f": np.exp(df["lnf"].astype("float64"))})], sn


def rec_version(h, model, snap=None):
    snap = snap or snapshot()
    for v in snap["fix"][str(h)]["versions"]:
        if v["model"] == model and v.get("recommended"):
            return v
    return None


def version_by_id(h, sid, kl=None, snap=None):
    snap = snap or snapshot()
    for v in snap["fix"][str(h)]["versions"]:
        if v["series_id"] == sid and (kl is None or v["kl"] == kl):
            return v
    return None


def fmt(x, d):
    return ("%." + str(d) + "f") % x


def ru(x, d):
    return fmt(x, d).replace(".", ",")
