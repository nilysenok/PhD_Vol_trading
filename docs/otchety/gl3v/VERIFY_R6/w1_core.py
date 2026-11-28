"""Р5-VER6: ядро проверки (свой код, модули gl3v не импортируются; снимок TAB3 не читается — роли берутся прямо из FIX/FIX_h*.json).

QLIKE = y/f - ln(y/f) - 1; М17 = среднее по бумагам среднего по датам; зёрна усредняются в потерях;
окно: даты прогноза 2017-01-01 … 2025-12-31, строки rv <= 0 исключены (Д4). Данные >= 2026-03-02 не читаются:
ряды full содержат даты до 2026-02-27 и режутся окном; цель 2026 не используется.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[4]
G = R / "data/regen/gl3v"
OT = R / "docs/otchety/gl3v"
TAB = OT / "TAB"
FIG = OT / "FIG"
BEG, END = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")
FIX = {h: json.load(open(OT / f"FIX/FIX_h{h}.json", encoding="utf-8")) for h in (1, 5, 22)}
M7N = {"GJR-GARCH": "GJRZ", "LSTM": "LSTM", "GRU": "GRU"}


def rd(p):
    d = pd.read_parquet(R / p)
    d["date"] = pd.to_datetime(d["date"])
    return d


def full_files(v):
    """Файлы окна full версии из манифеста: KAL.*.full -> '.full.' -> всё, кроме dev."""
    s = list(v["series"])
    a = [p for p in s if "/KAL/" in p and ".full." in p]
    if a:
        return a
    a = [p for p in s if ".full." in p.split("/")[-1]]
    if a:
        return a
    return [p for p in s if "dev" not in p.split("/")[-1]]


def series(files):
    ds = [rd(p) for p in files]
    for i, d in enumerate(ds):
        if "rv" not in d and "y" in d:
            ds[i] = d.rename(columns={"y": "rv"})
    d0 = ds[0]
    base = d0[["date", "ticker", "rv"]].reset_index(drop=True)
    if len(ds) > 1:
        col = "F" if "F" in d0 else "f"
        for d in ds:
            assert (d.date.to_numpy() == d0.date.to_numpy()).all() and (d.ticker.to_numpy() == d0.ticker.to_numpy()).all(), files
        return base, [d[col].to_numpy() for d in ds]
    sc = [c for c in d0.columns if c.startswith("f_s")]
    if sc:
        return base, [d0[c].to_numpy() for c in sc]
    return base, [d0["f" if "f" in d0 else "F"].to_numpy()]


TK = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
RAW_KL1 = {"T2S2.D1", "T3S2.R2", "US.L4"}   # в манифесте ряды сырые, КЛ1 применяется при чтении (свой код)


def panel_h(h):
    """RV панели с датой закрытия цели tp = дата строки + h сессий бумаги (чтение только date < 2026-03-01)."""
    d = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"],
                        filters=[("date", "<", pd.Timestamp("2026-03-01"))])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
    d["tp"] = d.groupby("ticker").date.shift(-h)
    return d


def kl1(d):
    """КЛ1: c_d = exp(var(ln(rv/f) по закрытым парам tp <= d)/2), пар >= 60, иначе 1 (свой код)."""
    g = d[(d.rv > 0) & (d.f > 0)]
    o = np.argsort(g.tp.to_numpy(), kind="stable")
    tps = g.tp.to_numpy()[o]
    e = np.log(g.rv.to_numpy() / g.f.to_numpy())[o]
    k = np.searchsorted(tps, d.date.to_numpy(), side="right")
    cs, cs2 = np.r_[0, np.cumsum(e)], np.r_[0, np.cumsum(e * e)]
    n = np.maximum(k, 2).astype(float)
    var = np.maximum((cs2[k] - cs[k] ** 2 / n) / (n - 1), 0)
    return np.where(k >= 60, np.exp(var / 2), 1.0)


def load_raw_kl1(v):
    import re
    h = v["h"]
    P = panel_h(h)
    groups = {}
    for p in v["series"]:
        m = re.search(r"s(\d+)\.parquet$", p)
        groups.setdefault(m.group(1), []).append(p)
    fs, base = [], None
    for s in sorted(groups):
        d = pd.concat([rd(p) for p in groups[s]], ignore_index=True)
        if "rv" not in d:
            d = d.rename(columns={"y": "rv"})
        if "f" not in d:
            d = d.rename(columns={"F": "f"})
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        assert not d.duplicated(["date", "ticker"]).any()
        d = d.merge(P[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="1:1")
        assert d.tp.notna().all()
        fs.append((d.f * kl1(d)).to_numpy())
        b = d[["date", "ticker", "rv"]]
        if base is None:
            base = b
        else:
            assert (b.date.to_numpy() == base.date.to_numpy()).all() and (b.ticker.to_numpy() == base.ticker.to_numpy()).all()
    return base.reset_index(drop=True), fs


def ver(h, sid, kl=None):
    for v in FIX[h]["versions"]:
        if v["series_id"] == sid and (kl is None or v["kl"] == kl):
            return v
    raise KeyError((h, sid, kl))


def rec(h, model):
    r = [v for v in FIX[h]["versions"] if v["model"] == model and v["recommended"]]
    assert len(r) == 1, (h, model, [v["series_id"] for v in r])
    return r[0]


def exact(h, model):
    r = [v for v in FIX[h]["versions"] if v["model"] == model and v["role"] == "exact"]
    assert len(r) == 1, (h, model, [v["series_id"] for v in r])
    return r[0]


def load_ver(v):
    if v["series_id"] in RAW_KL1:
        return load_raw_kl1(v)
    return series(full_files(v))


def load_m7(model, h):
    return series([f"data/regen/gl3v/M7/M7-{M7N[model]}-full_h{h}.parquet"])


def load_hyb(h):
    """Гибрид: h1 — T4C4K.full_h1 (f_F); h5 — резерв HAR-C (рекомендованная); h22 — резерв LightGBM (рекомендованная)."""
    if h == 1:
        d = rd("data/regen/gl3v/T4/T4C4K.full_h1.parquet")
        return d[["date", "ticker", "rv"]].reset_index(drop=True), [d["f_F"].to_numpy()]
    return load_ver(rec(5, "HAR-C")) if h == 5 else load_ver(rec(22, "LightGBM"))


def loss_frame(base, fs):
    y = base.rv.to_numpy()
    for f in fs:
        assert np.isfinite(f).all() and (f > 0).all()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    se = np.mean([(y - f) ** 2 for f in fs], axis=0)
    ae = np.mean([np.abs(y - f) for f in fs], axis=0)
    b = base.copy()
    b["q"], b["se"], b["ae"] = q, se, ae
    b = b[(b.date >= BEG) & (b.date <= END) & (b.rv > 0)]
    assert not b.duplicated(["date", "ticker"]).any(), "дубли ключа"
    return b.reset_index(drop=True)


def m17(b):
    return float(b.groupby("ticker").q.mean().mean())


def pool(b):
    return float(b.q.mean())


def d1(b):
    return float(b.groupby(b.date.dt.year).q.mean().mean())


def keys(b):
    return pd.MultiIndex.from_frame(b[["date", "ticker"]])


def common_keys(frames):
    k = keys(frames[0])
    for f in frames[1:]:
        k = k.intersection(keys(f))
    return k


def restrict(b, k):
    return b[keys(b).isin(k)].reset_index(drop=True)


def check_rv(frames, k):
    ref = frames[0].set_index(["date", "ticker"]).rv.loc[k].to_numpy()
    for f in frames[1:]:
        assert np.allclose(f.set_index(["date", "ticker"]).rv.loc[k].to_numpy(), ref, rtol=1e-9), "факт не совпал"


def num(x):
    s = str(x).replace(",", ".").replace("−", "-").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


if __name__ == "__main__":
    # самопроверка: М17 каждой версии на своих ключах против m17_full_cal манифеста
    bad = 0
    for h in (1, 5, 22):
        for v in FIX[h]["versions"]:
            b, fs = load_ver(v)
            lf = loss_frame(b, fs)
            mine, man = m17(lf), v["m17_full_cal"]
            ok = abs(mine - man) < 6e-4 * max(1, man)
            bad += not ok
            print(h, v["series_id"], v["kl"], "мой М17", round(mine, 6), "манифест", round(man, 6), "ок" if ok else "РАСХ", "n", len(lf), "файлов", len(full_files(v)))
    print("расхождений с манифестом:", bad)
