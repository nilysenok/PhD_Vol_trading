"""Р4-V3: ядро проверки. Загрузка рядов из снимка TAB3, QLIKE (М17, D1, пул), RMSE, MAE. Свой код, модули gl3v не импортируются.

QLIKE = y/f - ln(y/f) - 1; М17 = среднее по бумагам среднего по датам (17 бумаг); зёрна усредняются в потерях (61).
Окно: даты прогноза 2017-01-01 … 2025-12-31 (60), строки rv <= 0 исключены (Д4, 4 строки).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[5]
G = R / "data/regen/gl3v"
TAB = R / "docs/otchety/gl3v/TAB"
END = pd.Timestamp("2025-12-31")
BEG = pd.Timestamp("2017-01-01")
SNAP = json.load(open(TAB / "TAB3_SNAPSHOT.json", encoding="utf-8"))


def rd(p):
    d = pd.read_parquet(R / p)
    d["date"] = pd.to_datetime(d["date"])
    return d


def series(files, model, h):
    """-> (DataFrame date,ticker,rv ; список массивов прогнозов по зёрнам). Прогноз — уже с калибровкой версии."""
    ds = [rd(p) for p in files]
    d0 = ds[0]
    if "y" in d0 and "rv" not in d0:
        d0 = d0.rename(columns={"y": "rv"})
        ds = [d.rename(columns={"y": "rv"}) if "y" in d and "rv" not in d else d for d in ds]
    base = d0[["date", "ticker", "rv"]].reset_index(drop=True)
    if len(ds) > 1:  # зёрна — отдельные файлы
        col = "F" if "F" in ds[0] else "f"
        for d in ds:
            assert (d.date.to_numpy() == d0.date.to_numpy()).all() and (d.ticker.to_numpy() == d0.ticker.to_numpy()).all()
        return base, [d[col].to_numpy() for d in ds]
    d = ds[0]
    sc = [c for c in d.columns if c.startswith("f_s")]
    # KAL.*, T1s.S1: f_sK / f — УЖЕ калиброванный прогноз (c_sK — применённый множитель; проверено сверкой с m17_full_cal)
    if sc:
        return base, [d[c].to_numpy() for c in sc]
    return base, [d["f"].to_numpy()]


TK = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()


def panel_h(h):
    """Панель RV (features_all) с датой закрытия цели tp = дата строки +h сессий бумаги. Чтение — с фильтром date < 2026-03-01."""
    d = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"],
                        filters=[("date", "<", pd.Timestamp("2026-03-01"))])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
    d["tp"] = d.groupby("ticker").date.shift(-h)
    return d


def kl1(d):
    """КЛ1 (свой код): c_d = exp(var(ln(rv/f) по закрытым парам tp <= d)/2), пары >= 60, иначе 1."""
    g = d[(d.rv > 0) & (d.f > 0)]
    o = np.argsort(g.tp.to_numpy(), kind="stable")
    tps = g.tp.to_numpy()[o]
    e = np.log(g.rv.to_numpy() / g.f.to_numpy())[o]
    k = np.searchsorted(tps, d.date.to_numpy(), side="right")
    cs, cs2 = np.r_[0, np.cumsum(e)], np.r_[0, np.cumsum(e * e)]
    n = np.maximum(k, 2).astype(float)
    var = np.maximum((cs2[k] - cs[k] ** 2 / n) / (n - 1), 0)
    return np.where(k >= 60, np.exp(var / 2), 1.0)


def us_l4(h=5):
    """LightGBM h5 рекомендованная US.L4: сырые зёрна + мой КЛ1 на каждом зерне."""
    v = rec(h, "LightGBM")
    P = panel_h(h)
    fs = []
    for p in v["files"]:
        d = rd(p).merge(P[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="1:1")
        assert d.tp.notna().all()
        fs.append((d.f * kl1(d)).to_numpy())
        base = d[["date", "ticker", "rv"]]
    return base.reset_index(drop=True), fs


def ver(h, series_id, kl=None):
    for v in SNAP["fix"][str(h)]["versions"]:
        if v["series_id"] == series_id and (kl is None or v["kl"] == kl):
            return v
    raise KeyError((h, series_id, kl))


def rec(h, model):
    for v in SNAP["fix"][str(h)]["versions"]:
        if v["model"] == model and v["recommended"]:
            return v
    raise KeyError((h, model))


def load_ver(v):
    if v["series_id"] == "US.L4":
        return us_l4(v["h"])
    return series(v["files"], v["model"], v["h"])


def load_m7(model, h):
    return series(SNAP["m7"][f"{model}|{h}"], model, h)


def loss_frame(base, fs):
    """Кадр date,ticker,rv,q (потеря, усреднённая по зёрнам), фильтр окна и rv > 0, без дублей ключа."""
    y = base.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    se = np.mean([(y - f) ** 2 for f in fs], axis=0)
    ae = np.mean([np.abs(y - f) for f in fs], axis=0)
    b = base.copy()
    b["q"], b["se"], b["ae"] = q, se, ae
    b = b[(b.date >= BEG) & (b.date <= END) & (b.rv > 0)]
    return b.drop_duplicates(["date", "ticker"]).reset_index(drop=True)


def m17(b):
    return float(b.groupby("ticker").q.mean().mean())


def pool(b):
    return float(b.q.mean())


def d1(b):
    """Среднее девяти годовых QLIKE (пул строк внутри года)."""
    return float(b.groupby(b.date.dt.year).q.mean().mean())


def ykeys(b):
    return pd.MultiIndex.from_frame(b[["date", "ticker"]])


def common_keys(frames):
    k = ykeys(frames[0])
    for f in frames[1:]:
        k = k.intersection(ykeys(f))
    return k


def restrict(b, keys):
    return b[ykeys(b).isin(keys)].reset_index(drop=True)


def check_rv(frames, keys):
    ref = frames[0].set_index(["date", "ticker"]).rv.loc[keys].to_numpy()
    for f in frames[1:]:
        assert np.allclose(f.set_index(["date", "ticker"]).rv.loc[keys].to_numpy(), ref, rtol=1e-9), "факт не совпал"


if __name__ == "__main__":
    # самопроверка: рекомендованные версии на своих ключах против m17_full_cal снимка
    for h in (1, 5, 22):
        for v in SNAP["fix"][str(h)]["versions"]:
            b, fs = load_ver(v)
            lf = loss_frame(b, fs)
            print(h, v["series_id"], v["kl"], "мой М17 (свои ключи, окно ≤2025):", round(m17(lf), 6), " снимок:", round(v["m17_full_cal"], 6), "n", len(lf))
