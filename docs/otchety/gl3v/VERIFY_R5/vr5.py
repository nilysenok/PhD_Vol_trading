"""Р5-VER5: общий читатель рядов и панели (свой код проверяющего, модули авторов не импортируются).

Читаются: ряды `data/regen/gl3v/*` и панель `moex_volatility/data/features/features_all.parquet` — только строки с датой <= 2025-12-31
(для dev-ключей — <= 2021-12-31). Манифесты FIX читаются как данные (список файлов версии).
"""
import json

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
LAST = pd.Timestamp("2025-12-31")
DEVEND = pd.Timestamp("2021-12-31")
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
OUT = ROOT + "docs/otchety/gl3v/VERIFY_R5/"


def rd(path, cols=None, last=LAST):
    d = pd.read_parquet(ROOT + path if not path.startswith("/") else path, columns=cols, filters=[("date", "<=", last)])
    d["date"] = pd.to_datetime(d["date"])
    return d[(d["date"] <= last) & (d["date"].dt.year >= 2017)] if last >= pd.Timestamp("2017-01-01") else d


def seed_frames(path):
    """Файл ряда -> список кадров (date,ticker,rv,f) по зёрнам: столбцы f_s0,f_s1,... иначе один кадр (f|F)."""
    d = pd.read_parquet(ROOT + path, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] <= LAST) & (d["date"].dt.year >= 2017)]
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    seeds = sorted(c for c in d.columns if c.startswith("f_s") and c[3:].isdigit())
    cols = seeds if len(seeds) >= 2 else [next(c for c in ("f_s0", "f", "F", "rv_pred") if c in d.columns)]
    return [d.rename(columns={rv: "rv", c: "f"})[["date", "ticker", "rv", "f"]].reset_index(drop=True) for c in cols]


def fix_exact(h):
    """Версии «exact» манифеста FIX_h{h}: {имя: (series_id, kl, файлы-full)}; правило файлов: КЛ != KL0 -> файл KAL .full.; иначе файлы не из KAL."""
    d = json.load(open(ROOT + f"docs/otchety/gl3v/FIX/FIX_h{h}.json", encoding="utf-8"))
    out = {}
    for v in d["versions"]:
        if "exact" not in v["r4"]["roles"]:
            continue
        ser = list(v["series"])
        files = [p for p in ser if "/KAL/" in p and ".full." in p] if v["kl"] != "KL0" else []
        files = files or [p for p in ser if "/KAL/" not in p]
        files = [p.replace(".h22.s0.", ".full.h22.s0.") if p.endswith("T3c3.F3.h22.s0.parquet") else p for p in files]
        out[v["model"]] = (v["series_id"], v["kl"], files, v["numbers"])
    return out


def component(files):
    """Компонент по списку файлов: lnF (геом. среднее зёрен) и L-столбцы не нужны — вернуть (date,ticker,rv, lnF, [список кадров зёрен])."""
    frames = [f for p in files for f in seed_frames(p)]
    frames = [f[f["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True) for f in frames]
    base = frames[0][["date", "ticker", "rv"]].copy()
    lns = []
    for f in frames:
        assert len(f) == len(base) and (f["date"].values == base["date"].values).all() and (f["ticker"].values == base["ticker"].values).all(), "ключи зёрен"
        lns.append(np.log(f["f"].to_numpy(float)))
    base["lnF"] = np.mean(lns, axis=0)
    base["Lseeds"] = list(np.column_stack([np.exp(np.log(f["rv"].to_numpy(float)) - l) - (np.log(f["rv"].to_numpy(float)) - l) - 1 for f, l in zip(frames, lns)]))
    base["Lmean"] = [float(np.mean(x)) for x in base["Lseeds"]]
    return base


def hybrid_h1():
    d = rd("data/regen/gl3v/T4/T4C4K.full_h1.parquet", ["date", "ticker", "rv", "f_F"]).rename(columns={"f_F": "f"})
    d = d[d["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    d["lnF"] = np.log(d["f"].to_numpy(float))
    return d[["date", "ticker", "rv", "lnF"]]


def dev_keys(h):
    """Ключи (date,ticker) строгого dev: дата >= 2017, tp (дата t+h по порядку строк бумаги в панели) <= 2021-12-31, цель rv(t+h) > 0."""
    P = pd.read_parquet(ROOT + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"], filters=[("date", "<=", DEVEND)])
    P["date"] = pd.to_datetime(P["date"])
    P = P[P["ticker"].isin(TICKERS) & (P["date"] <= DEVEND)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tp"] = g["date"].shift(-h)
    P["y"] = g["rv"].shift(-h)
    P = P[P["tp"].notna() & (P["tp"] <= DEVEND) & (P["y"] > 0) & (P["date"].dt.year >= 2017)]
    return pd.MultiIndex.from_frame(P[["date", "ticker"]])


# ---- QLIKE / М17 -------------------------------------------------------------------------------------------------
def qlike(lnrv, lnf):
    x = lnrv - lnf
    return np.exp(x) - x - 1.0


def row_w(tickers):
    u, inv, cnt = np.unique(tickers, return_inverse=True, return_counts=True)
    assert len(u) == 17
    return 1.0 / (17 * cnt[inv])


def m17_of(lnrv, lnf, tickers):
    return float(np.sum(row_w(tickers) * qlike(lnrv, lnf)))
