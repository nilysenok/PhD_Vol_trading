"""VERIFY_C8: ядро проверки (свой код; модули models_v2/gl3v/t4c8, t4c7, stat не импортируются).

Заимствован только приём чтения рядов из VERIFY_R6/w1_core.py (тоже независимый проверяющий): ряды FIX читаются по путям манифеста.
QLIKE = y/f - ln(y/f) - 1; М17 = среднее по бумагам среднего по датам; окно 2017-01-01 … 2025-12-31 (full) и t+ <= 2021-12-31 (dev); строки y <= 0 исключены.
Данные >= 2026-03-02 не читаются: панель режется date < 2026-03-01, ряды full — окном.
"""
import hashlib
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[4]
G = R / "data/regen/gl3v"
T4 = G / "T4"
OT = R / "docs/otchety/gl3v"
BEG, DEV_END, END = pd.Timestamp("2017-01-01"), pd.Timestamp("2021-12-31"), pd.Timestamp("2025-12-31")
TK = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
FIX = {h: json.load(open(OT / f"FIX/FIX_h{h}.json", encoding="utf-8")) for h in (1, 5, 22)}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def rd(p):
    d = pd.read_parquet(p if Path(str(p)).is_absolute() else R / p)
    d["date"] = pd.to_datetime(d["date"])
    return d


_PANEL = {}


def panel_h(h):
    """date, ticker, rv, tp = дата бумаги через h сессий (читается date < 2026-03-01)."""
    if h not in _PANEL:
        d = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"],
                            filters=[("date", "<", pd.Timestamp("2026-03-01"))])
        d["date"] = pd.to_datetime(d["date"])
        d = d[d.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
        d["tp"] = d.groupby("ticker").date.shift(-h)
        _PANEL[h] = d
    return _PANEL[h]


def kl1(d, lag=0):
    """КЛ1 (свой код): c_d = exp(var(ln(rv/f) по парам tp <= d [+lag сессий — только для мутанта])/2), пар >= 60, иначе 1."""
    g = d[(d.rv > 0) & (d.f > 0)]
    o = np.argsort(g.tp.to_numpy(), kind="stable")
    tps = g.tp.to_numpy()[o]
    e = np.log(g.rv.to_numpy() / g.f.to_numpy())[o]
    dd = d.date.to_numpy()
    if lag:
        dd = dd + np.timedelta64(lag, "D")
    k = np.searchsorted(tps, dd, side="right")
    cs, cs2 = np.r_[0, np.cumsum(e)], np.r_[0, np.cumsum(e * e)]
    n = np.maximum(k, 2).astype(float)
    var = np.maximum((cs2[k] - cs[k] ** 2 / n) / (n - 1), 0)
    return np.where(k >= 60, np.exp(var / 2), 1.0)


def _rawfile(p, h, cal=False):
    d = rd(G / p)
    if "rv" not in d:
        d = d.rename(columns={"y": "rv"})
    if "f" not in d:
        d = d.rename(columns={"F": "f"})
    return d[["date", "ticker", "rv", "f"]]


def raw_lnf(files_by_seed, h, kl=False, lag=0):
    """Среднее ln F по зёрнам; files_by_seed — список групп путей (внутри группы склейка dev + full). kl — применить КЛ1 (по зерну, по парам tp <= d).
    -> DataFrame date, ticker, rv, tp, lnf (tp из панели)."""
    P = panel_h(h)[["date", "ticker", "tp"]]
    fs, base = [], None
    for grp in files_by_seed:
        d = pd.concat([_rawfile(p, h) for p in grp], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
        d = d.drop_duplicates(["date", "ticker"])
        d = d.merge(P, on=["date", "ticker"], how="left")
        d = d[d.tp.notna() & (d.date >= BEG)].reset_index(drop=True)
        f = d.f.to_numpy(float)
        if kl:
            f = f * kl1(d, lag)
        fs.append(np.log(f))
        b = d[["date", "ticker", "rv", "tp"]]
        if base is None:
            base = b
        else:
            assert (b.date.to_numpy() == base.date.to_numpy()).all() and (b.ticker.to_numpy() == base.ticker.to_numpy()).all()
    return base.assign(lnf=np.mean(fs, axis=0)).reset_index(drop=True)


def kal_lnf(path):
    """Файл KAL (калиброванный): ln F = среднее ln f_s*; rv, tp из файла."""
    d = rd(G / path)
    sc = sorted(c for c in d.columns if c.startswith("f_s") and c[3:].isdigit())
    return d[["date", "ticker", "rv", "tp"]].assign(lnf=np.log(d[sc].to_numpy(float)).mean(axis=1)).reset_index(drop=True)


def inner(parts, names, ycheck=True):
    """Внутреннее соединение рядов по (date, ticker); parts — DataFrame с lnf; -> date, ticker, y, tp + ln-столбцы names; y сверяется между частями."""
    o = parts[0][["date", "ticker", "rv", "tp"]].rename(columns={"rv": "y"}).assign(**{names[0]: parts[0].lnf.to_numpy()})
    for p, n in zip(parts[1:], names[1:]):
        o = o.merge(p[["date", "ticker", "rv", "lnf"]].rename(columns={"lnf": n, "rv": "rv_" + n}), on=["date", "ticker"], how="inner")
        if ycheck:
            assert np.allclose(o.y, o["rv_" + n], rtol=1e-9), f"факт не совпал: {n}"
        o = o.drop(columns="rv_" + n)
    return o.sort_values(["date", "ticker"]).reset_index(drop=True)


def window(d, scope):
    """dev: date и t+ <= 2021-12-31; full: date <= 2025-12-31 и t+ <= 2026-02-27; y > 0."""
    if scope == "dev":
        m = (d.date <= DEV_END) & (d.tp <= DEV_END)
    else:
        m = (d.date <= END) & (d.tp <= pd.Timestamp("2026-02-27"))
    return d[m & (d.y > 0) & (d.date >= BEG)].reset_index(drop=True)


def arr_sha(d, col="lnf"):
    """sha256 ряда: байты float64 ln F в порядке (date, ticker) без ключей (представление проверяющего)."""
    d = d.sort_values(["date", "ticker"])
    return sha_bytes(np.ascontiguousarray(d[col].to_numpy("<f8")).tobytes())


# ---------- метрики ----------
def qlike_ln(y, lnf):
    r = np.log(y) - lnf
    return np.exp(r) - r - 1


def m17_of(d, lnf="lnf", mask=None):
    """М17 и D1 по кадру с date, ticker, y и ln-прогнозом."""
    x = d if mask is None else d[mask]
    q = qlike_ln(x.y.to_numpy(float), x[lnf].to_numpy(float))
    t = pd.DataFrame({"ticker": x.ticker.to_numpy(), "year": x.date.dt.year.to_numpy(), "q": q})
    return float(t.groupby("ticker").q.mean().mean()), float(t.groupby("year").q.mean().mean())


def dt_series(a, b, ya="y"):
    """D_t = sum_i (q_b - q_a)/(17 n_i); > 0 — a лучше. a, b — кадры date, ticker, q; на общих ключах."""
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"))
    ni = m.groupby("ticker").size()
    assert len(ni) == 17
    m["w"] = (m.q_b - m.q_a) / (17 * m.ticker.map(ni))
    return m.groupby("date").w.sum().sort_index(), m


def dm_hln(D, h):
    x = D.to_numpy()
    T = len(x)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    e = x - x.mean()
    v = (e @ e) / T
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    dm = x.mean() / math.sqrt(v / T)
    hln = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return hln, float(1 - stats.t.cdf(hln, T - 1)), T, L


def boot_p(D, h, rng, B=9999):
    """Стационарный бутстрап Политиса–Романо по датам, средняя длина max(22, 2h), циркулярно; p = (1 + #{D*-D >= D})/(B+1)."""
    x = D.to_numpy()
    T = len(x)
    bl = max(22, 2 * h)
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < 1.0 / bl
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    mb = x[idx].mean(axis=1)
    xm = x.mean()
    return (1 + int(np.sum(mb - xm >= xm))) / (B + 1)


def holm(p, m=9):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (m - r)))
        adj[i] = run
    return adj


# ---------- FIX ----------
def exact(h, model):
    r = [v for v in FIX[h]["versions"] if v["model"] == model and v["role"] == "exact"]
    assert len(r) == 1, (h, model)
    return r[0]


def full_files(v):
    s = list(v["series"])
    a = [p for p in s if "/KAL/" in p and ".full." in p]
    if a:
        return a
    a = [p for p in s if ".full." in p.split("/")[-1]]
    if a:
        return a
    return [p for p in s if "dev" not in p.split("/")[-1]]


def load_exact(v):
    """-> (base DataFrame date, ticker, rv; список массивов f по зёрнам). Сырые КЛ1-ряды (T3S2.R2) — КЛ1 своим кодом."""
    h = v["h"]
    if v["series_id"] == "T3S2.R2":
        groups = {}
        for p in v["series"]:
            groups.setdefault(re.search(r"s(\d+)\.parquet$", p).group(1), []).append(p)
        P = panel_h(h)[["date", "ticker", "tp"]]
        fs, base = [], None
        for s in sorted(groups):
            d = pd.concat([_rawfile(R / p, h) for p in groups[s]], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
            assert not d.duplicated(["date", "ticker"]).any()
            d = d.merge(P, on=["date", "ticker"], how="left", validate="1:1")
            assert d.tp.notna().all()
            fs.append((d.f * kl1(d)).to_numpy())
            b = d[["date", "ticker", "rv"]]
            base = b if base is None else base
        return base.reset_index(drop=True), fs
    files = full_files(v)
    ds = [rd(p) for p in files]
    for i, d in enumerate(ds):
        if "rv" not in d and "y" in d:
            ds[i] = d.rename(columns={"y": "rv"})
    d0 = ds[0]
    base = d0[["date", "ticker", "rv"]].reset_index(drop=True)
    if len(ds) > 1:
        col = "F" if "F" in d0 else "f"
        for d in ds:
            assert (d.date.to_numpy() == d0.date.to_numpy()).all() and (d.ticker.to_numpy() == d0.ticker.to_numpy()).all()
        return base, [d[col].to_numpy() for d in ds]
    sc = [c for c in d0.columns if c.startswith("f_s")]
    if sc:
        return base, [d0[c].to_numpy() for c in sc]
    return base, [d0["f" if "f" in d0 else "F"].to_numpy()]


def exact_loss(v):
    """Кадр date, ticker, y, q (зёрна усредняются в потерях), окно full, y > 0."""
    base, fs = load_exact(v)
    y = base.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    b = base.assign(y=y, q=q)
    b = b[(b.date >= BEG) & (b.date <= END) & (b.y > 0)]
    assert not b.duplicated(["date", "ticker"]).any()
    return b[["date", "ticker", "y", "q"]].reset_index(drop=True), v
