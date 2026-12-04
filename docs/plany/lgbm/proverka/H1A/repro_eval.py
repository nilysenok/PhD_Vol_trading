"""G4: независимая оценка таблицы 2×2 и контроля (е) по сохранённым рядам автора. Свой QLIKE, свой M17, свой DM (NW лаг 1, Бартлетт, ddof=1,
односторонний «кандидат лучше»), свой p контроля. Без импорта lgbm_h1a и common.evalq/stats."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
D = Path("data/regen/gl3v_lgbm/h1a")
SEEDS = (42, 43, 44)
YEARS = range(2017, 2022)


def rd(p):
    x = pd.read_parquet(p)
    x["date"] = pd.to_datetime(x["date"])
    return x.sort_values(["date", "ticker"]).reset_index(drop=True)


def geo(fr):
    lf = np.mean([np.log(f["f"].to_numpy()) for f in fr], axis=0)
    return fr[0][["date", "ticker", "rv"]].assign(f=np.exp(lf))


def qlike(rv, f):
    r = rv / f
    return r - np.log(r) - 1


def m17(df, years=YEARS):
    d = df[df["date"].dt.year.isin(list(years))]
    return d.groupby("ticker")["q"].mean()


def lrv(x, lag):
    v = np.var(x, ddof=1)
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1)
    return v


def dm_p1(base, cand):
    d = (base["q"] - cand["q"]).groupby(base["date"]).mean().sort_index().to_numpy()
    t = d.mean() / np.sqrt(lrv(d, 1) / len(d))
    return float(sps.norm.sf(t)), float(t)


def attach(df):
    df = df.copy()
    df["q"] = qlike(df["rv"].to_numpy(), df["f"].to_numpy())
    return df


def check_keys(a, b):
    assert (a["date"].values == b["date"].values).all() and (a["ticker"].values == b["ticker"].values).all()
    assert np.allclose(a["rv"], b["rv"], rtol=1e-9, atol=0)


base = {s: rd(D / f"BASE.s{s}.parquet") for s in SEEDS}
saved = {s: rd(EXT / f"data/regen/gl3v/T3/T3c2.RG4.h1.s{s}.parquet") for s in SEEDS}
print("база автора = сохранённый F2f: max|Δ ln f| по зёрнам:",
      [float(np.max(np.abs(np.log(base[s]["f"].to_numpy()) - np.log(saved[s]["f"].to_numpy())))) for s in SEEDS],
      " (число строк", len(base[42]), ")")
Bg = attach(geo([base[s] for s in SEEDS]))
mb = m17(Bg)
print(f"M17 базы (гео-среднее зёрен): {mb.mean():.6f}")
cfgs = {"VOL": "+ объём", "RNG": "+ диапазон", "BOTH": "+ оба"}
res = {}
for c, name in cfgs.items():
    ser = {s: rd(D / f"{c}.s{s}.parquet") for s in SEEDS}
    for s in SEEDS:
        check_keys(base[s], ser[s])
    Cg = attach(geo([ser[s] for s in SEEDS]))
    check_keys(Bg, Cg)
    mc = m17(Cg)
    gain = (1 - mc.mean() / mb.mean()) * 100
    yg = [(1 - m17(Cg, [y]).mean() / m17(Bg, [y]).mean()) * 100 for y in YEARS]
    tb = int((mc < mb).sum())
    sg = [(1 - m17(attach(ser[s])).mean() / m17(attach(base[s])).mean()) * 100 for s in SEEDS]
    p, t = dm_p1(Bg, Cg)
    res[c] = dict(m17=mc.mean(), gain=gain, yg=yg, tb=tb, sg=sg, p=p, t=t)
    print(f"{name}: M17 {mc.mean():.6f} эффект {gain:+.3f}% годы {' / '.join(f'{g:+.2f}' for g in yg)} "
          f"лет>0 {sum(g > 0 for g in yg)} худший {min(yg):+.2f} бумаг {tb}/17 зёрна {' / '.join(f'{g:+.2f}' for g in sg)} DM p1 {p:.3g} t {t:.2f}")
print(f"«оба» против лучшей одиночной: {(1 - res['BOTH']['m17'] / min(res['VOL']['m17'], res['RNG']['m17'])) * 100:+.3f}%")
# контроль (е)
for grp, cfg, key in (("VOL", "CVOL", "+ объём"), ("BOTH", "CBOTH", "+ оба")):
    b42 = attach(base[42])
    mb42 = m17(b42).mean()
    real = (1 - m17(attach(rd(D / f"{grp}.s42.parquet"))).mean() / mb42) * 100
    ctl = []
    for i in range(20):
        x = rd(D / f"{cfg}{i:02d}.s42.parquet")
        check_keys(base[42], x)
        ctl.append((1 - m17(attach(x)).mean() / mb42) * 100)
    p = (1 + sum(g >= real for g in ctl)) / 21
    print(f"контроль {key}: реальный s42 {real:+.3f}%  контроль min {min(ctl):+.3f} мед {np.median(ctl):+.3f} max {max(ctl):+.3f}  p={p:.4f}")
# сверка с функциями автора (после независимого счёта): max |Δ| по числам таблицы 2×2 и p DM
from models_v2.gl3v.lgbm_h1a import metrics as AM

ab = {s: AM.read(D / f"BASE.s{s}.parquet") for s in SEEDS}
mx, mp = 0.0, 0.0
for c in cfgs:
    ac = AM.compare(ab, {s: AM.read(D / f"{c}.s{s}.parquet") for s in SEEDS})
    r = res[c]
    mx = max(mx, abs(ac["m17"] - r["m17"]), abs(ac["gain"] - r["gain"]), max(abs(a - b) for a, b in zip(ac["year_gain"], r["yg"])),
             max(abs(ac["seed_gain"][s] - g) for s, g in zip(SEEDS, r["sg"])))
    mp = max(mp, abs(ac["p_dm"] - r["p"]))
    assert ac["tickers_better"] == r["tb"]
print(f"max |Δ| автор − проверяющий: М17, эффект, годы, зёрна {mx:.2e}; p DM {mp:.2e}; число бумаг совпало")
