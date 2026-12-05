"""Пункт 1: v0 без заглядывания.
(а) volume снимка = volume features_all (источник) и сравнение с pit_v2/pit_v3 (срез 18:50): входит ли вечерняя сессия;
(б) правило при volume <= 0 / пропуске: сколько строк, v0 = 0; распределение v0; окно t-21…t своей бумаги, до обрезки;
(в) сдвиги -2…+2: v0_t и ln d0_t против НЕЗАВИСИМОГО ряда с датами (MCFTR, data/mcftr_iss.csv: ln|Δ|) и против своей доходности по close; volume_t == volume_{t±1} побитно;
(г) связь v0_t с ln RV_{t+h}: v0 не содержит цель (корреляции < 1, сдвиги).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p1_obem.py -> V17_OBEM.csv, V17_SDVIG_OBEM.csv"""
import numpy as np, pandas as pd
from lib17 import *

LAST_ = pd.Timestamp("2025-12-31")
df = panel()
rows = []
add = lambda name, val: (rows.append(dict(check=name, value=val)), print(name, "=", val, flush=True))

# (а) volume: снимок против источников
def read(path, cols):
    a = pd.read_parquet(path, columns=cols, filters=[("date", "<=", LAST_)])
    a["date"] = pd.to_datetime(a["date"])
    return a

try:
    fa = read(R / "moex_volatility/data/features/features_all.parquet", ["date", "ticker", "volume", "rv"])
    m = df[["date", "ticker", "volume", "rv"]].merge(fa, on=["date", "ticker"], how="left", suffixes=("", "_fa"), validate="one_to_one")
    add("снимок: volume != volume features_all (строк из %d; NaN = NaN равны)" % len(m), int((~((m.volume == m.volume_fa) | (m.volume.isna() & m.volume_fa.isna()))).sum()))
except Exception as e:
    add("features_all недоступен", str(e)[:80])
for nm, pth in (("pit_v2", "data/regen/features_pit_v2.parquet"), ("pit_v3", "data/regen/features_pit_v3.parquet")):
    try:
        pq = read(R / pth, ["date", "ticker", "volume", "rv"])
    except Exception as e:
        add(nm + " недоступен", str(e)[:80])
        continue
    m = df[["date", "ticker", "volume", "rv"]].merge(pq, on=["date", "ticker"], suffixes=("", "_p"), validate="one_to_one")
    m["yr"] = m["date"].dt.year
    eq_v = np.isclose(m.volume, m.volume_p, rtol=1e-9, equal_nan=True)
    eq_r = np.isclose(m.rv, m.rv_p, rtol=1e-9, equal_nan=True)
    pre = m["date"] < pd.Timestamp("2020-06-22")
    add(f"{nm}: доля строк с равным volume до 22.06.2020 / после", f"{eq_v[pre].mean():.4f} / {eq_v[~pre].mean():.4f}")
    add(f"{nm}: доля строк с равным rv до 22.06.2020 / после", f"{eq_r[pre].mean():.4f} / {eq_r[~pre].mean():.4f}")
    post = ~pre & ~eq_v & (m.volume_p > 0)
    add(f"{nm}: после 22.06.2020 медиана volume_снимка / volume_{nm} (где различаются)", float((m.volume[post] / m.volume_p[post]).median()))
    add(f"{nm}: строк после 22.06.2020 из", int((~pre).sum()))

# (б) правило и распределение v0
v = df["volume"]
add("строк в панели (≤ 31.12.2025)", len(df))
add("volume = NaN", int(v.isna().sum()))
add("volume <= 0", int((v <= 0).sum()))
add("volume > 0, но среднее окна <= 0 или NaN", int(((v > 0) & ~(df["v0"].ne(0))).sum() - ((v > 0) & (df["v0"] == 0)).sum()))
add("строк с v0 == 0 (правило: volume ≤ 0/NaN или v0 ровно 0)", int((df["v0"] == 0).sum()))
add("из них volume > 0 (v0 = 0 случайно: объём ровно равен среднему)", int(((df["v0"] == 0) & (v > 0)).sum()))
by = df.assign(bad=(v.isna() | (v <= 0))).groupby("ticker")["bad"].sum()
add("строки с volume NaN/<=0 по бумагам (ненулевые)", {k: int(x) for k, x in by.items() if x})
q = df["v0"].quantile([0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1]).round(3).to_dict()
add("квантили v0", q)
add("|v0| > 3 (строк)", int((df["v0"].abs() > 3).sum()))
ir = df[(df["ticker"] == "IRAO") & (df["date"] >= "2015-01-15") & (df["date"] <= "2015-02-25")]
add("IRAO 15.01–25.02.2015: min / max v0", (float(ir["v0"].min()), float(ir["v0"].max())))
add("доля строк с v0 > 0 (не должна быть сильно ≠ 0,5)", float((df["v0"] > 0).mean()))
add("первые строки бумаги: v0 при единственном дне окна = 0 (строк, где окно из 1 дня)", int(df.groupby("ticker").head(1)["v0"].eq(0).sum()))

# (в) volume_t == volume_{t±1} побитно
eq1 = eq_1 = n = 0
for t, g in df.groupby("ticker", sort=False):
    x = g["volume"].to_numpy(float)
    ok = np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (x[:-1] > 0)
    eq1 += int((x[:-1][ok] == x[1:][ok]).sum())
    n += int(ok.sum())
add("пар (t, t+1): volume_t == volume_{t+1} побитно (из)", f"{eq1} из {n}")

# сдвиги против MCFTR (ln|Δ|, независимые даты 2022–2025) и против своей доходности
mc = pd.read_csv(R / "data/mcftr_iss.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
mc["lr"] = np.log(np.abs(np.log(mc["close"] / mc["close"].shift(1))) + 1e-8)
pos = {d: i for i, d in enumerate(mc["date"])}
res = []
for k in (-2, -1, 0, 1, 2):
    cv, cd, cr = [], [], []
    for t, g in df[df["date"] >= "2022-01-01"].groupby("ticker", sort=False):
        i = g["date"].map(pos)
        idx = i.fillna(-10**6).astype(int).to_numpy() + k
        valid = i.notna().to_numpy() & (idx >= 0) & (idx < len(mc))
        x = np.full(len(g), np.nan)
        x[valid] = mc["lr"].to_numpy()[idx[valid]]
        fin = np.isfinite(x) & np.isfinite(g["v0"].to_numpy())
        if fin.sum() > 50:
            cv.append(np.corrcoef(g["v0"].to_numpy()[fin], x[fin])[0, 1])
            cd.append(np.corrcoef(np.log(g["d0"].to_numpy(float)[fin] + 1e-12), x[fin])[0, 1])
    # своя доходность по close (строки бумаги): |ln(close_{i+k}/close_{i+k-1})|
    for t, g in df.groupby("ticker", sort=False):
        c = g["close"].to_numpy(float)
        r = np.log(np.abs(np.log(c[1:] / c[:-1])) + 1e-8)
        r = np.concatenate([[np.nan], r])
        xs = np.roll(r, -k)
        if k > 0:
            xs[-k:] = np.nan
        if k < 0:
            xs[:-k] = np.nan
        fin = np.isfinite(xs) & np.isfinite(g["v0"].to_numpy()) & (g["date"] >= "2016-01-01").to_numpy()
        cr.append(np.corrcoef(g["v0"].to_numpy()[fin], xs[fin])[0, 1])
    res.append(dict(k=k, corr_v0_MCFTR_2022_25=float(np.mean(cv)), corr_lnd0_MCFTR_2022_25=float(np.mean(cd)), corr_v0_own_absret=float(np.mean(cr))))
S = pd.DataFrame(res)
S.to_csv("V17_SDVIG_OBEM.csv", index=False)
print(S.to_string())
# v0_t против ln RV_{t+h}: не содержит цель
cc = {}
for h in (0, 1, 5):
    c = []
    for t, g in df.groupby("ticker", sort=False):
        y = np.log(g["rv"].shift(-h).to_numpy(float) + EPS)
        fin = np.isfinite(y) & np.isfinite(g["v0"].to_numpy())
        c.append(np.corrcoef(g["v0"].to_numpy()[fin], y[fin])[0, 1])
    cc[h] = (round(float(np.mean(c)), 4), round(float(np.min(c)), 4), round(float(np.max(c)), 4))
add("corr(v0_t, ln RV_{t+h}) среднее/min/max по бумагам, h=0,1,5", cc)
pd.DataFrame(rows).to_csv("V17_OBEM.csv", index=False)
