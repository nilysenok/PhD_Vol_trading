"""K3 п. 3 — предоценка механизмов без цели y (только прогнозы и RV до d): где деревья LightGBM расходятся с ядром HAR-C
и что меняет монотонность (MON) на h22; тот же профиль у канала L h5 (`T3S2.R2` + КЛ1) — для ступени MON-h5.

Ни одна потеря (QLIKE) новой ступени здесь не считается: ряда MON-h5 нет, а потери известных рядов h22 уже напечатаны в
`k3_cmp.py`. Состояние бумаги дня d — PIT-ранг ln RV^m_d среди её прошлых значений (с 2014-06, даты < d).
Выход: stdout и `diag/out/k3_mech.txt`.
"""
import sys

import numpy as np
import pandas as pd

import k3_common as K

sys.path.insert(0, str(K.ROOT))
from models_v2.gl3v.t4c7 import inputs as c7in  # noqa: E402

lines = []


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


p = pd.read_parquet(K.ROOT / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
p["date"] = pd.to_datetime(p["date"])
p = p[(p["date"] <= K.DEV_END) & (p["rv"] > 0)].sort_values(["ticker", "date"]).reset_index(drop=True)
p["lm"] = np.log(p.groupby("ticker")["rv"].transform(lambda s: s.rolling(22).mean()))


def pit_rank(g: pd.Series) -> np.ndarray:
    v = g.to_numpy()
    r = np.full(len(v), np.nan)
    for i in range(len(v)):
        past = v[:i][~np.isnan(v[:i])]
        if len(past) >= 120 and not np.isnan(v[i]):
            r[i] = (past < v[i]).mean() if v[i] <= past.max() else 1.01
    return r


p["rk"] = p.groupby("ticker", group_keys=False)["lm"].apply(lambda g: pd.Series(pit_rank(g), index=g.index))
BINS = [(-1, 0.5, "ранг < 0,5"), (0.5, 0.8, "0,5–0,8"), (0.8, 0.95, "0,8–0,95"), (0.95, 1.0001, "0,95–1 (внутри опоры)"),
        (1.0001, 9, "выше максимума истории")]


def profile(fr: pd.DataFrame, cols: dict, title: str) -> None:
    fr = fr.merge(p[["date", "ticker", "rk"]], on=["date", "ticker"], how="left", validate="one_to_one")
    out(f"### {title}: строк {len(fr)}, без ранга {int(fr['rk'].isna().sum())}")
    for lo, hi, nm in BINS:
        m = (fr["rk"] >= lo) & (fr["rk"] < hi)
        cells = "; ".join(f"{k} ср. {fr.loc[m, v].mean():+.3f} (|·| p90 {fr.loc[m, v].abs().quantile(0.9):.3f})" for k, v in cols.items())
        out(f"  {nm:24s} строк {int(m.sum()):5d}: {cells}")
    for wnm, lo, hi in (("весна 2020 (d 02…04)", "2020-02-01", "2020-04-30"), ("2018-04", "2018-04-01", "2018-04-30"),
                        ("остальной dev", None, None)):
        if lo:
            m = (fr["date"] >= lo) & (fr["date"] <= hi)
        else:
            m = ~(((fr["date"] >= "2020-02-01") & (fr["date"] <= "2020-04-30")) | ((fr["date"] >= "2018-04-01") & (fr["date"] <= "2018-04-30")))
        out(f"  {wnm:24s} строк {int(m.sum()):5d}: " + "; ".join(f"{k} ср. {fr.loc[m, v].mean():+.3f}" for k, v in cols.items()))


# h22: L = F3, K = HAR-C h22 (ядро C7), MON — геом. зёрен T3c11.M22
f22 = c7in.frame(22, "dev")[["date", "ticker", "lk", "lx", "ll"]]
f22["date"] = pd.to_datetime(f22["date"])
mon = K._seeds("T3c11.M22").rename("lmon").reset_index()
f22 = f22.merge(mon, on=["date", "ticker"], how="left", validate="one_to_one")
f22["gapL"] = f22["ll"] - f22["lk"]
f22["gapX"] = f22["lx"] - f22["lk"]
f22["dMON"] = f22["lmon"] - f22["ll"]
f22["gapMON"] = f22["lmon"] - f22["lk"]
profile(f22, {"L−K": "gapL", "X−K": "gapX", "MON−L": "dMON", "MON−K": "gapMON"}, "h22 (ln, без y)")
c = np.corrcoef(f22["dMON"], -f22["gapL"])[0, 1]
b = np.polyfit(-f22["gapL"], f22["dMON"], 1)[0]
out(f"  связь MON−L с K−L по всем строкам: корр. {c:.3f}, наклон {b:.3f}")
sp = (f22["date"] >= "2020-02-01") & (f22["date"] <= "2020-04-30")
out(f"  весной 2020: корр. {np.corrcoef(f22.loc[sp, 'dMON'], -f22.loc[sp, 'gapL'])[0, 1]:.3f}, "
    f"наклон {np.polyfit(-f22.loc[sp, 'gapL'], f22.loc[sp, 'dMON'], 1)[0]:.3f}")
out(f"  std(MON−L) по всем строкам {f22['dMON'].std():.3f}; весной 2020 {f22.loc[sp, 'dMON'].std():.3f}; вне весны 2020 {f22.loc[~sp, 'dMON'].std():.3f}")

# h5: K = HAR-C + КЛ1 (F⁰), L = T3S2.R2 + КЛ1, X = T2U.Kv.r2 + КЛ1
out("")
f5 = c7in.frame(5, "dev")[["date", "ticker", "lk", "lx", "ll"]]
f5["date"] = pd.to_datetime(f5["date"])
f5["gapL"] = f5["ll"] - f5["lk"]
f5["gapX"] = f5["lx"] - f5["lk"]
profile(f5, {"L−K": "gapL", "X−K": "gapX"}, "h5 (ln, без y)")
out(f"  std(L−K) h5 весной 2020 {f5.loc[(f5['date'] >= '2020-02-01') & (f5['date'] <= '2020-04-30'), 'gapL'].std():.3f}; "
    f"h22 весной 2020 {f22.loc[sp, 'gapL'].std():.3f}")

# Обратный отклик (то, что снимает монотонность): строки, где недельный уровень RV бумаги вырос сильно (верхний дециль
# Δ ln RV^w между соседними строками бумаги), а прогноз ряда упал. Ядро HAR-C монотонно по построению — ориентир.
out("")
out("### обратный отклик: доля ΔlnF < 0 и среднее ΔlnF при Δ ln RV^w в верхнем дециле (по бумаге, соседние строки кадра)")
p["lw"] = np.log(p.groupby("ticker")["rv"].transform(lambda s: s.rolling(5).mean()))


def inverse(fr: pd.DataFrame, cols: dict, title: str) -> None:
    fr = fr.merge(p[["date", "ticker", "lw"]], on=["date", "ticker"], how="left", validate="one_to_one")
    fr = fr.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = fr.groupby("ticker")
    dx = g["lw"].diff()
    thr = dx.quantile(0.9)
    top = dx > thr
    cells = []
    for k, v in cols.items():
        dF = g[v].diff()
        cells.append(f"{k}: доля < 0 {float((dF[top] < 0).mean()):.3f}, ср. ΔlnF {float(dF[top].mean()):+.3f}, "
                     f"ср. ΔlnF вне дециля {float(dF[~top & dx.notna()].mean()):+.4f}")
    out(f"  {title} (порог Δ ln RV^w {thr:.3f}, строк {int(top.sum())}): " + " | ".join(cells))


inverse(f22, {"K (HAR-C)": "lk", "L (F3)": "ll", "MON": "lmon", "X (T2S2.K3)": "lx"}, "h22")
inverse(f5, {"K (HAR-C+КЛ1)": "lk", "L (T3S2.R2+КЛ1)": "ll", "X (T2U.Kv.r2+КЛ1)": "lx"}, "h5")
f1 = c7in.frame(1, "dev")[["date", "ticker", "lk", "lx", "ll"]]
f1["date"] = pd.to_datetime(f1["date"])
inverse(f1, {"K (HAR-J+КЛ1)": "lk", "L (T3c5.F2f)": "ll", "X (T2-FULL+КЛ2)": "lx"}, "h1")

# Арифметический пул вместо геометрического (несмещённость среднего при QLIKE): величина поправки ln AM − ln GM без y
out("")
out("### ln AM − ln GM (≈ ½ взвешенной дисперсии ln компонент) — величина «страховки по разногласию каналов», без y")
sys.path.insert(0, str(K.ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import c10_common as C10  # noqa: E402

k5 = f5[["date", "ticker"]].copy()
hy5 = C10.hybrids(5, k5)
lhh = 3 * hy5["F5c"] - f5["lk"].to_numpy() - f5["ll"].to_numpy()
am5 = np.log((np.exp(f5["lk"]) + np.exp(f5["ll"]) + np.exp(lhh)) / 3)
g5 = am5 - hy5["F5c"]
am22 = np.log(2 / 3 * (0.5 * np.exp(f22["lx"]) + 0.5 * np.exp(f22["ll"])) + 1 / 3 * np.exp(C10.other_h(5, f22[["date", "ticker"]], "hyb")))
hy22 = C10.hybrids(22, f22[["date", "ticker"]].copy())
g22 = am22 - hy22["HS22"]
for nm, g, fr in (("F5c (h5)", g5, f5), ("HS22 (h22)", np.asarray(g22), f22)):
    s = (fr["date"] >= "2020-02-01") & (fr["date"] <= "2020-04-30")
    out(f"  {nm}: ср. {np.nanmean(g):.4f}, p90 {np.nanquantile(g, 0.9):.4f}, весной 2020 ср. {np.nanmean(g[s.to_numpy()]):.4f}, "
        f"вне весны 2020 ср. {np.nanmean(g[~s.to_numpy()]):.4f}")
K.write_out("k3_mech", lines)
