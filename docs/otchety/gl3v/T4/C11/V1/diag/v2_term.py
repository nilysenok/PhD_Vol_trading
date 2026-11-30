"""G4: шум цели h22 и структура горизонтов (dev, потолок/просмотр (71)).

1. Оракулы (знают будущее; никогда не прогноз, (71)): O1 — среднее RV строк бумаги t⁺−10…t⁺+10 без самой t⁺ (локальный
   уровень в окрестности цели, только строки dev-панели); O2 — среднее RV за [d+1, d+22] (средняя месяца, «шкала С»);
   O3 — HS22 с множителем mean(y/F) по (бумага, год) в выборке (идеальный уровень).
2. Каждый ряд как прогноз y22: М17, смещение mean ln(y/F), наклон MZ (внутри бумаги) ln y на ln F.
3. Сжатие к уровню: наклон (ln F − lrvy) на (lrvm − lrvy) внутри бумаги у прогноза и у факта ln y22.
4. Смещение mean ln(y/F) и М17 по годам для M22, P5, HS22, lk1, gru.
"""
import sys

import numpy as np
import pandas as pd
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
ly = np.log(y)
tk = f["ticker"].to_numpy()

# --- 1. оракулы: строки панели dev (те же, что ключ, + хвост до 2021-12-30)
p = V.K.panel()[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
p["rv"] = p["rv"].where(p["rv"] > 0)
g = p.groupby("ticker", sort=False)["rv"]
s21 = g.transform(lambda s: s.rolling(21, center=True, min_periods=11).sum())
c21 = g.transform(lambda s: s.rolling(21, center=True, min_periods=11).count())
p["o1"] = (s21 - p["rv"]) / (c21 - 1)
p["yc"] = g.transform(lambda s: s.rolling(22).mean().shift(-22))
o1 = f[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(p[["date", "ticker", "o1"]], on=["date", "ticker"], how="left")["o1"]
o2 = f[["date", "ticker"]].merge(p[["date", "ticker", "yc"]], on=["date", "ticker"], how="left")["yc"]
hs = f["HS22"].to_numpy()
mult = pd.Series(y / np.exp(hs)).groupby([tk, f["year"].to_numpy()]).transform("mean").to_numpy()
orc = {"O1 локальный уровень t⁺±10 (без t⁺)": np.log(o1.to_numpy()), "O2 среднее RV [d+1, d+22]": np.log(o2.to_numpy()),
       "O3 HS22 × идеальный уровень (бумага, год)": hs + np.log(mult)}
print("## 1. Оракулы (dev; знают будущее; не прогноз)")
for k, v in orc.items():
    ok = np.isfinite(v)
    print(f"{k}: М17 {V.m17(f, V.qlike(y, v), ok):.4f} (строк {ok.sum()}); HS22 на тех же строках {V.m17(f, V.qlike(y, hs), ok):.4f}")

# --- 2. ряды как прогноз y22
names = ["lk", "lk1", "j1b", "M22", "HS22", "P5", "c5", "H1", "c1", "gru", "gru_raw", "lstm"]


def within(a, b):
    """Наклон МНК внутри бумаги a на b."""
    A = pd.Series(a).groupby(tk).transform(lambda s: s - s.mean()).to_numpy()
    B = pd.Series(b).groupby(tk).transform(lambda s: s - s.mean()).to_numpy()
    return float(np.sum(A * B) / np.sum(B * B))


print("\n## 2. Ряды как прогноз y22 (dev): М17, смещение mean ln(y/F), наклон MZ (внутри бумаги), sd ln F, sd шага")
lrvm, lrvy = f["lrvm"].to_numpy(), f["lrvy"].to_numpy()
true_b = within(ly - lrvy, lrvm - lrvy)
for n in names:
    v = f[n].to_numpy()
    st = pd.Series(v).groupby(tk).diff().abs().groupby(tk).mean().mean()
    print(f"{n:8s} М17 {V.m17(f, V.qlike(y, v)):.4f} | смещ {np.mean(ly - v):+.3f} | MZ b {within(ly, v):.3f} | "
          f"сжатие к году {within(v - lrvy, lrvm - lrvy):.3f} (факт {true_b:.3f}) | sd {pd.Series(v).groupby(tk).std().mean():.3f} | шаг {st:.3f}")

print("\n## 3. Память факта ln y22 (внутри бумаги, МНК в выборке, потолок): веса lrv0, lrvw, lrvm, lrvq, lrvy")
X = f[["lrv0", "lrvw", "lrvm", "lrvq", "lrvy"]].to_numpy()
Xc = pd.DataFrame(X).groupby(tk).transform(lambda s: s - s.mean()).to_numpy()
yc_ = pd.Series(ly).groupby(tk).transform(lambda s: s - s.mean()).to_numpy()
b = np.linalg.lstsq(Xc, yc_, rcond=None)[0]
print("веса:", np.round(b, 3), "сумма", round(float(b.sum()), 3))
for n in ("M22", "P5", "lk1", "gru"):
    v = pd.Series(f[n].to_numpy()).groupby(tk).transform(lambda s: s - s.mean()).to_numpy()
    print(f"  {n}: веса прогноза на те же регрессоры", np.round(np.linalg.lstsq(Xc, v, rcond=None)[0], 3))

print("\n## 4. По годам: смещение mean ln(y/F) / М17")
for n in ("M22", "P5", "HS22", "lk", "lk1", "gru"):
    v = f[n].to_numpy()
    out = []
    for yr in sorted(f["year"].unique()):
        m = (f["year"] == yr).to_numpy()
        out.append(f"{yr}: {np.mean(ly[m] - v[m]):+.3f} / {V.m17(f, V.qlike(y, v), m):.3f}")
    print(f"{n:6s}", " | ".join(out))

print("\n## 5. Доля потерь: 2020 и месяцы 2020-02…04 в сумме QLIKE (М17-свёртка не аддитивна; доли — по сумме строк)")
for n in ("M22", "HS22", "P5", "lk1"):
    q = V.qlike(y, f[n].to_numpy())
    m20 = (f["year"] == 2020).to_numpy()
    mm = f["date"].dt.to_period("M").astype(str).isin(["2020-02", "2020-03"]).to_numpy()
    print(f"{n:5s} сумма {q.sum():.0f}; 2020 {q[m20].sum() / q.sum():.2f}; даты 2020-02…03 {q[mm].sum() / q.sum():.2f}; "
          f"200 худших строк {np.sort(q)[-200:].sum() / q.sum():.2f}")
print("OK v2")
sys.exit(0)
