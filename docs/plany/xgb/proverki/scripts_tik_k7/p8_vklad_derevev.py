"""Пункт 8: вклад деревьев — выбранная версия против справки без деревьев (T18gp_0, та же форма и та же строка окон) на dev / full / 2019 / без 2022; число бумаг, где версия лучше; парный DM (Ньюи–Уэст, лаг max(5, h−1)).
Запас по условию 2019: порог (h5 0,3741; h22 0,4555 — литерально; точные 0,374111 / 0,455467) минус 2019 версии. -> VK7_VKLAD_DM.csv. Запуск: python3 -W ignore p8_vklad_derevev.py"""
import math
from scipy import stats
from libk7 import *

PAIRS = {5: ("T12_20v100", "T2c30"), 22: ("T19u25", "T2a")}
TH = {5: (0.3741, 0.374111384550772), 22: (0.4555, 0.4554671879566368)}


def nw(x, lag):
    x = np.asarray(x, float)
    T = len(x)
    xc = x - x.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    return v


rows = []
for h, (st, form) in PAIRS.items():
    A = loss_form(load_stage(st, h), form)
    B = loss_form(load_stage("T18gp_0", h), form)
    M = A[["ticker", "date", "tdate", "year", "L"]].merge(B[["ticker", "date", "L"]], on=["ticker", "date"], suffixes=("_v", "_0"))
    assert len(M) == len(A) == len(B)
    wins_ = {"dev": M[(M["year"] <= 2021) & (M["tdate"] <= D_END)], "full": M, "2019": M[M["year"] == 2019], "full_bez_2022": M[M["year"] != 2022]}
    for w, S in wins_.items():
        T = S.groupby("ticker")[["L_v", "L_0"]].mean()
        d = (S["L_v"] - S["L_0"]).groupby(S["date"]).mean().sort_index().to_numpy()
        lag = max(5, h - 1)
        z = d.mean() / math.sqrt(nw(d, lag) / len(d))
        rows.append(dict(h=h, version=f"{st}·{form}", okno=w, m17_version=T["L_v"].mean(), m17_bez_derevev=T["L_0"].mean(), raznost=T["L_v"].mean() - T["L_0"].mean(),
                         pct=(T["L_v"].mean() / T["L_0"].mean() - 1) * 100, n_bumag_luchshe=int((T["L_v"] < T["L_0"]).sum()), dm=z, p=float(2 * stats.norm.sf(abs(z)))))
    y19 = [r for r in rows if r["h"] == h and r["okno"] == "2019"][0]["m17_version"]
    rows.append(dict(h=h, version=f"{st}·{form}", okno="zapas_2019_do_poroga", m17_version=y19, m17_bez_derevev=TH[h][0], raznost=TH[h][0] - y19, pct=(TH[h][0] - y19) / TH[h][0] * 100,
                     n_bumag_luchshe=-1, dm=TH[h][1] - y19, p=float("nan")))
V = pd.DataFrame(rows)
V.to_csv(OUT / "VK7_VKLAD_DM.csv", index=False)
pd.set_option("display.width", 250)
print(V.round(5).to_string())
