"""П2/П3 проверки: концентрация потери по датам, бутстрап без худших дат, чувствительность бутстрапа к схеме. Только чтение рядов (через pickle L_l6)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import v2_boot as VB
import vlib as V

SP = VB.SP
OUT = Path(__file__).parent.parent
L = pd.read_pickle(SP / "L_l6.pkl")
n_i = L.groupby("ticker")["a"].transform("size")
L = L.assign(c=L["a"] / (n_i * 17))  # вклад строки в М17 (Σ по всем строкам = М17)
M = V.m17_of(L)
assert abs(L["c"].sum() - M) < 1e-12
dc = L.groupby("date")["c"].sum().sort_values(ascending=False)
cum = dc.cumsum() / M
print("дат всего", len(dc), "М17", M)
k50 = int((cum < 0.5).sum() + 1)
print("дат до 50 % М17:", k50, "до 25 %:", int((cum < 0.25).sum() + 1), "до 75 %:", int((cum < 0.75).sum() + 1), "до 90 %:", int((cum < 0.9).sum() + 1))
top = dc.head(k50)
print("половина набрана за", k50, "дат; диапазон дат", top.index.min().date(), top.index.max().date())
print("по месяцам (число дат из топ-%d):" % k50, top.groupby(top.index.to_period("M")).size().to_dict())
print("топ-10 дат:", [(d.date().isoformat(), round(v, 4), round(c, 3)) for (d, v), c in zip(dc.head(10).items(), cum.head(10))])
# альтернативная «сумма потерь строк» (пул, без весов бумаг)
dr = L.groupby("date")["a"].sum().sort_values(ascending=False)
cr = dr.cumsum() / dr.sum()
print("пул строк: дат до 50 %:", int((cr < 0.5).sum() + 1), "строк всего", len(L))
# доля дат 2022 в топе
print("в топ-k50 дат 2022 года:", int((top.index.year == 2022).sum()), "из", k50)
rows = [{"item": "dates_to_half_M17", "value": k50}, {"item": "n_dates", "value": len(dc)}, {"item": "n_dates_2022", "value": int((dc.index.year == 2022).sum())}]
# без худших k дат: точка и бутстрап блок 44 (все остальные даты — исходный порядок, блоки циркулярны по оставшимся датам)
worst = list(dc.index)
for k in (0, 1, 2, 3, 5, 10, 22):
    X = L[~L["date"].isin(worst[:k])]
    x = VB.run_dates(X, 44)
    s = VB.summ(x)
    print(f"без {k:2d} худших дат: М17 точка {V.m17_of(X):.4f} доля≥1.1 {100*s['share']:.1f}% медиана {s['p50']:.4f} p95 {s['p95']:.4f}", flush=True)
    rows.append({"item": f"without_worst_{k}", "m17_point": V.m17_of(X), "share": s["share"], "p50": s["p50"], "p95": s["p95"]})
print("худшие 5:", [d.date().isoformat() for d in worst[:5]])


# чувствительность схемы бутстрапа
def run_strat(X, block, n=VB.B, seed=VB.SEED):
    """Стратификация по годам: внутри каждого года — стационарный блочный бутстрап дат того же числа; состав лет фиксирован."""
    A, P, dates, _ = V.wide(X)
    yr = pd.DatetimeIndex(dates).year.values
    rng = np.random.default_rng(seed)
    tot_A, tot_P = np.zeros((n, A.shape[1])), np.zeros((n, A.shape[1]))
    for y in np.unique(yr):
        pos = np.where(yr == y)[0]
        idx = pos[VB.stationary(len(pos), block, n, rng)]
        for i in range(n):
            w = np.bincount(idx[i], minlength=len(A)).astype(float)
            tot_A[i] += w @ A
            tot_P[i] += w @ P
    return (tot_A / tot_P).mean(axis=1)


def run_indep(X, block, n=VB.B, seed=VB.SEED):
    """Каждая бумага ресэмплируется своими датами независимо (поперечная зависимость разрушена)."""
    A, P, dates, tick = V.wide(X)
    T = len(A)
    rng = np.random.default_rng(seed)
    res = np.zeros((n, A.shape[1]))
    for j in range(A.shape[1]):
        idx = VB.stationary(T, block, n, rng)
        res[:, j] = [(A[r, j].sum() / P[r, j].sum()) for r in idx]
    return res.mean(axis=1)


for nm, f in (("стратификация по годам (состав лет фиксирован)", run_strat), ("бумаги независимо (без поперечной зависимости)", run_indep)):
    x = f(L, 44)
    s = VB.summ(x)
    print(f"{nm}: доля≥1.1 {100*s['share']:.1f}% p05 {s['p05']:.4f} p50 {s['p50']:.4f} p95 {s['p95']:.4f}", flush=True)
    rows.append({"item": nm, "share": s["share"], "p05": s["p05"], "p50": s["p50"], "p95": s["p95"]})
pd.DataFrame(rows).to_csv(OUT / "V22_DATES.csv", index=False)
dc.head(40).rename("vklad_M17").to_csv(OUT / "V22_DATES_TOP40.csv")
