"""G8: готовность построителя к full — только код и синтетика (full не считается, бары и строки после 2021-12-30 не читаются).
Показывает на синтетике, что делают vol.volume_feats и rng.lx_feats при: пропуске дат (остановка торгов), V = 0 / NaN, дне с < 42 барами,
сессии выходного дня, смене числа баров. Плюс статические факты о границах dev в guard.py."""
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard, rng, vol

# ---- объём: пропуск 17 торговых дат (остановка), нулевой объём, объём после остановки в 10 раз выше
d_all = pd.bdate_range("2021-10-01", periods=120)
v = np.full(len(d_all), 1000.0)
panel_full = pd.DataFrame({"date": d_all, "ticker": "A", "volume": v})
gap = d_all[60:77]                                    # 17 дат нет в панели вообще
p = panel_full[~panel_full["date"].isin(gap)].reset_index(drop=True)
p.loc[p["date"] >= d_all[77], "volume"] = 10000.0     # после остановки объём ×10
p.loc[p["date"] == d_all[90], "volume"] = 0.0
f = vol.volume_feats(p).set_index("date")
first_after = d_all[77]
print("объём, первый день после остановки: vol20 =", round(float(f.loc[first_after, "vol20"]), 6), "(ln 10 =", round(float(np.log(10)), 6),
      "): окно по строкам бумаги, через пропуск дат; константой не заполняется")
i = list(f.index).index(first_after)
print("  vol20 через 10 строк после остановки (медиана ещё из дорыночных дней, 10 из 20):",
      round(float(f.iloc[i + 10]["vol20"]), 6), " через 11:", round(float(f.iloc[i + 11]["vol20"]), 6), "(скачок медианы — окно смешивает два режима)")
print("  день с V = 0:", f.loc[d_all[90], ["vol20", "vol60"]].tolist(), "(NaN, Д4 соблюдён); следующий день после нуля:",
      round(float(f.loc[d_all[91], "vol20"]), 6), "(нуль в окне пропускается)")

# ---- диапазон: монотонные дни x_D = K; воскресенье/суббота, день с 30 барами, пропуск недели
rows = []
days = list(pd.bdate_range("2025-03-03", periods=14)) + [pd.Timestamp("2025-03-22")]      # последняя — суббота (сессия выходного дня)
kk = {d: 53 for d in days}
kk[days[5]] = 30                                      # короткий день
skip = {days[8]}                                       # день без баров
for d in days:
    if d in skip:
        continue
    for j in range(kk[d]):
        o = 100.0 * np.exp(0.001 * j)
        rows.append((d + pd.Timedelta(minutes=600 + 10 * j), o, o * np.exp(0.001), o, o * np.exp(0.001)))
bars = pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"])
out = rng.lx_feats(bars, 0).set_index("date")
print("диапазон: сессии в таблице:", [str(x.date()) for x in out.index])
print("  короткий день (30 баров) в таблице:", days[5] in out.index, "; суббота в таблице:", pd.Timestamp("2025-03-22") in out.index)
after_short = out.loc[days[6]]
print("  lx дня после короткого дня:", round(float(after_short["lx"]), 6), " lx5:", after_short["lx5"], "(короткий день выпал из списка сессий → окно 5 «сессий» растягивается через него)")
print("  lx5 после выпавшего дня без баров (первый определённый):", out["lx5"].dropna().iloc[:2].round(6).tolist())
print("guard: DEV_END", guard.DEV_END.date(), "BAR_CUT", guard.BAR_CUT.date(), "YEARS", guard.YEARS, "→ full требует правки guard/walk/feats (смена кода → новый хэш)")
