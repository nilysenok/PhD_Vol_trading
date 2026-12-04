"""G6: готовность к full — только синтетика и чтение кода. Реальные данные 2022+ не читаются.
Сравнение якорей автора (anchors.roll_anchors; импорт допустим для проверки готовности, не для воспроизведения) и моих на панели с остановкой торгов, нулями и NaN."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A")
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm")
import h22a_own as O
from models_v2.gl3v.lgbm_h22a import anchors as AA, layers as Ly

rng = np.random.default_rng(5)
n = 900
bd = pd.bdate_range("2019-01-01", periods=n + 20)
# остановка торгов: убираем 17 торговых дней (даты вообще нет в панели своей бумаги)
halt = bd[600:617]
dates = bd[~bd.isin(halt)][:n]
rv = np.exp(rng.normal(-8, 0.5, n))
P = pd.DataFrame({"date": dates, "ticker": "X", "rv": rv})
P2 = P.copy()
P2.loc[650:660, "rv"] = np.nan          # NaN внутри окна
P2.loc[700:705, "rv"] = 0.0             # нули внутри окна
for name, Pn in (("halt(дыра дат)", P), ("halt+NaN+нули", P2)):
    a = AA.roll_anchors(Pn)
    m = O.anchors(Pn.rename(columns={}))
    m = m.sort_values("date").reset_index(drop=True); a = a.sort_values("date").reset_index(drop=True)
    d_am = np.nanmax(np.abs(a["am"].to_numpy() - m["am"].to_numpy())); d_ag = np.nanmax(np.abs(a["ag"].to_numpy() - m["ag"].to_numpy()))
    same_nan = (np.isnan(a["am"]) == np.isnan(m["am"])).all() and (np.isnan(a["ag"]) == np.isnan(m["ag"])).all()
    print(name, "max|Δ am|", d_am, "max|Δ ag|", d_ag, "NaN-маски совпали", bool(same_nan))
# окно по сессиям: am после дыры = среднее последних 252 СТРОК панели (календарное окно было бы короче)
a = AA.roll_anchors(P).sort_values("date").reset_index(drop=True)
i = 620
print("am[620] = среднее 252 последних строк:", np.isclose(a.loc[i, "am"], P["rv"].iloc[i - 251:i + 1].mean()),
      "; календарное окно 252 бд. включало бы дат:", int(((P["date"] > P["date"].iloc[i] - pd.offsets.BDay(252)) & (P["date"] <= P["date"].iloc[i])).sum()))
# Д4: поведение нулей — am включает 0 как значение, ag пропускает 0 (не подстановка константы); число наблюдений для minobs
a2 = AA.roll_anchors(P2).sort_values("date").reset_index(drop=True)
j = 705
w = P2["rv"].iloc[j - 251:j + 1]
print("am включает нули как значения (среднее по 252, NaN пропущены):", np.isclose(a2.loc[j, "am"], w.dropna().mean()),
      "; ag по положительным:", np.isclose(a2.loc[j, "ag"], np.exp(np.log(P2["rv"].iloc[j - 503:j + 1][lambda s: s > 0]).mean())))
# срез: дата с <12 бумагами с якорем — слой выключен
f = np.exp(rng.normal(-8, 0.3, 17)); la = np.log(f * 1.3); la[:6] = np.nan
Dt = Ly.Dates(np.array(["2022-03-24"] * 17, dtype="datetime64[ns]"))
print("дата с 11 бумагами с якорем: срез не меняет F:", np.array_equal(Ly.xs(f, la, 0.5, Dt), f))
la2 = np.log(f * 1.3); la2[:5] = np.nan
print("дата с 12 бумагами: срез действует:", not np.array_equal(Ly.xs(f, la2, 0.5, Dt), f))
