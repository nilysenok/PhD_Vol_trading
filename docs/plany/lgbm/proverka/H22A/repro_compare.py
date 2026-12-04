"""G2: таблица «число автора — число проверяющего — Δ» (S1, S2, S3) из H22A_DEV.csv и repro_S123.csv."""
import pandas as pd
H = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/"
a = pd.read_csv(H + "rezultat/H22A/H22A_DEV.csv").set_index("id").loc[["S1", "S2", "S3"]]
m = pd.read_csv(H + "proverka/H22A/repro_S123.csv").set_index("id")
pairs = [("M17_dev", "m17_cand"), ("эффект_%", "gain"), ("лет_лучше", "years"), ("худший_год_%", "worst"), ("бумаг_лучше", "tick"), ("p_DM", "p"),
         ("эфф_2017_%", "y2017"), ("эфф_2018_%", "y2018"), ("эфф_2019_%", "y2019"), ("эфф_2020_%", "y2020"), ("эфф_2021_%", "y2021")]
rows = []
for i in a.index:
    for ca, cm in pairs:
        rows.append(dict(id=i, metric=ca, author=a.loc[i, ca], mine=m.loc[i, cm], delta=m.loc[i, cm] - a.loc[i, ca]))
R = pd.DataFrame(rows)
R.to_csv(H + "proverka/H22A/compare_table.csv", index=False)
print(R.pivot(index="metric", columns="id", values="delta").abs().max())
print(R.to_string())
