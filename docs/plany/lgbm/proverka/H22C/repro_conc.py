"""G6+G7: концентрация эффекта (без 2020-02…04, без 2020 года, по годам, доля месяцев) и поправка на просмотренное (Бонферрони / Холм по таблицам диагностики)."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
import h22c_own as C  # noqa: E402

O = C.O
SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22c/"
PR = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/"
Z = pickle.load(open(SCR + "own.pkl", "rb"))
D, S = Z["D"], Z["S"]
dt = D["date"]
tp = pd.to_datetime(D["tp"])
MASKS = {
    "все": np.ones(len(D), bool),
    "без дат прогноза 2020-02…04": ~((dt >= "2020-02-01") & (dt <= "2020-04-30")).to_numpy(),
    "без целей t⁺ 2020-02…04": ~((tp >= "2020-02-01") & (tp <= "2020-04-30")).to_numpy(),
    "без 2020 года (дата прогноза)": (dt.dt.year != 2020).to_numpy(),
    "без 2020 года (дата цели)": (tp.dt.year != 2020).to_numpy(),
    "только 2020": (dt.dt.year == 2020).to_numpy(),
}
PAIRS = [("S4", "S3"), ("MON.S3", "S3"), ("MON.ALL", "S3"), ("MON.ALL", "S4"), ("MON25.ALL", "S3"), ("MON25.ALL", "S4"), ("MON.c.ALL", "S3"), ("EQ.ALL", "S3")]


def month_share(c, b):
    y = D["rv"].to_numpy()
    g = pd.Series(O.ql(y, S[b]) - O.ql(y, S[c]))
    # вклад в М17: по бумаге среднее потерь, потом среднее по бумагам; здесь вклад строки = Δ потери / число строк бумаги / 17
    cnt = D.groupby("ticker")["rv"].transform("size").to_numpy()
    contrib = g.to_numpy() / cnt / D["ticker"].nunique()
    m = pd.Series(contrib).groupby(dt.dt.to_period("M").to_numpy()).sum()
    return m, m.sum()


def main():
    rows = []
    for c, b in PAIRS:
        for nm, mk in MASKS.items():
            m = C.metrics(D, S[b], S[c], mask=mk)
            rows.append(dict(кандидат=c, база=b, срез=nm, строк=int(mk.sum()), eff=round(m["eff"], 3), p=round(m["p"], 3), лет_лучше=m["years"],
                             бумаг=m["tick"], по_годам=" / ".join(f"{v:+.2f}" for v in m["yg"])))
    R = pd.DataFrame(rows)
    R.to_csv(PR + "proverka/H22C/concentration.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(R.to_string())
    for c, b in (("MON.ALL", "S3"), ("MON.ALL", "S4"), ("S4", "S3"), ("MON.S3", "S3")):
        m, tot = month_share(c, b)
        top = (m / tot).sort_values(ascending=False).head(4)
        print(c, "к", b, "доля выигрыша: ", {str(k): round(float(v), 3) for k, v in top.items()}, "месяцев в минусе:", int((m < 0).sum()), "из", len(m))
    # --- поправка на просмотренное: 187 строк таблиц гипотез диагностики ---
    G = PR + "gipotezy_h22_r2/diag/"
    ps = []
    for f in ["R2_rynok_gipotezy", "R3_mon", "R4_ansambli", "R5_skhema", "R7_tretiy_sloy", "R8_dop"]:
        d = pd.read_csv(G + f + ".csv")
        ps += list(d["к_S3_p"].dropna().to_numpy())
    ps = np.array(sorted(ps))
    n = len(ps)
    out = [f"всего p (к S3) в таблицах диагностики: {n}; p<0,10: {(ps < .1).sum()}, p<0,07: {(ps < .07).sum()}, p<0,02: {(ps < .02).sum()}"]
    for nm, p in (("ансамбль со слоями к S3", 0.0677), ("S4 к S3", 0.0194), ("ансамбль к S4", 0.089)):
        rank = int((ps <= p).sum())
        out.append(f"{nm}: p {p}; ранг среди {n}: {rank}; Бонферрони×{n} = {min(1, p * n):.2f}; Холм = {min(1, p * (n - rank + 1)):.2f}; "
                   f"при 7 семействах (по таблицам): Бонферрони×7 = {min(1, p * 7):.3f}; при 2 (MON-ансамбли, слои) ×2 = {min(1, p * 2):.3f}")
    print("\n".join(out))
    open(PR + "proverka/H22C/multiplicity.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
