"""REB G6: SVOD/TSELI.csv и STATUSY.csv против пересобранных М17 full (свои ключи, рекомендованная версия)."""
import re
import sys

import pandas as pd

import reb_ctx as X
import reb_lib as L

MAP = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибрид": "Гибрид"}


def main():
    x = X.compute()
    ts = pd.read_csv(L.GL + "SVOD/TSELI.csv", dtype=str)
    st = pd.read_csv(L.GL + "SVOD/STATUSY.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, r in ts.iterrows():
        m, h = r["модель"], int(r["h"])
        if m not in MAP:
            continue
        tgt = float(r["цель Ж-312"].replace(",", "."))
        v = x.m17_own[(m, h)]
        s = st[(st["модель"] == m) & (st["h"].astype(int) == h)].iloc[0]
        reached = v <= tgt
        printed_reached = s["статус"] == "таргет достигнут"
        ok_stat = reached == printed_reached
        txt = s["статус проверки"] + " " + s["простая версия"]
        nums = [float(a.replace(",", ".")) for a in re.findall(r"М17(?: full)?\s*(0[,.]\d+|1[,.]\d+)", txt)]
        rows.append({"модель": m, "h": h, "цель": tgt, "М17 свои ключи": v, "достигнута (пересчёт)": reached,
                     "статус в STATUSY": s["статус"], "согласовано": ok_stat, "числа М17 в тексте": nums})
    d = pd.DataFrame(rows)
    bad = d[~d["согласовано"]]
    print("строк TSELI %d (с целью: %d), расхождений %d" % (len(ts), len(d), len(bad)))
    print(d.to_string())
    if "--write" in sys.argv:
        d.to_csv(L.REB + "SVOD_CHECK.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
