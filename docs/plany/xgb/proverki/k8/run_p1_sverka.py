"""К8-П1, пункт 1: свой пересчёт опоры П1/П2 против рядов листа и рядов HAR-J K14; ранние годы. Запуск: PYTHONDONTWRITEBYTECODE=1 python3 run_p1_sverka.py"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/docs/plany/xgb/proverki/k8")
import my_opora as M

OUT = M.ROOT + "/data/regen/gl3v/XGBTIK/opora_k14/"
K14 = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h%d.parquet"
SEED, TOL = 20261207, 1e-9


def rel_ok(a, b):
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(all="ignore"):
        r = np.abs(a - b) / np.abs(b)
    return both_nan | (r <= TOL)


def main():
    t0 = time.time()
    p = M.load_panel()
    print("панель", len(p), p["date"].min().date(), p["date"].max().date(), "seed", SEED)
    rng = np.random.default_rng(SEED)
    keys = sorted({(t, y) for t in M.TICKERS for y in range(2015, 2022)})
    pick1 = [keys[i] for i in rng.choice(len(keys), 30, replace=False)]
    pick2 = [keys[i] for i in rng.choice(len(keys), 10, replace=False)]
    print("П1, 30 пар:", pick1)
    print("П2, 10 пар:", pick2)
    for variant, pick in (("p1", pick1), ("p2", pick2)):
        for h in (1, 5, 22):
            mine = M.build(p, h, variant)
            ref = pd.read_parquet(OUT + f"opora_{variant}_h{h}.parquet")
            assert (ref["ticker"].to_numpy() == mine["ticker"].to_numpy()).all() and (ref["date"].to_numpy() == mine["date"].to_numpy()).all()
            okf = rel_ok(mine["f"].to_numpy(), ref["f"].to_numpy())
            okp = rel_ok(mine["opora"].to_numpy(), ref["opora"].to_numpy())
            same_bits = int(np.sum((mine["f"].to_numpy() == ref["f"].to_numpy()) | (np.isnan(mine["f"]) & np.isnan(ref["f"]))))
            eq = {c: int((mine[c].to_numpy() == ref[c].to_numpy()).sum()) for c in ("repl", "yakor", "pravilo", "n_par")}
            m = np.zeros(len(p), bool)
            for t, y in pick:
                m |= ((mine["ticker"] == t) & (mine["yakor"] == y)).to_numpy()
            mx = np.nanmax(np.abs(mine["f"].to_numpy() - ref["f"].to_numpy()) / np.abs(ref["f"].to_numpy()))
            print(f"{variant} h{h}: строк {len(p)}; f в допуске {int(okf.sum())}/{len(p)}; opora {int(okp.sum())}; побитно f {same_bits}; "
                  f"совпало {eq}; выборка пар: строк {int(m.sum())}, в допуске {int(okf[m].sum())}, не конечных f в выборке {int(np.isnan(mine['f'][m]).sum())}; макс. отн. откл. {mx:.3e}")
            if variant == "p1":
                k = pd.read_parquet(K14 % h)
                mg = mine.merge(k, on=["ticker", "date"], suffixes=("", "_k"), validate="one_to_one")
                mg = mg[mg["date"].dt.year.between(2017, 2025)]
                r = np.abs(mg["f"] - mg["f_k"]) / np.abs(mg["f_k"])
                print(f"   против HAR-J K14: строк {len(mg)} (в ряду K14 {len(k)}), f в допуске {int((r <= TOL).sum())}, repl равны {int((mg['repl'] == mg['repl_k']).sum())}, макс {r.max():.3e}")
            if variant == "p1":
                tab = mine.groupby(["yakor", "pravilo"]).size().unstack(fill_value=0)
                print(f"   правила по годам (h{h}):\n" + tab.loc[:2017].to_string())
                n = mine[mine["yakor"].isin([2015, 2016, 2017]) & (mine["n_par"] > 0)].groupby(["yakor", "ticker"])["n_par"].first().unstack(0)
                print(f"   n_par по бумагам 2015/2016/2017 (h{h}): мин/макс", {c: (int(n[c].min()), int(n[c].max())) for c in n.columns})
                lines = mine[mine["yakor"] == 2015].groupby("ticker")["pravilo"].agg(lambda s: dict(s.value_counts())).to_dict()
                no = {k: v for k, v in lines.items() if "net" in v}
                print(f"   2015: бумаги со строками «нет»: {no}")
        print()
    print("время, с", round(time.time() - t0))


main()
