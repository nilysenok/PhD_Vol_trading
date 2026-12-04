"""L2: устойчивость Шарпа S5 (и S6) к исключению сделок и бумаг.

Шарп — определение исходного скрипта (stage5_msp.py:262-264, excess / std(total), равные веса EW).
Исключение сделки = позиция и доходность в днях сделки обнуляются, комиссия сделки исчезает
(сумма вкладов сделок = дневная чистая доходность, см. l2_sdelki.py); исключение бумаги — портфель
из остальных 16 бумаг (EW). Новых позиций не строится.

python3 scripts/diap/l2_ustojchivost.py --check [--podhody A] [--pisat]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_sdelki as K  # noqa: E402
import l2_yadro as Y  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = Y.ROOT / "docs/plany/diap/tables"
KS = (1, 2, 3, 5)


def sharpe_of(d, rf, kind="sharpe"):
    return Y.metrics(Y.portfolio_ew(d, rf))[kind]


def drop_trades(d, tr, ids):
    """Копия позиций без указанных сделок: позиция и доходность в днях сделки = 0."""
    d = d.copy()
    for _, t in tr[tr["trade_id"].isin(ids)].iterrows():
        m = (d["ticker"] == t["ticker"]) & (d["date"] >= t["vhod"]) & (d["date"] <= t["posl_den"])
        d.loc[m, ["position", "daily_gross_return"]] = 0.0
    return d


def summ(vals, base):
    v = np.asarray(vals, dtype=float)
    return {"min": v.min(), "max": v.max(), "mediana": float(np.median(v)), "dolya_nizhe_1": float((v < 1.0).mean()),
            "dolya_nizhe_0": float((v < 0).mean()), "bazovyj": base, "n_variantov": len(v)}


def run(st, a, rf):
    d = Y.load_pos(a, st)
    tr, _ = K.journal(d)
    base = sharpe_of(d, rf)
    one = [(int(r.trade_id), sharpe_of(drop_trades(d, tr, [r.trade_id]), rf)) for r in tr.itertuples()]
    order = tr.sort_values("rezultat", ascending=False)["trade_id"].tolist()
    topk = [(k, sharpe_of(drop_trades(d, tr, order[:k]), rf)) for k in KS]
    tick = sorted(d["ticker"].unique())
    bez_b = [(t, sharpe_of(d[d["ticker"] != t], rf)) for t in tick]
    best_t = tr.groupby("ticker")["rezultat"].sum().sort_values(ascending=False)
    m = Y.metrics(Y.portfolio_ew(d, rf))
    tot = tr["rezultat"].sum()
    return {"d": d, "tr": tr, "base": base, "one": one, "topk": topk, "bez_b": bez_b, "m": m, "tot": tot,
            "best_trade": float(tr["rezultat"].max()), "best_tick": (best_t.index[0], float(best_t.iloc[0]))}


def rows_sdelki(st, a, r):
    p = {"strategiya": st, "podhod": a}
    s = summ([v for _, v in r["one"]], r["base"])
    out = [{**p, "tip": "bez_odnoj_sdelki", "klyuch": "svodka", **s,
            "vklad_luchshej_v_itog": r["best_trade"] / r["tot"] if r["tot"] else np.nan}]
    out += [{**p, "tip": "bez_odnoj_sdelki", "klyuch": i, "sharpe": v} for i, v in r["one"]]
    out += [{**p, "tip": "bez_k_luchshih", "klyuch": k, "sharpe": v} for k, v in r["topk"]]
    m = r["m"]
    out += [{**p, "tip": "stavka", "klyuch": "sharpe_torgovoj_chasti_bez_stavki", "sharpe": m["sharpe_trading"]},
            {**p, "tip": "stavka", "klyuch": "sharpe_pechatnyj_s_stavkoj", "sharpe": m["sharpe"]},
            {**p, "tip": "stavka", "klyuch": "sharpe_excess_std_excess", "sharpe": m["sharpe_excess_std_excess"]},
            {**p, "tip": "stavka", "klyuch": "ekspoziciya_pct", "sharpe": m["exposure"]}]
    return out


def rows_bumagi(st, a, r):
    p = {"strategiya": st, "podhod": a}
    s = summ([v for _, v in r["bez_b"]], r["base"])
    t, v = r["best_tick"]
    out = [{**p, "tip": "bez_odnoj_bumagi", "klyuch": "svodka", **s, "luchshaya_bumaga": t,
            "vklad_luchshej_v_itog": v / r["tot"] if r["tot"] else np.nan}]
    return out + [{**p, "tip": "bez_odnoj_bumagi", "klyuch": t_, "sharpe": v_} for t_, v_ in r["bez_b"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--podhody", default="A")
    ap.add_argument("--pisat", action="store_true")
    args = ap.parse_args()
    rf = Y.load_rf_stored()
    rs, rb, bad = [], [], []
    files = pd.read_csv(Y.STR / "msp/msp_results.csv")
    for st in ("S5", "S6"):
        for a in args.podhody:
            r = run(st, a, rf)
            f = files[(files.strategy == st) & (files.approach == a) & (files.comm == Y.COMM) & (files.level == "per_strategy")].iloc[0]
            if abs(f["sharpe"] - r["base"]) > 0.0015:
                bad.append(f"{st} {a}: базовый Шарп {r['base']:.3f} ≠ файл {f['sharpe']}")
            if abs(sharpe_of(drop_trades(r["d"], r["tr"], []), rf) - r["base"]) > 1e-12:
                bad.append(f"{st} {a}: пустое исключение меняет Шарп")
            rs += rows_sdelki(st, a, r)
            rb += rows_bumagi(st, a, r)
            s = rows_sdelki(st, a, r)[0]
            print(f"{st} {a}: база {r['base']:.3f}; без 1 сделки {s['min']:.3f}..{s['max']:.3f} "
                  f"(<1,0: {s['dolya_nizhe_1']:.0%}, <0: {s['dolya_nizhe_0']:.0%}); без k лучших "
                  + ", ".join(f"k={k}: {v:.3f}" for k, v in r["topk"]) + f"; без бумаги {min(v for _, v in r['bez_b']):.3f}..{max(v for _, v in r['bez_b']):.3f}")
    if args.pisat:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rs).round(5).to_csv(OUT / "l2_ustojch_sdelki.csv", index=False)
        pd.DataFrame(rb).round(5).to_csv(OUT / "l2_ustojch_bumagi.csv", index=False)
    print("\n".join(bad) if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
