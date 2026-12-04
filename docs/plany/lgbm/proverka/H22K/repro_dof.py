"""G7: степени свободы и устойчивость K1 на dev: набор событий, место слоя, множитель, строки-события, поправка p. Только dev."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

C, O = K.C, K.O
OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K/"


def one(D, fb, ev, px, label, rows):
    g2, _ = K.g2_rows(D, None, ev, px)
    m = C.metrics(D, fb, K.layer(fb, g2))
    rows.append(dict(вариант=label, строк=int((g2 > 0).sum()), M17=m["m17"], эффект=m["eff"], лет=m["years"], худший=m["worst"], бумаг=m["tick"], p=m["p"]))
    return g2


def main():
    S, D, days, cal, px = K.setup()
    fE = pd.read_parquet(K.LGB + "data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet").sort_values(["date", "ticker"])["f"].to_numpy()
    fS = pd.read_parquet(K.LGB + "data/regen/gl3v_lgbm/h22c/S4.h22.dev.parquet").sort_values(["date", "ticker"])["f"].to_numpy()
    ev0, al = K.events(with_unfit=True)
    sv = K.read_sverka()
    ev = K.with_gap(ev0, cal)
    key = lambda r: sv.get((r.ticker, r.record_date.strftime("%Y-%m-%d")), {})  # noqa: E731
    ev["verified"] = [key(r).get("verified") for r in ev.itertuples()]
    ev["tip"] = [key(r).get("tip_istochnika") or "" for r in ev.itertuples()]
    ev["hosts"] = [K._hosts(key(r).get("source2_url")) for r in ev.itertuples()]
    ev["godna"] = [int(al[(al.ticker == r.ticker) & (al.record_date == r.record_date)]["godna"].iat[0]) for r in ev.itertuples()]
    rows = []
    for nm, fb in (("ENS", fE), ("S4", fS)):
        print("=====", nm)
        rows = []
        one(D, fb, ev, px, "автор: godna_korr, без «только агрегаторы»", rows)
        one(D, fb, K.with_gap(K.events(strict=False), cal), px, "свод без отсева агрегаторов", rows)
        one(D, fb, ev[ev["godna"] == 1], px, "строгий Д8: godna=1 (свод) без агрегаторов", rows)
        one(D, fb, ev[ev["verified"] != "net_istochnika"], px, "автор минус verified=net_istochnika", rows)
        one(D, fb, ev[ev["tip"].str.startswith("pervichnoe")], px, "только первичный источник (tip pervichnoe*)", rows)
        one(D, fb, ev[ev["hosts"].map(lambda h: len(h) > 0 and not h <= K.AGR) | ev["tip"].str.startswith("pervichnoe")], px, "первичный или второй источник не агрегатор (хосты есть)", rows)
        g2 = one(D, fb, ev, px, "c=1", [])
        for c in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            fc = np.where(g2 > 0, fb + c * g2, fb)
            m = C.metrics(D, fb, fc)
            rows.append(dict(вариант=f"множитель c={c}", строк=int((g2 > 0).sum()), M17=m["m17"], эффект=m["eff"], лет=m["years"], худший=m["worst"], бумаг=m["tick"], p=m["p"]))
        T = pd.DataFrame(rows)
        print(T.to_string())
        T.to_csv(OUT + f"dof_{nm}.csv", index=False)
        # устойчивость по строкам-событиям
        g2 = K.g2_rows(D, None, ev, px)[0]
        gap = g2 > 0
        y = D["rv"].to_numpy()
        imp = (O.ql(y, fb) - O.ql(y, K.layer(fb, g2)))[gap]
        n = len(imp)
        print(f"строк гэпа {n}: улучшилось {int((imp > 0).sum())}, ухудшилось {int((imp < 0).sum())}; биномиальный p (≥ улучшений при 0,5) = {binom.sf((imp > 0).sum() - 1, n, 0.5):.2e}")
        top = np.sort(imp)[::-1]
        print(f"сумма улучшений {imp.sum():.3f}; доля пяти лучших строк {top[:5].sum() / imp.sum():.1%}; десяти — {top[:10].sum() / imp.sum():.1%}; медиана строки {np.median(imp):.4f}")
        rng = np.random.default_rng(0)
        flips = np.array([(imp * rng.choice([-1, 1], n)).sum() for _ in range(20000)])
        print(f"перестановка знаков (20000): p = {(1 + (flips >= imp.sum()).sum()) / 20001:.2e}")
        bs = np.array([imp[rng.integers(0, n, n)].sum() for _ in range(5000)])
        print(f"бутстреп суммы улучшений по строкам: 2,5 % = {np.percentile(bs, 2.5):.3f}, 97,5 % = {np.percentile(bs, 97.5):.3f}")
        tk, yr = D["ticker"].to_numpy()[gap], D["date"].dt.year.to_numpy()[gap]
        full = C.metrics(D, fb, K.layer(fb, g2))["eff"]
        lo = []
        for t in sorted(set(tk)):
            g = np.where(gap & (D["ticker"].to_numpy() == t), 0.0, g2)
            lo.append((t, C.metrics(D, fb, K.layer(fb, g))["eff"]))
        print("без одной бумаги: эффект min/max", min(v for _, v in lo), max(v for _, v in lo), "(полный", full, ")")
        # по бумагам: вклад
        print("p с поправкой на 158 просмотренных строк (Бонферрони): ", min(1.0, C.metrics(D, fb, K.layer(fb, g2))["p"] * 158))
    # место слоя: K1 до среза/пола/потолка/календаря (S4 из F3' вместо F3)
    w = C.W()
    assert (w.D["date"].to_numpy() == D["date"].to_numpy()).all() and (w.D["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
    g2 = K.g2_rows(D, None, ev, px)[0]
    f3 = w.D["f"].to_numpy()
    f3k = np.where(g2 > 0, f3 + g2, f3)
    s4_first = w.s4(w.s3(f3k))
    s4 = pd.read_parquet(K.LGB + "data/regen/gl3v_lgbm/h22c/S4.h22.dev.parquet").sort_values(["date", "ticker"])["f"].to_numpy()
    mf = C.metrics(w.D, s4, s4_first)
    ml = C.metrics(w.D, s4, K.layer(s4, g2))
    print(f"место слоя (к S4): K1 последним {ml['eff']:.3f} %, K1 первым (на F3, затем срез→пол→потолок→календарь) {mf['eff']:.3f} %, лет {mf['years']}, худший {mf['worst']:.2f}, p {mf['p']:.2e}")


if __name__ == "__main__":
    main()
