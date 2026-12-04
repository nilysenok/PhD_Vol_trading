"""G4: дата гэпа против фактического ночного провала цены на dev. r_k = ln(open_k / close_{k−1}) по основной сессии (10:00–18:40) бумаги;
ожидание e = ln(1 − DPS/P_{k−1}). Сравнение смещений o = −3…+3 сессий вокруг даты гэпа по правилу автора (T+2: s0 − 1, s0 — последняя сессия ≤ реестра)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K/"
OFFS = range(-3, 4)


def table(ev, px, cal, rule="author"):
    rows = []
    byt = {t: g.sort_values("date").reset_index(drop=True) for t, g in px.groupby("ticker")}
    for r in ev.itertuples():
        b = byt[r.ticker]
        dts = b["date"].to_numpy("datetime64[ns]")
        if rule == "author":
            gp = r.gap
        elif rule == "before":  # моя первая версия: сессия строго до реестра
            gp = pd.Timestamp(cal[np.searchsorted(cal, r.record_date.to_datetime64(), side="left") - 1])
        else:  # T+1 (ожидаемо неверно для dev): первая сессия ≥ реестра
            gp = pd.Timestamp(cal[min(np.searchsorted(cal, r.record_date.to_datetime64(), side="left"), len(cal) - 1)])
        i = int(np.searchsorted(dts, gp.to_datetime64()))
        if i >= len(dts) or dts[i] != gp.to_datetime64() or i < 4:
            continue
        pre = b["close"].iat[i - 1]
        e = np.log(1 - r.dps_b / pre) if r.dps_b / pre < 1 else np.nan
        rec = dict(ticker=r.ticker, record_date=r.record_date, gap=gp, dps_p=r.dps_b / pre, e=e, yr=gp.year, wd=gp.day_name())
        for o in OFFS:
            j = i + o
            if 1 <= j < len(dts):
                rec[f"r{o}"] = np.log(b["open"].iat[j] / b["close"].iat[j - 1])
                rec[f"c{o}"] = np.log(b["close"].iat[j] / b["close"].iat[j - 1])
        rows.append(rec)
    return pd.DataFrame(rows)


def report(T, name):
    big = T[T["dps_p"] >= 0.02]
    print(f"== {name}: событий с датой {len(T)}, с DPS/P ≥ 2 % — {len(big)}")
    for lab, S in (("все", T), ("DPS/P ≥ 2 %", big)):
        hit = {o: float((S[f"r{o}"] <= S["e"] / 2).mean()) for o in OFFS if f"r{o}" in S}
        arg = S[[f"r{o}" for o in OFFS]].to_numpy().argmin(axis=1) - 3
        print(f"  {lab}: доля «провал ≥ ½ ожидаемого» по смещению:", {o: round(v, 3) for o, v in hit.items()})
        print(f"     смещение с наибольшим провалом:", {int(o): int((arg == o).sum()) for o in OFFS})
        print(f"     |r0 − e| медиана {np.nanmedian(np.abs(S['r0'] - S['e'])):.4f}; r0 − e: среднее {np.nanmean(S['r0'] - S['e']):+.4f}")
    return big


def main():
    S, D, days, cal, px = K.setup()
    ev = K.with_gap(K.events(), cal)
    T = table(ev, px, cal)
    big = report(T, "дата гэпа по правилу автора (T+2)")
    for y, g in big.groupby("yr"):
        arg = g[[f"r{o}" for o in OFFS]].to_numpy().argmin(axis=1) - 3
        print(f"  {y}: n={len(g)} провал в день 0: {(arg == 0).sum()}, ±1: {(abs(arg) == 1).sum()}, дальше: {(abs(arg) >= 2).sum()}; режим T+2")
    T.to_csv(OUT + "gap_vs_price.csv", index=False)
    # события с реестром на выходной / нерабочий день: гэп по правилу автора против «сессия строго до реестра»
    nonses = ev[~ev["record_date"].isin(pd.DatetimeIndex(cal))]
    print("реестр не в сессию:", len(nonses))
    for rule in ("author", "before"):
        Tn = table(nonses, px, cal, rule)
        Tn = Tn[Tn["dps_p"] >= 0.01]
        arg = Tn[[f"r{o}" for o in OFFS]].to_numpy().argmin(axis=1) - 3
        print(f"  правило {rule}: n={len(Tn)} день наибольшего провала относительно даты гэпа этого правила:", {int(o): int((arg == o).sum()) for o in OFFS if (arg == o).sum()})
    # T+1 для сравнения на всех событиях
    T1 = table(ev, px, cal, "t1")
    report(T1, "ожидаемо неверное правило T+1 (первая сессия ≥ реестра) — контроль чувствительности теста")
    # RV дня цели содержит ночной провал? отношение rv цели к g² в строках гэпа
    g2, _ = K.g2_rows(D, None, ev, px)
    m = g2 > 0
    ratio = D["rv"].to_numpy()[m] / g2[m]
    print("в строках гэпа rv_цели / g²: медиана", float(np.median(ratio)), "доля rv ≥ 0,5·g²:", float((ratio >= 0.5).mean()), "| вне гэпа rv_цели/F среднее", float((D["rv"] / D["f"]).to_numpy()[~m].mean()))


if __name__ == "__main__":
    main()
