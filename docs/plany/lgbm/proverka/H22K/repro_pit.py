"""G3: PIT-проверки слоя K1 своим кодом. Только dev."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K/"


def main():
    S, D, days, cal, px = K.setup()
    ev, al = K.events(with_unfit=True)
    ev = K.with_gap(ev, cal)
    g2, nev = K.g2_rows(D, None, ev, px)
    sv = K.read_sverka()
    ci = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))

    def sess(a, b):  # число сессий панели от a до b (b − a, a может быть не сессией)
        ia = np.searchsorted(cal, np.datetime64(a), side="left")
        ib = np.searchsorted(cal, np.datetime64(b), side="left")
        return int(ib - ia)

    # 1) свод: сколько событий и по каким причинам (dev)
    print("строк свода (реестр ≤ 2021-12-31):", len(al), "| godna_korr=0:", int((al.godna_korr == 0).sum()), "| без announce_pit:", int(al.announce_pit.isna().sum()),
          "| только агрегаторы:", int(al["agg"].sum()), "| используемых:", len(ev))
    # 2) исправленные строки: все события с gap = t⁺ и announce ≤ d; кандидаты без условия объявления
    rows = np.where(g2 > 0)[0]
    marg, marg_gap, viol, cand_all = [], [], 0, 0
    used = set()
    for i in rows:
        d, t, tp = D["date"].iat[i], D["ticker"].iat[i], D["tp_cal"].iat[i]
        e = ev[(ev["ticker"] == t) & (ev["gap"] == tp)]
        for r in e.itertuples():
            if r.announce_pit > d:
                viol += 1
            else:
                used.add((r.ticker, r.record_date))
                marg.append(sess(r.announce_pit, d))
                marg_gap.append(sess(r.announce_pit, tp))
    # строки, где событие с gap = t⁺ есть, а объявления ≤ d нет (условие связывает)
    bind = 0
    for i in range(len(D)):
        tp = D["tp_cal"].iat[i]
        if pd.isna(tp) or g2[i] > 0:
            continue
        e = ev[(ev["ticker"] == D["ticker"].iat[i]) & (ev["gap"] == tp)]
        bind += int(len(e) > 0)
    print("исправленных строк:", len(rows), "| использованных событий:", len(used), "| нарушений announce ≤ d:", viol, "| событий в строке max:", int(nev.max()))
    print("запас объявление→d, сессий: min", min(marg), "медиана", int(np.median(marg)), "| запас объявление→гэп: min", min(marg_gap), "медиана", int(np.median(marg_gap)))
    print("строк, где событие с t⁺=гэп есть, а g²=0 (условие объявления или DPS/P≥1 или нет P):", bind)
    # события, использованные в строках (с gap=t⁺ ≤ окна), но у которых нет строки d (календарь не виден)
    nouse = ev[~ev.apply(lambda r: (r.ticker, r.record_date) in used, axis=1)]
    print("годных событий без строки в слое:", len(nouse), "из них гэп до 22-й сессии от начала панели/вне кадра и т.п. (подробно в events_used.csv)")
    # 3) P_d: закрытие дня d основной сессии
    chk = []
    for i in rows[:]:
        d, t = D["date"].iat[i], D["ticker"].iat[i]
        p = px[(px.ticker == t) & (px.date == d)]["close"]
        chk.append(len(p) == 1)
    print("P_d найден строго на дате d у всех исправленных строк:", all(chk))
    # 4) DPS: расхождение сумм между источниками, замечания
    rows_ev = []
    for r in ev.itertuples():
        s = sv.get((r.ticker, r.record_date.strftime("%Y-%m-%d")), {})
        d2 = pd.to_numeric(s.get("dps_rub_2"), errors="coerce")
        rows_ev.append(dict(ticker=r.ticker, record_date=r.record_date.date(), gap=r.gap.date(), announce_pit=r.announce_pit.date(), dps=r.dps, dps2=d2,
                            verified=s.get("verified"), tip=s.get("tip_istochnika"), hosts=";".join(sorted(K._hosts(s.get("source2_url")))), file=s.get("_file"),
                            in_layer=(r.ticker, r.record_date) in used))
    E = pd.DataFrame(rows_ev)
    E["dps_rel_diff"] = (E["dps"] - E["dps2"]).abs() / E["dps"]
    E.to_csv(OUT + "events_used.csv", index=False)
    u = E[E.in_layer]
    print("использовано:", len(u), "| verified:", u["verified"].value_counts(dropna=False).to_dict())
    print("tip:", u["tip"].fillna("нет строки").value_counts().to_dict())
    print("без хостов второго источника:", int((u["hosts"] == "").sum()), "| dps vs dps2 расхождение > 0,1 %:", int((u["dps_rel_diff"] > 1e-3).sum()), "| макс", float(u["dps_rel_diff"].max()))
    print("годовое распределение использованных:", u.groupby(pd.to_datetime(u["gap"]).dt.year).size().to_dict())
    pickle.dump(dict(E=E), open(K.SCR + "pit.pkl", "wb"))


if __name__ == "__main__":
    main()
