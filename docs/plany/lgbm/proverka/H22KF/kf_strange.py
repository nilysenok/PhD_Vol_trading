"""G3: разбор странностей результата ворот: 8371 строк без даты цели, 0 строк гэпа в 2025, 396 строк «отличается от tp панели». Без пересчёта альтернативного ряда: чтение входов и подсчёт строк."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402

OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF/"


def main():
    S = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))
    D, e, evg, g2 = S["D"].copy(), S["e"], S["evg"], S["g2"]
    D["tc"] = pd.to_datetime(S["tp_cal"])
    D["yr"] = D["date"].dt.year
    days = Q.read_days()
    dy = days.dt.year
    print("файл календаря дней: годы", dict(dy.value_counts().sort_index()), "последний день", days.max().date())
    # --- строки без даты цели: причины ---
    dnp = days.to_numpy("datetime64[ns]")
    reason = []
    for d, tc in zip(D["date"], D["tc"]):
        if pd.notna(tc):
            reason.append("")
            continue
        vis = dnp[dy.to_numpy() <= d.year]
        i = int(np.searchsorted(vis, d.to_datetime64()))
        if not (i < len(vis) and vis[i] == d.to_datetime64()):
            reason.append("d_нет_в_видимом_календаре_(год_не_в_файле)" if d.year > days.max().year else "d_нет_в_календаре")
        else:
            reason.append("календарь_видимый_на_d_короче_d+22_(конец_года)")
    D["nat_reason"] = reason
    rows = []
    # --- события по годам гэпа ---
    cal = np.unique(S["D"]["date"].to_numpy())  # только справочно; гэп — по панели
    P = Q.read_panel()
    panel_dates = np.unique(P["date"].to_numpy("datetime64[ns]"))
    ev_all = Q.with_gap(e, panel_dates)
    print("свод до границы (все бумаги):", len(ev_all), "по причинам:", ev_all["why"].value_counts().to_dict(), "| из них не из 17 бумаг:", int((~ev_all["ticker"].isin(Q.O.TICK)).sum()))
    ev_all = ev_all[ev_all["ticker"].isin(Q.O.TICK)].reset_index(drop=True)  # слой видит только 17 бумаг; ниже — события этих бумаг
    ev_all["gap_year"] = ev_all["gap"].dt.year
    ok = ev_all[ev_all["why"] == "ok"].copy()
    # у каждой годной «строка-цель по панели»: строки (d, бумага), где tp панели == gap
    byk = D.groupby(["ticker", "tp"]).indices
    status = []
    for r in ok.itertuples():
        ix = byk.get((r.ticker, r.gap), [])
        if len(ix) == 0:
            status.append("нет_строки_с_tp_панели=гэп(цель_вне_ряда)")
            continue
        i = ix[0]
        if g2[ix].max() > 0:
            status.append("применён")
        elif pd.isna(D["tc"].iat[i]):
            status.append("дата_цели_не_видна_(" + D["nat_reason"].iat[i] + ")")
        elif D["tc"].iat[i] != r.gap:
            status.append("дата_цели_по_календарю_≠_гэп")
        elif r.announce_pit > D["date"].iat[i]:
            status.append("объявлено_позже_d")
        else:
            status.append("нет_цены_или_ΣDPS≥P")
    ok["status"] = status
    # события в строках по календарю (tc == gap), которых нет по панели
    mis = 0
    kk = D.groupby(["ticker", "tc"]).indices
    for r in ok.itertuples():
        ix = kk.get((r.ticker, r.gap), [])
        if len(ix) and not len(byk.get((r.ticker, r.gap), [])):
            mis += 1
    print("годные события, у которых строка найдена только по календарю, не по панели:", mis)
    # таблица по годам
    allrows = []
    for y in range(2017, 2027):
        sub = ev_all[ev_all["gap_year"] == y]
        okk = ok[ok["gap_year"] == y]
        why = sub["why"].value_counts().to_dict()
        st = okk["status"].str.split("_\\(").str[0].value_counts().to_dict()
        yrD = D[D["yr"] == y]
        allrows.append(dict(year=y, rows=len(yrD), nat=int((yrD["tc"].isna()).sum()), nat_year_end=int((yrD["nat_reason"] == "календарь_видимый_на_d_короче_d+22_(конец_года)").sum()),
                            nat_no_year=int((yrD["nat_reason"].str.startswith("d_нет")).sum()), svod_events_gap_in_year=len(sub), godnykh=len(okk),
                            applied_events=int((okk["status"] == "применён").sum()), gap_rows=int((g2[(D["yr"] == y).to_numpy()] > 0).sum()),
                            **{"drop_" + k: v for k, v in why.items() if k != "ok"}, **{"st_" + k: v for k, v in st.items() if k != "применён"}))
    T = pd.DataFrame(allrows).fillna(0)
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print(T.T.to_string())
    T.to_csv(OUT + "kf_strange_years.csv", index=False)
    print("событий 17 бумаг:", len(ev_all), "по причинам:", ev_all["why"].value_counts().to_dict())
    print("годных:", len(ok), "применено (строка с g2>0):", int((ok["status"] == "применён").sum()), "| статусы:", ok["status"].str.split("_\\(").str[0].value_counts().to_dict())
    ok[["ticker", "record_date", "gap", "announce_pit", "dps", "status"]].to_csv(OUT + "kf_events_status.csv", index=False)
    # потерянные строки гэпа (событие годно, строка по панели есть, g2 = 0 из-за календаря)
    lost = ok[ok["status"].str.startswith("дата_цели")]
    print("годных событий без поправки из-за даты цели:", len(lost), "| по годам гэпа:", lost["gap_year"].value_counts().sort_index().to_dict())
    # --- 396 строк ---
    df = D[D["tc"].notna() & (D["tc"] != D["tp"])]
    print("строк «tc ≠ tp»:", len(df), "по годам:", df["yr"].value_counts().sort_index().to_dict())
    d22 = df[df["yr"] == 2022]
    print("2022: дат", d22["date"].nunique(), d22["date"].min().date(), d22["date"].max().date(), "| tc:", sorted(set(d22["tc"].dt.strftime("%m-%d")))[:6], "| tp:", sorted(set(d22["tp"].dt.strftime("%m-%d")))[:6])
    print("2024: дат", df[df["yr"] == 2024]["date"].nunique(), "бумаги:", df[df["yr"] == 2024]["ticker"].unique().tolist())
    # категории: нужна матрица коэффициентов
    X, M, du = S["X"], S["M"], S["du"]
    exp = Q.read_exp()
    di = np.searchsorted(du, df["date"].to_numpy("datetime64[ns]"))
    cc, cp, coefc, coefp = [], [], [], []
    for r, d, tc, tp in zip(di, df["date"], df["tc"], df["tp"]):
        ev = Q.exp_visible(exp, d)
        c1, c2 = int(Q.cat2([tc], ev)[0]), int(Q.cat2([tp], ev)[0])
        cc.append(c1), cp.append(c2)
        coefc.append(M[r, c1]), coefp.append(M[r, c2])
    df = df.assign(cat_cal=cc, cat_panel=cp, c_cal=coefc, c_panel=coefp)
    print("из них категория по календарю ≠ категории по tp панели:", int((df["cat_cal"] != df["cat_panel"]).sum()), "| |c_cal − c_panel| среднее/макс:",
          float((df["c_cal"] - df["c_panel"]).abs().mean()), float((df["c_cal"] - df["c_panel"]).abs().max()), "| |c_cal| макс:", float(df["c_cal"].abs().max()))
    d_ = df.assign(k1=(g2[df.index.to_numpy()] > 0))
    print("из 396 строк: строк с g2 > 0 (K1 применён):", int(d_["k1"].sum()))
    # события, у которых гэп = tp панели (потеряны) или = tc (применены не туда) среди 396
    gp = {(r.ticker, r.gap) for r in ev_all.itertuples()}
    print("в 396 строках: tp панели == гэп годного события:", int(sum((t, p) in {(r.ticker, r.gap) for r in ok.itertuples()} for t, p in zip(df["ticker"], df["tp"]))),
          "| tc == гэп годного события:", int(sum((t, p) in {(r.ticker, r.gap) for r in ok.itertuples()} for t, p in zip(df["ticker"], df["tc"]))))
    # знание остановки в календаре на 2022-01-26..2022-02-25
    dd = days[(days >= "2022-02-18") & (days <= "2022-03-31")]
    print("файл календаря 2022-02-18..03-31:", dd.dt.strftime("%m-%d").tolist())
    pdates = pd.DatetimeIndex(panel_dates)
    print("панель 2022-02-18..03-31:", pdates[(pdates >= "2022-02-18") & (pdates <= "2022-03-31")].strftime("%m-%d").tolist())
    pickle.dump(dict(D=D, ok=ok, ev_all=ev_all, df396=df), open(Q.SCR + "strange.pkl", "wb"))


if __name__ == "__main__":
    main()
