"""G4: п. 3 — странности результата ворот (описательно, разложение готовых рядов по строкам; новых рядов нет).
(а) 2022: без даты цели и плановая ≠ фактической; (б) 2025: плановая ≠ фактической — причина, поправка «не на ту дату», вклад в М17; (в) 2017–2019 без даты цели; (г) разность со старым календарём по годам."""
import pickle
import sys

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_own as Q  # noqa: E402
import km_cal as KC  # noqa: E402

O, C, K = Q.O, Q.C, Q.K


def qrow(D, f):
    return O.ql(D["rv"].to_numpy(), f)


def contrib(D, qa, qb, mask):
    """Вклад строк mask в М17(a) − М17(b): (1/17) Σ_t (1/n_t) Σ_{строки mask бумаги t} (q_a − q_b). Знак «+»: a хуже b."""
    t = D["ticker"].to_numpy()
    n = pd.Series(t).map(pd.Series(t).value_counts()).to_numpy()
    w = np.where(mask, (qa - qb) / n / len(np.unique(t)), 0.0)
    return float(w.sum())


def main():
    S = pickle.load(open(Q.SCR + "own_full_k.pkl", "rb"))
    D, st, g2, tcal, coef, M, du, X = S["D"], S["S"]["main"], S["g2"], pd.to_datetime(pd.Series(S["tp_cal"])).to_numpy(), S["coef"], S["M"], S["du"], S["X"]
    yr = D["date"].dt.year.to_numpy()
    tp = D["tp"].to_numpy()
    nat_c, nat_p = pd.isna(tcal), pd.isna(tp)
    diff = ~nat_c & ~nat_p & (tcal != tp)
    print("строк", len(D), "| tcal NaT", int(nat_c.sum()), "| tp (панель) NaT", int(nat_p.sum()), "| plan ≠ fact (оба заданы):", int(diff.sum()))
    tab = pd.DataFrame({"y": yr, "rows": 1, "no_date": nat_c, "tp_nat": nat_p, "differs": diff}).groupby("y").sum()
    print(tab.to_string())
    # ---------- (а) 2022 ----------
    print("== (а) 2022")
    m = nat_c & (yr == 2022)
    dd = pd.DatetimeIndex(D.loc[m, "date"].unique())
    print(f"без даты цели: {int(m.sum())} строк = {len(dd)} дат d × {int(m.sum() / len(dd))} бумаг; d {dd.min().date()} … {dd.max().date()}")
    m = diff & (yr == 2022)
    dd = pd.DatetimeIndex(D.loc[m, "date"].unique())
    ex = D.loc[m].assign(tcal=tcal[m]).drop_duplicates("date")[["date", "tcal", "tp"]]
    print(f"плановая ≠ фактической: {int(m.sum())} строк = {len(dd)} дат d × {int(m.sum() / len(dd))}; d {dd.min().date()} … {dd.max().date()}; бумаг {D.loc[m, 'ticker'].nunique()}")
    print(ex.head(3).to_string(), "\n ...\n", ex.tail(3).to_string())
    # ---------- общий разбор расхождений по причинам ----------
    cal, facts, proj, pdts = KC.default_cal(True)
    Pn = Q.read_panel()
    pdates = {t: g["date"].to_numpy("datetime64[ns]") for t, g in Pn.groupby("ticker")}
    rows = np.flatnonzero(diff)
    why = np.empty(len(D), dtype=object)
    why[:] = ""
    sweeps = {d: vis for d, vis in cal.sweep([pd.Timestamp(x) for x in np.unique(D["date"].to_numpy("datetime64[ns]")[rows])])}
    nweek = np.zeros(len(D), int)
    nwd = np.zeros(len(D), int)
    nextra = np.zeros(len(D), int)
    for i in rows:
        d, t = D["date"].iat[i], D["ticker"].iat[i]
        vis, td = sweeps[d], pdates[t]
        hi = max(tcal[i], tp[i])
        cs = vis[(vis > d.to_datetime64()) & (vis <= hi)]
        ts = td[(td > d.to_datetime64()) & (td <= hi)]
        miss = np.setdiff1d(cs, ts)
        ext = np.setdiff1d(ts, cs)
        dow = pd.DatetimeIndex(miss).dayofweek
        nweek[i], nwd[i], nextra[i] = int((dow >= 5).sum()), int((dow < 5).sum()), len(ext)
        stop = ((pd.DatetimeIndex(miss) >= "2022-02-28") & (pd.DatetimeIndex(miss) <= "2022-03-23")).sum()
        why[i] = "остановка 2022" if stop else ("нет сессий выходного дня у бумаги" if len(miss) and (dow >= 5).all() else ("будни без торгов бумаги" if len(miss) and (dow < 5).all() else ("смешано" if len(miss) else "лишние даты бумаги")))
    wt = pd.DataFrame({"y": yr[rows], "why": why[rows], "t": D["ticker"].to_numpy()[rows]})
    print("== причины расхождений плановая ≠ фактической по годам:")
    print(wt.groupby(["y", "why"]).size().to_string())
    print("== (б) 2025: бумаги с расхождением (строк):", wt[wt.y == 2025].groupby("t").size().to_dict())
    # ---------- категория и поправка «не на ту дату» ----------
    e = Q.read_exp()
    cat_p = np.full(len(D), -1)
    for i in rows:
        ev = Q.exp_visible(e, D["date"].iat[i])
        cat_p[i] = int(Q.cat2([pd.Timestamp(tp[i])], ev)[0])
    r_idx = np.searchsorted(du, D["date"].to_numpy("datetime64[ns]"))
    coef_p = np.zeros(len(D))
    coef_p[rows] = M[r_idx[rows], cat_p[rows]]
    cat_c = S["tcat"][r_idx]
    wrongcat = diff & (cat_c != cat_p)
    wrongcoef = diff & (np.abs(coef - coef_p) > 1e-15)
    k1_wrong = diff & (g2 > 0)
    print("== категория цели по календарю ≠ по панели бумаги:", {int(y): int((wrongcat & (yr == y)).sum()) for y in range(2017, 2026) if (wrongcat & (yr == y)).any()})
    print("   поправка коэффициента ≠ (по фактической дате):", {int(y): int((wrongcoef & (yr == y)).sum()) for y in range(2017, 2026) if (wrongcoef & (yr == y)).any()}, "| ненулевых |coef|:", int((diff & (coef != 0)).sum()))
    print("   строки K1 (g2>0) среди plan≠fact:", {int(y): int((k1_wrong & (yr == y)).sum()) for y in range(2017, 2026) if (k1_wrong & (yr == y)).any()})
    # K1, которая была бы по фактической дате панели, но не сработала по плану
    cap, cal_, k1 = st["CAP"], st["CAL"], st["K1"]
    q_cap, q_cal, q_k1, q_f3 = qrow(D, cap), qrow(D, cal_), qrow(D, k1), qrow(D, st["F3"])
    for nm, mk in (("2025 plan≠fact", diff & (yr == 2025)), ("2022 plan≠fact", diff & (yr == 2022)), ("2024 plan≠fact", diff & (yr == 2024)), ("все plan≠fact", diff),
                   ("2025 plan≠fact и другая категория", wrongcat & (yr == 2025)), ("2025 plan≠fact и K1", k1_wrong & (yr == 2025)), ("2022 plan≠fact и другая категория", wrongcat & (yr == 2022))):
        print(f"   {nm:36s} строк {int(mk.sum()):5d} | календарный слой (CAL−CAP) в М17: {contrib(D, q_cal, q_cap, mk):+.6f} | K1 (ENSK1−ENS): {contrib(D, q_k1, q_cal, mk):+.6f} | доля в М17 ENS.K (потеря строк): {contrib(D, q_cal, 0 * q_cal, mk) / Q.m17(D, cal_) * 100:.2f} %")
    print("   календарный слой на всех строках: ", f"{contrib(D, q_cal, q_cap, np.ones(len(D), bool)):+.6f}", "| K1 на всех:", f"{contrib(D, q_k1, q_cal, np.ones(len(D), bool)):+.6f}")
    # ---------- (в) 2017–2019 ----------
    print("== (в) без даты цели по годам d:", {int(y): int((nat_c & (yr == y)).sum()) for y in range(2017, 2026) if (nat_c & (yr == y)).any()})
    for y in (2017, 2018, 2019, 2022):
        dd = pd.DatetimeIndex(D.loc[nat_c & (yr == y), "date"].unique())
        print(f"   {y}: {len(dd)} дат d: {dd.min().date()} … {dd.max().date()}")
    # потерянные строки K1 (событие с гэпом на tp панели, tcal = NaT)
    gp, _ = K.g2_rows(D.assign(tp_cal=D["tp"]), None, S["evg"], Q.bars_full())
    lost = (gp > 0) & (g2 == 0)
    print("   строк K1, потерянных из-за отсутствия даты цели/расхождения даты (было бы по tp панели):", {int(y): int((lost & (yr == y)).sum()) for y in range(2017, 2026) if (lost & (yr == y)).any()},
          "| из них tcal NaT:", int((lost & nat_c).sum()), "| tcal ≠ tp:", int((lost & diff).sum()))
    # ---------- (г) старый календарь ----------
    print("== (г) старый календарь → новый")
    old = {nm: pd.read_parquet(Q.AUT + f"{d}/{nm}.full.h22.parquet").assign(date=lambda x: pd.to_datetime(x["date"])).sort_values(["date", "ticker"]).reset_index(drop=True)
           for nm, d in (("H22-11.ENS", "h22g"), ("H22-18.ENSK1", "h22k"))}
    new = {"H22-11.ENS": cal_, "H22-18.ENSK1": k1}
    days_old = Q0_days()
    _, tcat_old, tgt_old = Q.Q0.calendar_full(X, du, days_old, e)
    told = tgt_old[r_idx]
    got = pd.isna(told) & ~pd.isna(tcal)
    changed = ~pd.isna(told) & ~pd.isna(tcal) & (told != tcal)
    print("   строки: получили дату цели", {int(y): int((got & (yr == y)).sum()) for y in range(2017, 2026) if (got & (yr == y)).any()}, "| сменили дату цели:", int(changed.sum()), "| потеряли:", int((~pd.isna(told) & pd.isna(tcal)).sum()))
    cat_old = tcat_old[r_idx]
    print("   сменили категорию цели:", int(((cat_old != cat_c) & ~pd.isna(told) & ~pd.isna(tcal)).sum()))
    for nm in new:
        a = old[nm]
        assert (a["date"].to_numpy() == D["date"].to_numpy()).all() and (a["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
        qo, qn = qrow(D, a["f"].to_numpy()), qrow(D, new[nm])
        ch = np.abs(np.log(a["f"].to_numpy()) - np.log(new[nm])) > 1e-12
        tot = Q.m17(D, a["f"].to_numpy()) - Q.m17(D, new[nm])
        print(f"   {nm}: М17 старый {Q.m17(D, a['f'].to_numpy()):.6f} → новый {Q.m17(D, new[nm]):.6f}; разность {tot:+.6f}; строк с изменённым прогнозом {int(ch.sum())}")
        parts = {int(y): (int((ch & (yr == y)).sum()), contrib(D, qo, qn, yr == y)) for y in range(2017, 2026)}
        print("     по годам (строк изменено, вклад в старый−новый):", {y: (n, round(v, 6)) for y, (n, v) in parts.items() if n})
        print("     сумма вкладов", round(sum(v for _, v in parts.values()), 9), "| разность", round(tot, 9), "| |Δ|", abs(sum(v for _, v in parts.values()) - tot))
        for nm2, mk in (("получили дату цели", got), ("сменили дату цели", changed)):
            print(f"       {nm2}: строк {int(mk.sum())}, вклад {contrib(D, qo, qn, mk):+.6f}")
    # K1: гэп-строки старый/новый
    ga = pd.read_parquet(Q.AUT + "h22k/H22-18.ENSK1.full.h22.parquet")
    print("   строк гэпа K1 (g2>0): старый", int((ga["g2"] > 0).sum()), "→ новый", int((g2 > 0).sum()), "; по годам d новый:", {int(y): int(((g2 > 0) & (yr == y)).sum()) for y in range(2017, 2026)})
    old_g = (ga.assign(date=pd.to_datetime(ga["date"])).sort_values(["date", "ticker"])["g2"].to_numpy() > 0)
    print("   старый по годам:", {int(y): int((old_g & (yr == y)).sum()) for y in range(2017, 2026)}, "| потеряли K1:", int((old_g & ~(g2 > 0)).sum()))
    pickle.dump(dict(diff=diff, wrongcat=wrongcat, cat_p=cat_p, why=why), open(Q.SCR + "strange_k.pkl", "wb"))


def Q0_days():
    return Q.Q0.read_days()


if __name__ == "__main__":
    main()
