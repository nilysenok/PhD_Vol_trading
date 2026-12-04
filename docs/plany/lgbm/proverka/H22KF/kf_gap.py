"""Дата гэпа 2022–2025 против цены (ночной провал open/close_prev основной сессии), правило T+1 с 2023-07-31, остановка 2022; PIT объявления и дата гэпа по календарю файла против сессий панели."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402

OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF/"


def main():
    S = pickle.load(open(Q.SCR + "strange.pkl", "rb"))
    ok, D = S["ok"], S["D"]
    g2 = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))["g2"]
    bars = Q.bars_full()
    px = {t: g.sort_values("date").reset_index(drop=True) for t, g in bars.groupby("ticker")}
    days = Q.read_days()
    P = Q.read_panel()
    panel_dates = np.unique(P["date"].to_numpy("datetime64[ns]"))
    rows = []
    for r in ok[ok["gap"] >= "2022-01-01"].itertuples():
        b = px[r.ticker]
        ex = np.log(1 - r.dps_b / b.loc[b["date"] < r.gap, "close"].iloc[-1]) if (b["date"] < r.gap).any() else np.nan
        on = {}
        for k in range(-3, 4):
            i = int(np.searchsorted(b["date"].to_numpy("datetime64[ns]"), r.gap.to_datetime64())) + k
            on[k] = float(np.log(b["open"].iat[i] / b["close"].iat[i - 1])) if 1 <= i < len(b) else np.nan
        k_min = min(on, key=lambda k: on[k] if np.isfinite(on[k]) else 9)
        gd_cal = Q.gap_date(r.record_date, days.to_numpy("datetime64[ns]")) if r.record_date <= days.max() else pd.NaT
        rows.append(dict(ticker=r.ticker, record=r.record_date.date(), gap=r.gap.date(), regime="T+1" if r.record_date >= Q.T1_OT else "T+2", exp=float(ex), on0=on[0], argmin_offset=k_min,
                         share=float(-ex), status=r.status, gap_by_file=None if pd.isna(gd_cal) else gd_cal.date(), same_as_file=(pd.notna(gd_cal) and gd_cal == r.gap)))
    G = pd.DataFrame(rows)
    G.to_csv(OUT + "kf_gap_2022.csv", index=False)
    big = G[G["share"] >= 0.02]
    print("событий с гэпом ≥ 2022-01-01:", len(G), "| с DPS/P ≥ 2 %:", len(big))
    for rg in ("T+2", "T+1"):
        b2 = big[big["regime"] == rg]
        print(f" режим {rg}: событий {len(b2)}, наибольший провал ровно в день гэпа: {int((b2['argmin_offset'] == 0).sum())}; смещение −1: {int((b2['argmin_offset'] == -1).sum())}; +1: {int((b2['argmin_offset'] == 1).sum())}; прочее: {int((~b2['argmin_offset'].isin([-1, 0, 1])).sum())}")
        print("   на день гэпа провал ≥ половины ожидаемого:", int((b2["on0"] <= b2["exp"] / 2).sum()))
    print(G[(G["argmin_offset"] != 0) & (G["share"] >= 0.02)][["ticker", "record", "gap", "regime", "exp", "on0", "argmin_offset"]].to_string())
    gf = G[G["gap_by_file"].notna()]
    print("гэп по файлу календаря (дни торгов) против гэпа по сессиям панели: событий с обоими", len(gf), "расхождений", int((~gf["same_as_file"]).sum()))
    print(gf[~gf["same_as_file"]][["ticker", "record", "gap", "gap_by_file"]].to_string())
    # применённые строки: запас объявление → d
    app = []
    for i in np.where(g2 > 0)[0]:
        d, t, tp = D["date"].iat[i], D["ticker"].iat[i], D["tc"].iat[i]
        e = ok[(ok["ticker"] == t) & (ok["gap"] == tp)]
        for r in e.itertuples():
            app.append(((D["date"] <= d).sum(), int(np.searchsorted(panel_dates, d.to_datetime64()) - np.searchsorted(panel_dates, r.announce_pit.to_datetime64())), r.announce_pit <= d, d.year))
    A = pd.DataFrame(app, columns=["_", "margin_sessions", "announce_le_d", "year"])
    print("применённых событий в строках:", len(A), "| нарушений announce ≤ d:", int((~A["announce_le_d"]).sum()), "| запас объявление→d, сессий: min", int(A["margin_sessions"].min()), "медиана", int(A["margin_sessions"].median()),
          "| ≤ 5:", int((A["margin_sessions"] <= 5).sum()), "| 2022–2025 min", int(A[A["year"] >= 2022]["margin_sessions"].min()))
    print("события с объявлением позже d (все кандидаты-строки):", ok[ok["status"] == "объявлено_позже_d"][["ticker", "record_date", "gap", "announce_pit"]].to_string())


if __name__ == "__main__":
    main()
