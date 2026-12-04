"""L7: оценка позиций вариантов — комиссия 0,05 %, формулы печати (l2_yadro, l2_vesa, l2_metriki, без правок).

Определения (Д7, общие с L6):
  sharpe_ew        «Шарп при равных весах» — определение stage5: среднее по бумагам со строкой на дату;
  sharpe_pechat    «Шарп по схеме печати» — формула stage5b: пропуск = 0, делитель = число бумаг (17);
                   S5 — W2_InvVol (веса по данным до 1 января года), S6 — равные;
  prosadka_pct     отрицательное число, %: среднее по бумагам max(running max − cumsum) чистой доходности;
  sdelok_vhodov    входы из нуля (stage5_msp.py:137-138), сумма по бумагам;
  sdelok_otrezkov  отрезки ненулевой позиции одного знака, разворот = 2 (l2_sdelki.journal), сумма по бумагам.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402

# numpy на macOS (Accelerate) даёт ложные «divide by zero / overflow / invalid value encountered in matmul» на
# матричных произведениях весов в vesa_po_godam; заглушены только они (как в l2_metriki), прочее видно.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)
P1_KONEC = pd.Timestamp("2025-12-31")
PERIODY = {"P1": ("2022-01-03..2025-12-30", P1_KONEC), "P2": ("2022-01-03..2026-02-03", Y.LAST)}
# Схема весов печати (l2_metriki.SCHEME для подхода A): S5 — W2_InvVol, S6 — равные (stage5b)
SHEMA_PECHATI = {"S5": "W2_InvVol", "S6": "W1_EW"}
SVOD_KOLONKI = ["variant", "strategiya", "period", "diapazon", "sharpe_ew", "sharpe_pechat", "shema_pechati",
                "sharpe_torgovyj", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
                "dolya_pribylnyh_dnej_pct", "sdelok_vhodov", "sdelok_otrezkov", "bumag_bez_pozicij",
                "bumagi_bez_pozicij", "dnej"]
HVOST_GOD = 2026


def chislo_otrezkov(pos):
    """Отрезки ненулевой позиции одного знака; разворот +1 → −1 без паузы — два (как l2_sdelki.journal)."""
    s = np.sign(np.asarray(pos, dtype=float))
    prev = np.concatenate([[0.0], s[:-1]])
    return int(np.sum((s != 0) & (s != prev)))


def vesa_po_godam(d, rf, shema, goda):
    """Как l2_vesa.portfolio_weighted, но список годов задаётся: веса года — по данным до 1 января года."""
    net, ap = V.wide_net(d, Y.COMM)
    chunks = []
    for y in goda:
        m = (net.index >= pd.Timestamp(f"{y}-01-01")) & (net.index < pd.Timestamp(f"{y + 1}-01-01"))
        if not m.any():
            continue
        train = net[net.index < pd.Timestamp(f"{y}-01-01")]
        n = net.shape[1]
        w = np.ones(n) / n if len(train) < 30 else V.weights(train)[shema]
        chunks.append(pd.DataFrame({"portfolio_return": net[m].values @ w,
                                    "portfolio_exposure": ap[m].values @ w}, index=net.index[m]))
    port = pd.concat(chunks).sort_index()
    port["turnover"] = 0.0
    return Y.finish(port, rf)


def ocenit(pos, rf, strat, konec):
    """Показатели одного варианта×стратегии за период до `konec` (pos: date, ticker, position, daily_gross_return)."""
    d = pos[pos["date"] <= konec].sort_values(["ticker", "date"]).reset_index(drop=True)
    ew = Y.portfolio_ew(d, rf)
    me = Y.metrics(ew)
    goda = [y for y in Y.OOS_YEARS + [2026] if (d["date"].dt.year == y).any()]
    sh = Y.metrics(vesa_po_godam(d, rf, SHEMA_PECHATI[strat], goda))["sharpe"]
    t = Y.stats_table(d)
    t["otrezkov"] = [chislo_otrezkov(d.loc[d["ticker"] == tk, "position"]) for tk in t["ticker"]]
    bez = sorted(t.loc[t["exposure"] == 0, "ticker"])
    return d, ew, {
        "sharpe_ew": me["sharpe"], "sharpe_pechat": sh, "shema_pechati": SHEMA_PECHATI[strat],
        "sharpe_torgovyj": me["sharpe_trading"], "dohodnost_pct": t["ann_ret_pct"].mean(),
        "ekspoziciya_pct": t["exposure"].mean(), "sdelok_vhodov_v_god": t["trades_yr"].mean(),
        "prosadka_pct": -t["max_dd_pct"].mean(), "dolya_pribylnyh_dnej_pct": t["win_rate"].mean(),
        "sdelok_vhodov": int(t["entries"].sum()), "sdelok_otrezkov": int(t["otrezkov"].sum()),
        "bumag_bez_pozicij": len(bez), "bumagi_bez_pozicij": " ".join(bez), "dnej": me["n_days"]}, t


def tablicy(poz, rf):
    """(svod, po_godam, po_tikeram) для позиций poz: variant, strategy, ticker, date, position, daily_gross_return."""
    svod, godam, tikeram = [], [], []
    for (v, sname), g in poz.groupby(["variant", "strategy"], sort=True):
        strat = sname[:2]
        for p, (diap, konec) in PERIODY.items():
            d, ew, row, t = ocenit(g, rf, strat, konec)
            svod.append({"variant": v, "strategiya": strat, "period": p, "diapazon": diap, **row})
            tk = d.assign(net=Y.ticker_net(d)["net"].values).groupby("ticker")["net"].sum() * 100
            tt = t.set_index("ticker")
            for ticker in sorted(tt.index):
                tikeram.append({"variant": v, "strategiya": strat, "period": p, "ticker": ticker,
                                "dohodnost_summa_pct": tk[ticker], "dohodnost_god_pct": tt.loc[ticker, "ann_ret_pct"],
                                "sdelok_vhodov": int(tt.loc[ticker, "entries"]),
                                "sdelok_otrezkov": int(tt.loc[ticker, "otrezkov"])})
            for y in (Y.OOS_YEARS if p == "P1" else [HVOST_GOD]):  # хвост 2026 — из ряда П2
                e = ew[ew.index.year == y]
                if len(e):
                    godam.append({"variant": v, "strategiya": strat, "god": y, "sharpe_ew": Y.metrics(e)["sharpe"],
                                  "dnej": len(e), "primechanie": "" if y != HVOST_GOD else
                                  f"{len(e)} дней, не годовой показатель"})
    r = lambda df: df.round(4)  # noqa: E731
    return (r(pd.DataFrame(svod, columns=SVOD_KOLONKI)), r(pd.DataFrame(godam)), r(pd.DataFrame(tikeram)))


def _nabor(s):
    return {json.dumps(x, sort_keys=True) for x in json.loads(s)} if isinstance(s, str) and s else set()


def sravnenie_parametrov(prm, poz):
    """Сколько (бумага, год) у V1, V2, V3 отличаются от V0: набор десяти параметров и позиции года."""
    rows = []
    p0 = prm[prm["variant"] == "V0"].set_index(["strategy", "ticker", "test_year"])
    q0 = poz[poz["variant"] == "V0"].set_index(["strategy", "ticker", "test_year", "date"])["position"]
    for v in ("V1", "V2", "V3"):
        pv = prm[prm["variant"] == v].set_index(["strategy", "ticker", "test_year"])
        qv = poz[poz["variant"] == v].set_index(["strategy", "ticker", "test_year", "date"])["position"]
        for sname in sorted(prm["strategy"].unique()):
            for god in [*sorted(prm["test_year"].unique()), "все"]:
                ks = [k for k in pv.index if k[0] == sname and (god == "все" or k[2] == god)]
                otl = [k for k in ks if _nabor(pv.loc[k, "parametry_json"]) != _nabor(p0.loc[k, "parametry_json"])]
                inter = [len(_nabor(pv.loc[k, "parametry_json"]) & _nabor(p0.loc[k, "parametry_json"])) for k in ks]
                kk = {k for k in ks}
                dp = pd.concat([qv[[i for i in qv.index if i[:3] in kk]].rename("v"),
                                q0[[i for i in q0.index if i[:3] in kk]].rename("v0")], axis=1).fillna(0.0)
                bad = {i[:3] for i in dp.index[(dp["v"] - dp["v0"]).abs() > 0]}
                rows.append({"variant": v, "strategiya": sname[:2], "god": god, "kluchej": len(ks),
                             "nabor_otlichaetsya": len(otl), "srednee_peresechenie_iz_10": round(np.mean(inter), 3),
                             "pozicii_otlichayutsya": len(bad)})
    return pd.DataFrame(rows)
