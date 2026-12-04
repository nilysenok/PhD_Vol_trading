"""L7: оценка позиций вариантов — комиссия 0,05 %, формулы печати (l2_yadro, l2_vesa, l2_metriki, без правок).

Определения (Д7, общие с L6):
  sharpe_ew        «Шарп при равных весах» — формула stage5b W1_EW: пропуск = 0, делитель = число бумаг (17), как у
                   владельца («равные веса по всем 17 бумагам»); sharpe_torgovyj — тот же портфель без ставки;
  sharpe_srednee_po_bumagam_s_dannymi  определение stage5 (среднее по бумагам со строкой на дату) — только для
                   сверки с l2_svod.csv и файлами печати;
  sharpe_pechat    «Шарп по схеме печати» — формула stage5b: пропуск = 0, делитель = число бумаг (17);
                   S5 — W2_InvVol (веса по данным до 1 января года), S6 — W1_EW (совпадает с sharpe_ew);
  prosadka_pct     отрицательное число, %: среднее по бумагам max(running max − cumsum) чистой доходности;
  sdelok_vhodov    входы из нуля (stage5_msp.py:137-138), сумма по бумагам;
  sdelok_otrezkov  отрезки ненулевой позиции одного знака, разворот = 2 (l2_sdelki.journal), сумма по бумагам.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_vesa as V  # noqa: E402,F401  (тесты патчат O.V.wide_net; сам портфель — в a_obshchee)
import l2_yadro as Y  # noqa: E402
from a_obshchee import (HVOST_GOD, LAST, P1_END, SHEMA_PECHATI, START, ZNAKOV_CSV, portfel_ravnye,  # noqa: E402
                        portfel_vesa)  # схема печати, равные веса, границы периодов — одни на L6 и L7

PERIODY = {"P1": (f"{START.date()}..{P1_END.date()}", P1_END), "P2": (f"{START.date()}..{LAST.date()}", LAST)}
SVOD_KOLONKI = ["variant", "strategiya", "period", "diapazon", "sharpe_ew", "sharpe_ew_ryad_dissertacii",
                "sharpe_srednee_po_bumagam_s_dannymi", "sharpe_srednee_ryad_dissertacii", "sharpe_pechat",
                "sharpe_pechat_ryad_dissertacii", "shema_pechati", "sharpe_torgovyj", "dohodnost_pct", "ekspoziciya_pct",
                "sdelok_vhodov_v_god", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "sdelok_vhodov", "sdelok_otrezkov",
                "bumag_bez_pozicij", "bumagi_bez_pozicij", "dnej"]


def chislo_otrezkov(pos):
    """Отрезки ненулевой позиции одного знака; разворот +1 → −1 без паузы — два (как l2_sdelki.journal)."""
    s = np.sign(np.asarray(pos, dtype=float))
    prev = np.concatenate([[0.0], s[:-1]])
    return int(np.sum((s != 0) & (s != prev)))


def sharpy_ryada(d, rf, strat, goda):
    """(портфель равных весов, три Шарпа со ставкой `rf`: равные веса, среднее по бумагам с данными stage5, схема печати)."""
    ew = portfel_ravnye(d, rf, goda)
    return ew, (Y.metrics(ew)["sharpe"], Y.metrics(Y.portfolio_ew(d, rf))["sharpe"],
                Y.metrics(portfel_vesa(d, rf, SHEMA_PECHATI[strat], goda))["sharpe"])


def ocenit(pos, rf, strat, konec, rf2=None):
    """Показатели одного варианта×стратегии за период до `konec` (pos: date, ticker, position, daily_gross_return).
    Шарпы со ставкой — при основном ряду `rf` и (двойники `*_ryad_dissertacii`) при ряде диссертации `rf2` (нет — тот же ряд)."""
    d = pos[pos["date"] <= konec].sort_values(["ticker", "date"]).reset_index(drop=True)
    goda = [y for y in Y.OOS_YEARS + [HVOST_GOD] if (d["date"].dt.year == y).any()]
    ew, (sh_ew, sh_s5, sh) = sharpy_ryada(d, rf, strat, goda)
    sh2_ew, sh2_s5, sh2 = (sh_ew, sh_s5, sh) if rf2 is None else sharpy_ryada(d, rf2, strat, goda)[1]
    me = Y.metrics(ew)
    t = Y.stats_table(d)
    t["otrezkov"] = [chislo_otrezkov(d.loc[d["ticker"] == tk, "position"]) for tk in t["ticker"]]
    bez = sorted(t.loc[t["exposure"] == 0, "ticker"])
    return d, ew, {
        "sharpe_ew": sh_ew, "sharpe_ew_ryad_dissertacii": sh2_ew, "sharpe_srednee_po_bumagam_s_dannymi": sh_s5,
        "sharpe_srednee_ryad_dissertacii": sh2_s5, "sharpe_pechat": sh, "sharpe_pechat_ryad_dissertacii": sh2,
        "shema_pechati": SHEMA_PECHATI[strat],
        "sharpe_torgovyj": me["sharpe_trading"], "dohodnost_pct": t["ann_ret_pct"].mean(),
        "ekspoziciya_pct": t["exposure"].mean(), "sdelok_vhodov_v_god": t["trades_yr"].mean(),
        "prosadka_pct": -t["max_dd_pct"].mean(), "dolya_pribylnyh_dnej_pct": t["win_rate"].mean(),
        "sdelok_vhodov": int(t["entries"].sum()), "sdelok_otrezkov": int(t["otrezkov"].sum()),
        "bumag_bez_pozicij": len(bez), "bumagi_bez_pozicij": " ".join(bez), "dnej": me["n_days"]}, t


def tablicy(poz, rf, rf2=None):
    """(svod, po_godam, po_tikeram) для позиций poz: variant, strategy, ticker, date, position, daily_gross_return.
    rf — основной ряд ставки, rf2 — справочный ряд диссертации (двойники `*_ryad_dissertacii`; нет — тот же ряд)."""
    svod, godam, tikeram = [], [], []
    for (v, sname), g in poz.groupby(["variant", "strategy"], sort=True):
        strat = sname[:2]
        for p, (diap, konec) in PERIODY.items():
            d, ew, row, t = ocenit(g, rf, strat, konec, rf2)
            ew2 = ew if rf2 is None else portfel_ravnye(d, rf2, [y for y in Y.OOS_YEARS + [HVOST_GOD] if (d["date"].dt.year == y).any()])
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
                                  "sharpe_ew_ryad_dissertacii": Y.metrics(ew2[ew2.index.year == y])["sharpe"],
                                  "dnej": len(e), "primechanie": "" if y != HVOST_GOD else
                                  f"{len(e)} дней, не годовой показатель"})
    r = lambda df: df.round(ZNAKOV_CSV)  # noqa: E731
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
