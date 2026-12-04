"""L6: расчёт показателей S5/S6 подхода A из позиций (формулы L2 — исходные скрипты, Д7).

Определения (одно на показатель):
  Шарп            mean(excess)·√252 / std(total, ddof=1) (stage5_msp.py:268); торговый — mean(r)·√252/std(r), r без ставки;
  доходность      Σ чистой дневной доходности / (n_дней/252) · 100 (stage5_msp.py:150-152);
  экспозиция      среднее |позиция| · 100;
  sdelok_otrezkov отрезок ненулевой позиции одного знака (разворот = 2; l2_sdelki.journal);
  sdelok_vhodov   переходы |pos| из 0 в >0 (stage5_msp.py:137-138); сделок в год = входы / (n_дней/252);
  просадка        max(пик − cumsum) чистой доходности, %; в таблицах — отрицательное число (stage5_msp.py:141-144);
  доля прибыльных доля дней с позицией, где чистая доходность > 0 (stage5_msp.py:147-148);
  Шарп по схеме печати  портфель stage5b (пропуск = 0, делитель 17; источник — msp/perstrat_results.csv):
                  S5 W2_InvVol, S6 W1_EW; Шарп при равных весах — stage5 (среднее по бумагам со строкой на дату;
                  msp/msp_results.csv). Шарп по годам — срез года из ряда портфеля за весь период;
  доходность в годах: торговая — без ставки; полная — со ставкой на свободный капитал (portfolio_total).
Комиссия 0,05 % (Y.COMM).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_sdelki as K  # noqa: E402
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402
import l6_vhod as I  # noqa: E402

YEARS = [2022, 2023, 2024, 2025, 2026]  # l2_yadro.OOS_YEARS без 2026: хвост там отбрасывается
SHEMA_PECHATI = {"S5": "W2_InvVol", "S6": "W1_EW"}


def portfel_vesa(d, rf, scheme, years=YEARS, comm=Y.COMM):
    """l2_vesa.portfolio_weighted с явным списком тестовых годов (для П2 — с 2026: веса по данным до года)."""
    I.proverit_daty(d, "позиции (portfel_vesa)")
    net, ap = V.wide_net(d, comm)
    chunks = []
    n = net.shape[1]
    for y in years:
        m = (net.index >= pd.Timestamp(f"{y}-01-01")) & (net.index < pd.Timestamp(f"{y + 1}-01-01"))
        if not m.any():
            continue
        train = net[net.index < pd.Timestamp(f"{y}-01-01")]
        w = np.ones(n) / n if len(train) < 30 else V.weights(train)[scheme]
        # Ложные флаги FP в matmul (numpy + Accelerate на macOS: «divide by zero / overflow / invalid» при конечных
        # входах и результате) глушатся адресно, только на этих двух произведениях; результат проверяется на конечность.
        with np.errstate(all="ignore"):
            r, e = net[m].values @ w, ap[m].values @ w
        if not (np.isfinite(r).all() and np.isfinite(e).all()):
            raise ValueError(f"портфель {y}: нечисловые значения в произведении весов на доходности")
        chunks.append(pd.DataFrame({"portfolio_return": r, "portfolio_exposure": e}, index=net.index[m]))
    port = pd.concat(chunks).sort_index()
    port["turnover"] = 0.0
    return Y.finish(port, rf)


def portfel_pechat(st, d, rf, years=YEARS):
    """Схема печати (stage5b, perstrat_results.csv): S5 — W2_InvVol, S6 — W1_EW (пропуск = 0, делитель 17)."""
    return portfel_vesa(d, rf, SHEMA_PECHATI[st], years)


def metriki_bumagi(d, rf, comm=Y.COMM):
    """Строка на бумагу: торговый Шарп (как per_ticker_stats), Шарп со ставкой по формуле печати,
    доходность, экспозиция, сделки (отрезки), входы из нуля, дни в позиции, просадка, доли прибыльных."""
    I.proverit_daty(d, "позиции (metriki_bumagi)")
    rows = []
    for tk, g in d.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        s = Y.per_ticker_stats(g, comm)
        t = Y.ticker_net(g, comm).set_index("date")
        port = pd.DataFrame({"portfolio_return": t["net"], "portfolio_exposure": t["abs_pos"], "turnover": 0.0})
        m = Y.metrics(Y.finish(port, rf))
        tr, _ = K.journal(g, comm)
        rows.append({"ticker": tk, "sharpe_trading": s["sharpe_trading"], "sharpe_stavka": m["sharpe"],
                     "ann_ret_pct": s["ann_ret_pct"], "exposure": s["exposure"], "sdelok": len(tr),
                     "vhodov_iz_nulya": s["entries"], "dney_v_pozicii": int((g["position"].abs() > 0).sum()),
                     "max_dd_pct": s["max_dd_pct"], "win_rate_dney": s["win_rate"],
                     "win_rate_sdelok": float((tr["rezultat"] > 0).mean() * 100) if len(tr) else 0.0,
                     "sdelok_vyigr": int((tr["rezultat"] > 0).sum()), "n_days": s["n_days"],
                     "trades_yr": s["trades_yr"]})
    return pd.DataFrame(rows)


def pokazateli(st, d, rf, years=YEARS):
    """Шесть показателей печати: Шарп схемы печати и пять средних по 17 бумагам (stage5: нули входят);
    sharpe_ravnye — Шарп при равных весах (stage5), справочно."""
    tbl = metriki_bumagi(d, rf)
    port = portfel_pechat(st, d, rf, years)
    return {"sharpe": Y.metrics(port)["sharpe"], "sharpe_ravnye": Y.metrics(Y.portfolio_ew(d, rf))["sharpe"], "ann_ret_pct": tbl["ann_ret_pct"].mean(),
            "exposure": tbl["exposure"].mean(), "trades_yr": tbl["trades_yr"].mean(),
            "max_dd_pct": -tbl["max_dd_pct"].mean(), "win_rate": tbl["win_rate_dney"].mean()}, tbl, port


def korrelyaciya(d5, d6, rf):
    """Корреляция дневных торговых доходностей портфелей S5 и S6 (равные веса, stage5); со ставкой — рядом."""
    a, b = Y.portfolio_ew(d5, rf), Y.portfolio_ew(d6, rf)
    return {k: float(a[k].corr(b[k])) for k in ("portfolio_return", "portfolio_total")}


def bez_bumagi(d, rf, tk):
    """Равные веса без одной бумаги (stage5)."""
    return Y.metrics(Y.portfolio_ew(d[d["ticker"] != tk], rf))


def sdelok_po_godam(d):
    """Сделки по году входа (год решения): (отрезки одного знака, входы из нуля)."""
    tr, _ = K.journal(d)
    otr = pd.to_datetime(tr["vhod"]).dt.year.value_counts().to_dict()
    vh = {}
    for _, g in d.sort_values(["ticker", "date"]).groupby("ticker"):
        a = g["position"].abs().values > 0
        for y in g["date"].dt.year.values[1:][a[1:] & ~a[:-1]]:
            vh[int(y)] = vh.get(int(y), 0) + 1
    return otr, vh


def nulevaya_vol(d, years=YEARS):
    """Число бумаг с нулевой волатильностью в обучающем окне года (позиций не было). W2_InvVol даёт им вес 1/1e-10,
    то есть при k > 0 весь вес схемы печати уходит на них (stage5b:107-111). 2022 — равные веса, окна нет."""
    net, _ = V.wide_net(d)
    out = {}
    for y in years:
        train = net[net.index < pd.Timestamp(f"{y}-01-01")]
        out[y] = int((train.std() < 1e-9).sum()) if len(train) >= 30 else None
    return out


def po_godam(st, d, rf, years=YEARS):
    """Шарп и показатели по календарным годам; ряды считаются на всём периоде, режутся по году (комиссия на границе
    года учтена, как в L7). Доходность — два столбца: торговая (без ставки) и полная (со ставкой на свободный капитал)."""
    ew, pech = Y.portfolio_ew(d, rf), portfel_pechat(st, d, rf, years)
    (otr, vh), nv = sdelok_po_godam(d), nulevaya_vol(d, years)
    rows = []
    for y in years:
        e, p = ew[ew.index.year == y], pech[pech.index.year == y]
        if not len(e):
            continue
        me, mp = Y.metrics(e), Y.metrics(p)
        plosk = bool(nv[y]) and abs(mp["sharpe"]) < 1e-3
        rows.append({"god": y, "dnej": len(e), "sharpe_ravnye_vesa": me["sharpe"], "sharpe_skhema_pechati": mp["sharpe"],
                     "sharpe_torgovyj_ravnye_vesa": me["sharpe_trading"], "sharpe_torgovyj_skhema_pechati": mp["sharpe_trading"],
                     "dohodnost_torgovaya_pct": float(e["portfolio_return"].sum() * 100),
                     "dohodnost_polnaya_pct": float(e["portfolio_total"].sum() * 100),
                     "ekspoziciya_pct": me["exposure"], "sdelok_vhodov_goda": vh.get(y, 0),
                     "sdelok_otrezkov_goda": int(otr.get(y, 0)),
                     "bumag_s_nulevoj_vol_v_obuchenii": "" if nv[y] is None else nv[y],
                     "pometka": "плоский портфель: вес только у бумаг без позиций, Шарп 0 по построению, не оценка; "
                                  "торговый Шарп схемы — на весах ~1e-10, тоже не оценка" if plosk else ""})
    return rows
