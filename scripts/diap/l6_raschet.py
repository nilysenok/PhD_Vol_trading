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
                  S5 W2_InvVol, S6 W1_EW; Шарп по годам — срез года из ряда портфеля за весь период;
  Шарп при равных весах  тоже stage5b W1_EW: пропуск = 0, делитель всегда число бумаг (17; без одной бумаги 16) —
                  «равные веса по всем 17 бумагам»; у S6 совпадает со схемой печати. Определение stage5 (среднее по
                  бумагам со строкой на дату; msp_results.csv, l2_ustojch_bumagi.csv) — только столбец
                  sharpe_srednee_po_bumagam_s_dannymi, для сверки с файлами печати;
  доходность в годах: торговая — без ставки; полная — со ставкой на свободный капитал (portfolio_total).
Комиссия 0,05 % (Y.COMM).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_sdelki as K  # noqa: E402
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import (SHEMA_PECHATI, VES_MIN, YEARS, portfel_pechat, portfel_ravnye,  # noqa: E402,F401
                        portfel_vesa, vesa_po_godam)  # портфели и веса — одни, в a_obshchee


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
    sharpe_ravnye — Шарп при равных весах (W1_EW), sharpe_srednee — определение stage5; оба справочно."""
    tbl = metriki_bumagi(d, rf)
    port = portfel_pechat(st, d, rf, years)
    return {"sharpe": Y.metrics(port)["sharpe"], "sharpe_ravnye": Y.metrics(portfel_ravnye(d, rf, years))["sharpe"],
            "sharpe_srednee": Y.metrics(Y.portfolio_ew(d, rf))["sharpe"], "ann_ret_pct": tbl["ann_ret_pct"].mean(),
            "exposure": tbl["exposure"].mean(), "trades_yr": tbl["trades_yr"].mean(),
            "max_dd_pct": -tbl["max_dd_pct"].mean(), "win_rate": tbl["win_rate_dney"].mean()}, tbl, port


def korrelyaciya(d5, d6, rf):
    """Корреляция дневных торговых доходностей портфелей S5 и S6 (равные веса W1_EW); со ставкой — рядом."""
    a, b = portfel_ravnye(d5, rf), portfel_ravnye(d6, rf)
    return {k: float(a[k].corr(b[k])) for k in ("portfolio_return", "portfolio_total")}


def bez_bumagi(d, rf, tk):
    """Равные веса без одной бумаги: W1_EW, делитель 16."""
    return Y.metrics(portfel_ravnye(d[d["ticker"] != tk], rf))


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


def bumagi_s_vesom(d, w, god):
    """Схема печати в году: бумаги с весом > 1e-6, из них — те, что торгуют в этом году (хоть один день |позиция| > 0)."""
    s = d[d["date"].dt.year == god]
    torg = set(s.loc[s["position"].abs() > 0, "ticker"])
    veshchie = sorted(w.index[w > VES_MIN])
    iz_nih = [t for t in veshchie if t in torg]
    return {"bumag_s_vesom": len(veshchie), "bumag_s_vesom_torguyut": len(iz_nih),
            "bumagi_s_vesom": " ".join(veshchie), "bumagi_s_vesom_torguyut": " ".join(iz_nih)}


def po_godam(st, d, rf, years=YEARS, rf2=None):
    """Шарп и показатели по календарным годам; ряды считаются на всём периоде, режутся по году (комиссия на границе
    года учтена, как в L7). Доходность — два столбца: торговая (без ставки) и полная (со ставкой на свободный капитал).
    dat_v_vyhodnye — сколько дат года приходится на субботу и воскресенье (генератор их включил; делитель n/252 считает их днями).
    Шарп и полная доходность — при основном ряду `rf` и (двойники `*_ryad_dissertacii`) при ряде диссертации `rf2` (нет — тот же)."""
    ew, pech = portfel_ravnye(d, rf, years), portfel_pechat(st, d, rf, years)
    ew2, pech2 = (ew, pech) if rf2 is None else (portfel_ravnye(d, rf2, years), portfel_pechat(st, d, rf2, years))
    (otr, vh), nv, ves = sdelok_po_godam(d), nulevaya_vol(d, years), vesa_po_godam(d, SHEMA_PECHATI[st], years)
    rows = []
    for y in years:
        e, p = ew[ew.index.year == y], pech[pech.index.year == y]
        if not len(e):
            continue
        e2, p2 = ew2[ew2.index.year == y], pech2[pech2.index.year == y]
        me, mp, me2, mp2 = Y.metrics(e), Y.metrics(p), Y.metrics(e2), Y.metrics(p2)
        sv = bumagi_s_vesom(d, ves[y], y)
        plosk = sv["bumag_s_vesom_torguyut"] == 0
        rows.append({"god": y, "dnej": len(e), "dat_v_vyhodnye": int((e.index.dayofweek >= 5).sum()), "sharpe_ravnye_vesa": me["sharpe"],
                     "sharpe_ravnye_vesa_ryad_dissertacii": me2["sharpe"], "sharpe_skhema_pechati": mp["sharpe"],
                     "sharpe_skhema_pechati_ryad_dissertacii": mp2["sharpe"],
                     "sharpe_torgovyj_ravnye_vesa": me["sharpe_trading"], "sharpe_torgovyj_skhema_pechati": mp["sharpe_trading"],
                     "dohodnost_torgovaya_pct": float(e["portfolio_return"].sum() * 100),
                     "dohodnost_polnaya_pct": float(e["portfolio_total"].sum() * 100),
                     "dohodnost_polnaya_pct_ryad_dissertacii": float(e2["portfolio_total"].sum() * 100),
                     "ekspoziciya_pct": me["exposure"], "sdelok_vhodov_goda": vh.get(y, 0),
                     "sdelok_otrezkov_goda": int(otr.get(y, 0)),
                     "bumag_s_nulevoj_vol_v_obuchenii": "" if nv[y] is None else nv[y], **sv,
                     "pometka": "плоский портфель: вес только у бумаг без позиций, Шарп 0 по построению, не оценка; "
                                  "торговый Шарп схемы — на исчезающе малых весах, тоже не оценка" if plosk else ""})
    return rows
