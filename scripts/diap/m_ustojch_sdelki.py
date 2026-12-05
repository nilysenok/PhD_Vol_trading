"""M8c: вклад отдельных сделок в итог варианта (замечание круга 3, ch3_chisla № 1: «планка держится на одной сделке»).
Сделка — отрезок ненулевой позиции одного знака на бумаге от входа из нуля (или разворота) до выхода; разворот делит отрезок
(l2_sdelki.journal). Доход сделки — сумма чистой дневной логарифмической доходности отрезка после комиссии (вход и выход,
l2_yadro.COMM); сумма доходов всех сделок бумаги равна сумме её чистой доходности. Доход «всего» в процентах — как он входит
в доходность портфеля равных весов: сумма доходов сделок / число бумаг таблицы · 100. Доход одной сделки в тексте — в процентах
по бумаге. «Без сделки» — позиции бумаги на барах этой сделки обнулены (комиссия соседей пересчитывается по новому ряду позиций),
портфель — те же равные веса, делитель прежний."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import a_obshchee as A  # noqa: E402
import l2_sdelki as L  # noqa: E402
import l2_yadro as Y  # noqa: E402

POMETKA_NE_PLYUS = "доход всего ≤ 0: доля крупнейшей сделки не определена"
POMETKA_NET_SDELOK = "в периоде нет сделок"


def sdelki(d):
    """Таблица сделок (l2_sdelki.journal), по убыванию дохода (`rezultat`); при равных — по порядку входа. Вход: таблица позиций
    формата l7 (date, ticker, position, daily_gross_return)."""
    tr, _ = L.journal(d)
    return tr.sort_values(["rezultat", "trade_id"], ascending=[False, True], kind="stable").reset_index(drop=True)


def obnulit(d, spisok):
    """Копия таблицы позиций, где позиции и валовая доходность бумаги на барах каждой сделки списка (вход … последний бар в
    позиции) равны нулю."""
    d2 = d.copy()
    for r in spisok.itertuples():
        m = (d2["ticker"] == r.ticker) & (d2["date"] >= pd.Timestamp(r.vhod)) & (d2["date"] <= pd.Timestamp(r.posl_den))
        d2.loc[m, ["position", "daily_gross_return"]] = 0.0
    return d2


def sharpe_portfelya(d, rf, goda):
    """Шарп портфеля равных весов (делитель — число бумаг таблицы) по годам `goda`, имеющимся в таблице."""
    god = [y for y in goda if (d["date"].dt.year == y).any()]
    return float(Y.metrics(A.portfel_ravnye(d, rf, god))["sharpe"])


def opisanie(r):
    """Текст сделки: бумага, дата входа — дата последнего бара в позиции, сторона, доход по бумаге в процентах (запятая)."""
    storona = "длинная" if r.storona == "long" else "короткая"
    dohod = f"{r.rezultat * 100.0:+.2f}".replace(".", ",")
    return f"{r.ticker}, {pd.Timestamp(r.vhod).date()} — {pd.Timestamp(r.posl_den).date()}, {storona}, {dohod} %"


def stroka_sdelok(d, rf, goda):
    """Одна строка таблицы m_ustojch_sdelki (без идентификации варианта): число входов, торговавших бумаг, доход всего и доля
    крупнейшей сделки, она сама, Шарп без неё и без двух крупнейших, доля прибыльных сделок."""
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    tr = sdelki(d)
    n = d["ticker"].nunique()
    vsego = float(tr["rezultat"].sum())
    st = Y.stats_table(d)
    stroka = {"vhodov": int(st["entries"].sum()), "bumag_torgovalo": int(tr["ticker"].nunique()),
              "dohod_vsego_pct": vsego / n * 100.0, "dolya_dohoda_krupnejshej_sdelki": np.nan, "krupnejshaya_sdelka": "",
              "sharpe_bez_krupnejshej_sdelki": np.nan, "sharpe_bez_dvuh_krupnejshih": np.nan,
              "dolya_pribylnyh_sdelok": np.nan, "pometka": POMETKA_NET_SDELOK, "sdelok": len(tr),
              "dohod_krupnejshej_pct": np.nan}
    if not len(tr):
        return stroka
    top = tr.iloc[0]
    stroka.update({"krupnejshaya_sdelka": opisanie(top), "dohod_krupnejshej_pct": float(top["rezultat"]) / n * 100.0,
                   "sharpe_bez_krupnejshej_sdelki": sharpe_portfelya(obnulit(d, tr.iloc[:1]), rf, goda),
                   "dolya_pribylnyh_sdelok": float((tr["rezultat"] > 0).mean()), "pometka": ""})
    if len(tr) >= 2:
        stroka["sharpe_bez_dvuh_krupnejshih"] = sharpe_portfelya(obnulit(d, tr.iloc[:2]), rf, goda)
    if vsego > 0:
        stroka["dolya_dohoda_krupnejshej_sdelki"] = float(top["rezultat"]) / vsego
    else:
        stroka["pometka"] = POMETKA_NE_PLYUS
    return stroka
