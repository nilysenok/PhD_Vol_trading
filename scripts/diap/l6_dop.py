"""L6: справочные строки об устройстве периода (l6_spravochnye): даты и выходные, «лет» по двум делителям, сделок в год при обоих,
входы в последний день периода; бумага без позиций в таблице «без бумаги» (меняется только делитель 17 → 16).

Показатели не меняются: строки только поясняют, откуда берётся делитель n/252 и что стоит за разностью «без бумаги».
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_raschet as R  # noqa: E402
from l6_stavka import stroka_chisla  # noqa: E402

Y = R.Y
NET_POZ = "бумага без позиций"


def delitel_n_na_n1(d, rf):
    """Шарп портфеля равных весов (делитель n), умноженного на n/(n−1): то, что даёт исключение бумаги без позиций (делитель n−1)."""
    n = d["ticker"].nunique()
    port = R.portfel_ravnye(d, rf)[["portfolio_return", "portfolio_exposure", "turnover"]] * (n / (n - 1))
    return Y.metrics(Y.finish(port, rf))["sharpe"]


def primechanie_bez_pozicij(d, rf, tk):
    """(текст, число) для строки «без бумаги» с равными весами; число — Шарп базового портфеля × n/(n−1). У бумаги с позициями — ("", nan)."""
    if (d.loc[d["ticker"] == tk, "position"].abs() > 0).any():
        return "", float("nan")
    n, x = d["ticker"].nunique(), delitel_n_na_n1(d, rf)
    return (f"{NET_POZ}: изменение Шарпа — только от делителя {n - 1} вместо {n}; проверка: тот же портфель × {n}/{n - 1} "
            f"даёт {x:.6f}"), x


def vhody_v_poslednij_den(d):
    """Бумаги, у которых на последней дате периода позиция открыта из нуля: комиссия на входе списана, дохода ещё нет."""
    d = d.sort_values(["ticker", "date"])
    pred = d.groupby("ticker")["position"].shift().fillna(0.0)
    m = (d["date"] == d["date"].max()) & (d["position"].abs() > 0) & (pred.abs() == 0)
    return sorted(d.loc[m, "ticker"])


def stroki_perioda(dd, res):
    """Строки периодов P1, P2 по S5 и S6: число дат, из них в выходные, «лет» по делителю генератора и календарных, сделок в год при
    обоих делителях (среднее по бумагам входов из нуля), входы в последний день. res[период][стратегия] = (показатели, таблица, портфель)."""
    rows = []
    for per in ("P1", "P2"):
        for st in ("S5", "S6"):
            d, tbl = dd[per][st], res[per][st][1]
            dt = pd.DatetimeIndex(sorted(d["date"].unique()))
            gen, kal = len(dt) / Y.BPY, ((dt.max() - dt.min()).days + 1) / 365.25
            tk = vhody_v_poslednij_den(d)
            rows += [
                stroka_chisla("chislo_dat_perioda", per, st, len(dt), f"дат с позициями {dt.min():%d.%m.%Y}–{dt.max():%d.%m.%Y}"),
                stroka_chisla("dat_v_vyhodnye", per, st, int((dt.dayofweek >= 5).sum()), "из них на субботу и воскресенье; делитель n/252 их считает днями"),
                stroka_chisla("let_po_delitelyu_generatora", per, st, gen, f"число дат / {Y.BPY}"),
                stroka_chisla("let_kalendarnyh", per, st, kal, "календарных дней периода / 365,25"),
                stroka_chisla("sdelok_v_god_delitel_generatora", per, st, float(tbl["trades_yr"].mean()),
                              "среднее по бумагам: входы из нуля / (дат бумаги / 252) — как в печати"),
                stroka_chisla("sdelok_v_god_kalendarnyj_delitel", per, st, float(tbl["vhodov_iz_nulya"].mean() / kal),
                              "среднее по бумагам: входы из нуля / календарных лет периода"),
                stroka_chisla("vhodov_v_poslednij_den", per, st, len(tk),
                              f"входов в последний день периода: {len(tk)} (комиссия списана, результата ещё нет)" + (f"; {' '.join(tk)}" if tk else ""))]
    return rows
