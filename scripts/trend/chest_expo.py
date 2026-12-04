"""Л17 (Т-003): таблица «экспозиция и ставка» для CHEST_ITOG.md, раздел (ж): напечатанная база (a_sprav/baza — выбор с годом Y в обучении), R-040 и лучший из всех попыток;
по годам 2022–2025 и за период — экспозиция портфеля ALL/EW, торговый Шарп после комиссии и избыточный Шарп (вычет ставки на занятый капитал). Разность двух Шарпов —
та часть, которую даёт ставка. Ряды — stage5c (`chest_itog.port_series`, ставка диссертации); ничего не подбирается. Данные позже 27.02.2026 не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_itog as IT  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

FILE = "ekspoziciya_stavka.csv"
WHOLE = "2022–2025"
BASE, FAIR = "baza", "R-040"


def year_rows(c, kr, variant, strat):
    """Строки таблицы по ряду портфеля c (stage5c: exposure, total_ret, excess_ret): каждый календарный год и весь период. Экспозиция — среднее mean|позиции| по 17 бумагам
    за дни периода, %; торговый Шарп — по net после комиссии без процента на свободный капитал (`AI.net_series`); избыточный — mean(excess)·√252 / std(total).
    Л18: `trading_ret_pct` — торговая доходность портфеля, % годовых (mean(net)·252·100, как в реестре); `rate_deduction_pct` — среднегодовой вычет ставки на занятый капитал,
    % годовых (mean(net − excess)·252·100): избыточная доходность = торговая − вычет."""
    net, years = AI.net_series(c, kr), c.index.year
    ex = c["excess_ret"].to_numpy(float)
    rows = []
    for y in [int(v) for v in sorted(set(years))] + [None]:
        m = np.ones(len(c), bool) if y is None else years == y
        rows.append({"variant": variant, "strategy": strat, "period": WHOLE if y is None else str(y), "n_sessions": int(m.sum()),
                     "exposure_pct": float(c["exposure"].to_numpy(float)[m].mean() * 100), "sharpe_trading": AI._sh(net[m]),
                     "sharpe_excess": AI._sh(ex[m], c["total_ret"].to_numpy(float)[m]),
                     "rate_deduction_pct": float((net[m] - ex[m]).mean() * 252 * 100), "trading_ret_pct": float(net[m].mean() * 252 * 100)})
    return rows


def variants(best):
    """{метка: позиции}: напечатанная база, R-040 и лучший (если лучший — R-040, он один раз)."""
    out = {BASE: CL.read_pos(AS.OUT / "baza" / CR.OUTS[0]), FAIR: CL.read_pos(CL.OUT / FAIR / CR.OUTS[0])}
    if best not in out:
        out[best] = CL.read_pos(CL.OUT / best / CR.OUTS[0])
    return out


def table(vs):
    kr, rows = CL.kr_diss(), []
    for name, pos in vs.items():
        for s, v in IT.port_series(pos).items():
            rows += year_rows(v[3], kr, name, s)
    return pd.DataFrame(rows)


def gap_rows(t, best):
    """Разрыв «напечатанная база − лучший» за весь период по каждой стратегии: по торговому Шарпу, по избыточному и часть разрыва, которую даёт вычет ставки
    (разрыв избыточного − разрыв торгового); то же для R-040."""
    out = []
    for s in CL.STRATS:
        w = t[(t["strategy"] == s) & (t["period"] == WHOLE)].set_index("variant")
        for other in dict.fromkeys((best, FAIR)):
            a, b = w.loc[BASE], w.loc[other]
            gt, ge = a["sharpe_trading"] - b["sharpe_trading"], a["sharpe_excess"] - b["sharpe_excess"]
            out.append({"strategy": s, "variant": other, "gap_trading": gt, "gap_excess": ge, "gap_rate": ge - gt,
                        "expo_base": a["exposure_pct"], "expo_variant": b["exposure_pct"]})
    return pd.DataFrame(out)


def gap_pct_rows(t, best):
    """Л18: разрыв «база − вариант» за весь период в % годовых. Избыточная доходность = торговая − вычет ставки; разрыв по избыточной = разрыв по торговой + (вычет варианта − вычет базы);
    `share_rate_pct` — доля этой добавки (разность вычетов) в разрыве по избыточной доходности (отрицательная — у варианта вычет ниже, ставка разрыв сужает)."""
    out = []
    for s in CL.STRATS:
        w = t[(t["strategy"] == s) & (t["period"] == WHOLE)].set_index("variant")
        for other in dict.fromkeys((best, FAIR)):
            a, b = w.loc[BASE], w.loc[other]
            ea, eb = a["trading_ret_pct"] - a["rate_deduction_pct"], b["trading_ret_pct"] - b["rate_deduction_pct"]
            rate = b["rate_deduction_pct"] - a["rate_deduction_pct"]
            out.append({"strategy": s, "variant": other, "excess_ret_base": ea, "excess_ret_variant": eb, "gap_excess_ret": ea - eb,
                        "gap_trading_ret": a["trading_ret_pct"] - b["trading_ret_pct"], "gap_rate_ret": rate,
                        "share_rate_pct": rate / (ea - eb) * 100 if abs(ea - eb) > 1e-12 else float("nan")})
    return pd.DataFrame(out)


if __name__ == "__main__":
    idx = pd.bdate_range("2022-01-03", "2023-12-29")
    kr = pd.Series(0.10, index=idx)
    x = np.tile([0.01, -0.005], len(idx) // 2 + 1)[:len(idx)]
    c = pd.DataFrame({"exposure": 0.5, "total_ret": x, "excess_ret": x - 0.10 / 365 * AI.cal_days(idx), "trading_ret": x}, index=idx)
    r = year_rows(c, kr, "v", "S3")
    assert [q["period"] for q in r] == ["2022", "2023", WHOLE] and all(abs(q["exposure_pct"] - 50.0) < 1e-12 for q in r)
    print("OK")
