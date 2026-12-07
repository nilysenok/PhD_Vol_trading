"""K30: таблица «без лучших дней» (условие (е) карточки 20, слова владельца К-032: «результат не должен теряться без трёх лучших дней»).

Дневной результат — `trading_ret` дневного ряда портфеля (тот, по которому считается Шарп основной таблицы): торговая доходность после комиссии, от ставки не зависит,
поэтому порядок дней не зависит от ставки. N дней с наибольшим результатом (при равенстве — более ранний) заменяются нулём: `trading_ret` дня := 0, а `total_ret`
и `excess_ret` дня уменьшаются на прежний результат (доход свободных денег ФДР, маржа и ставка дня не меняются); число дней, ставка и шкала (G) прежние.
Шарп — тот же избыточный (`metriki.pokazateli_portfelya`). `dolya_luchshih_pct` = Σ результата этих дней / Σ результата за период, %; при сумме ≤ 0 — пусто.
Определения — `DVIZHOK.md`, «Дополнение K30».
"""
import numpy as np
import pandas as pd

from .. import metriki
from . import para, pokazateli_schet as ps

KOLONKI = ["variant", "ispolnenie", "opredelenie", "strategiya", "n_dnej", "sharpe", "sharpe_bez", "dolya_luchshih_pct", "daty"]
KOLONKI_VOROT = ["variant", "ispolnenie", "opredelenie", "srez", "strategiya", "n_dnej", "sharpe", "sharpe_bez", "dolya_luchshih_pct", "daty"]


def luchshie(torg, n):
    """Номера n дней с наибольшим результатом: по убыванию, при равенстве — ранний день первым (устойчивая сортировка)."""
    return np.argsort(-np.asarray(torg, float), kind="stable")[:n]


def bez_luchshih(port, n, let=None):
    """(sharpe, sharpe_bez, dolya %, [даты]) по дневному ряду портфеля `port` (`metriki.portfel`); let — G периода (K20) или None (шкала 252)."""
    if len(port) < 2:
        return float("nan"), float("nan"), None, []
    torg = port["trading_ret"].values
    i = luchshie(torg, n)
    snyato = np.zeros(len(port))
    snyato[i] = torg[i]                                          # результат лучших дней; остальные дни — 0
    izm = port.copy()
    for k in ("trading_ret", "total_ret", "excess_ret"):
        izm[k] = port[k].values - snyato
    vse = float(np.sum(torg))
    dolya = float(np.sum(torg[i])) / vse * 100 if vse > 0 else None
    return (metriki.pokazateli_portfelya(port, let)["sharpe_izbytochnyj"], metriki.pokazateli_portfelya(izm, let)["sharpe_izbytochnyj"],
            dolya, [f"{pd.Timestamp(port.index[j]):%Y-%m-%d}" for j in sorted(i)])


def stroki(vid, rez, opredelenie, n, srez=None):
    """Строки таблицы по {e: Rezultat}: исполнение × стратегия (у ворот — ещё `srez`)."""
    out = []
    for e in sorted(rez):
        for sid in ("S1", "S2"):
            rs = getattr(rez[e], sid)
            sh, sb, dl, dt = bez_luchshih(rs.port, n, rez[e].let)
            r = {"variant": vid, "ispolnenie": ps.ISPOLNENIYA[e], "opredelenie": opredelenie, "strategiya": sid, "n_dnej": n,
                 "sharpe": sh, "sharpe_bez": sb, "dolya_luchshih_pct": dl, "daty": ";".join(dt)}
            if srez is not None:
                r["srez"] = srez
            out.append(r)
    return out


def chislo(kart):
    """Ключ карточки круга `bez_luchshih_dnej`: нет ключа — None; иначе целое ≥ 1 (bool и дробные не допускаются), иначе ValueError."""
    if "bez_luchshih_dnej" not in kart:
        return None
    n = kart["bez_luchshih_dnej"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"bez_luchshih_dnej = {n!r}; нужно целое >= 1 или отсутствие ключа")
    return n


def zapisat(katalog, imya, stroki_, vorota=False):
    para.zapisat_tablicu(katalog, imya, stroki_, KOLONKI_VOROT if vorota else KOLONKI)
