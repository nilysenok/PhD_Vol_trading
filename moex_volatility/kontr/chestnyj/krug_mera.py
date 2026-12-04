"""K7: показатели круга при дробных позициях, отклонения, мера и планка (PRAVILA.md).

Показатели — функции `metriki.py` через `portfel_e.net_i_q`. Отличие от `portfel_e._iz_net` одно: в `metriki_bumagi` вместо q идёт индикатор |q| > 0
(экспозиция бумаги = доля дней с позицией ≠ 0; для целых позиций число то же); портфельная экспозиция в `metriki.portfel` — среднее |q| (капитал в позиции).
Просадка возвращается отрицательной (как цель).
"""
import numpy as np
import pandas as pd

from .. import metriki
from . import portfel_e

KL = portfel_e.KLYUCHI
CELI = {"S1": (2.00, 4.3, 4.1, 2.1, -6.0, 57.1), "S2": (1.98, 4.4, 3.9, 1.6, -4.8, 58.8)}
CEL_KORR = 0.67
PLANKI = (5, 10, 20)


def _port(per, net, q):
    return metriki.portfel(pd.DataFrame(net.T, index=per.daty), pd.DataFrame(np.abs(q).T, index=per.daty), per.rf, per.kr)


def ryad_portfelya(per, plist, e):
    """Ряды портфеля 1/17 (trading_ret, total_ret, excess_ret, ekspoziciya) для позиций по бумагам."""
    return _port(per, *portfel_e.net_i_q(per, plist, e))


def _iz_net_dolya(per, net, q):
    """net, q: (17, M) -> (шесть показателей с положительной просадкой, торговый ряд портфеля)."""
    met = [metriki.metriki_bumagi((np.abs(q[i, ix]) > 0).astype(float), net[i, ix]) for i, ix in enumerate(per.idx)]
    port = _port(per, net, q)
    v = [metriki.pokazateli_portfelya(port)["sharpe_izbytochnyj"]] + [float(np.mean([m[k] for m in met])) for k in KL[1:]]
    return v, port["trading_ret"].values


def pokazateli_strategii(per, plist, e):
    """Одна стратегия: позиции по бумагам (в порядке per.bumagi) -> (шесть показателей с положительной просадкой, торговый ряд портфеля)."""
    net, q = portfel_e.net_i_q(per, plist, e)
    return _iz_net_dolya(per, net, q)


def pokazateli(per, poz, e):
    """poz: {sid: {ticker: позиции строк периода}} -> {(sid, ключ): значение, ('S1/S2','korrelyaciya'): ...}; просадка со знаком минус."""
    out, trad = {}, {}
    for sid, d in poz.items():
        v, trad[sid] = pokazateli_strategii(per, [d[t] for t in per.bumagi], e)
        out.update({(sid, k): (-x if k == "prosadka_pct" else x) for k, x in zip(KL, v)})
    if len(trad) == 2:
        out[("S1/S2", "korrelyaciya")] = metriki.korrelyaciya(trad["S1"], trad["S2"])
    return out


def po_bumagam(per, pozs, e):
    """Показатели бумаг одной стратегии: список dict (sharpe_torg, dohodnost_pct, vhodov_vsego) в порядке per.bumagi — по собственным строкам бумаги."""
    net, q = portfel_e.net_i_q(per, [pozs[t] for t in per.bumagi], e)
    out = []
    for i, ix in enumerate(per.idx):
        qi = np.abs(q[i, ix]) > 0
        m = metriki.metriki_bumagi(qi.astype(float), net[i, ix])
        out.append({"sharpe_torg": m["sharpe_torg"], "dohodnost_pct": m["dohodnost_pct"],
                    "vhodov_vsego": int(np.sum(qi[1:] & ~qi[:-1]))})
    return out


def otkloneniya(zn):
    """12 отклонений в % ((значение − цель)/|цель|·100) в порядке S1, S2 × шесть показателей."""
    return {(s, k): (zn[(s, k)] - c) / abs(c) * 100 for s in ("S1", "S2") for k, c in zip(KL, CELI[s])}


def mera(otkl):
    """Мера = максимум |отклонения| по 12 числам (корреляция не входит)."""
    return max(abs(x) for x in otkl.values())


def planka(m):
    return next((f"±{p} %" for p in PLANKI if m <= p), "нет")


def vyrozhdennyj(ekspoziciya_s1, ekspoziciya_s2):
    """PRAVILA, дополнение 05.12: вырожденный, если экспозиция S1 < половины цели (2,05 %) или S2 < половины цели (1,95 %) при данном исполнении."""
    return bool(ekspoziciya_s1 < 0.5 * CELI["S1"][2] or ekspoziciya_s2 < 0.5 * CELI["S2"][2])
