"""K6: шесть показателей и корреляция S1–S2 по позициям периода 2022–2025 при исполнении e (комиссия оценки 0,05 %, портфель 1/17).

Функции `metriki.py` — те же, что в A2 (`a_tablicy.znacheniya`): `metriki_bumagi` по бумагам (средние по 17), `portfel` + `pokazateli_portfelya`
для избыточного Шарпа, `korrelyaciya` по торговым рядам портфелей. Для e=0 результат равен `a_tablicy.znacheniya` (тест).
У бумаг разные наборы дат (пропуски торгов): ряды бумаги считаются по её собственным строкам (позиция «до» — предыдущая строка бумаги, как в
`metriki.chistaya`), в портфель идут на объединении дат, отсутствующая дата = 0 (как `fillna(0)` в `sverka.portfel_strategii`).
Позиция до первой строки периода — 0; склейка годов (позиции разных наборов) — конкатенация строк. Позиции бумаг — список массивов
(…, m_бумаги) в порядке `Period.bumagi`. Просадка возвращается положительной (как `metriki_bumagi`).
"""
import numpy as np
import pandas as pd

from .. import dannye, metriki, run_a
from . import tri_ispolneniya as isp

KLYUCHI = ("sharpe_izbytochnyj", "dohodnost_pct", "ekspoziciya_pct", "sdelok_v_god", "prosadka_pct", "pribylnyh_pct")


class Period:
    """Строки 2022–2025 каждой бумаги, цены, ставка на объединении дат. kub — Kub."""

    def __init__(self, kub):
        self.bumagi = kub.bumagi()
        self.a, self.b, self.lr, self.lo, self.lc, dts = {}, {}, [], [], [], []
        for t in self.bumagi:
            c = kub.ceny(t)
            d = c["dates"]
            m = np.where((d >= dannye.OCENKA_START) & (d <= dannye.OCENKA_KONEC))[0]
            a, b = int(m[0]), int(m[-1]) + 1
            self.a[t], self.b[t] = a, b
            self.lr.append(c["lr"][a:b])
            self.lo.append(c["lo"][a:b])
            self.lc.append(c["lc"][a:b])
            dts.append(d[a:b])
        self.daty = dts[0]
        for d in dts[1:]:
            self.daty = self.daty.union(d)
        self.idx = [self.daty.get_indexer(d) for d in dts]
        rf, kr, self.stavka, _ = run_a._stavka_dlya_kod(self.daty)
        self.rf, self.kr = rf.reindex(self.daty).values, kr.reindex(self.daty).values

    def pozicii_bloka(self, kub, sid, ks):
        """Список по бумагам: позиции комбинаций ks (срез или индексы) на строках периода бумаги, int8 (Kb, m_бумаги)."""
        return [np.asarray(kub.poz(sid, t)[ks, self.a[t]:self.b[t]], np.int8) for t in self.bumagi]


def net_i_q(per, plist, e, c=metriki.KOMISSIYA):
    """plist — позиции по бумагам (…, m_t). Возвращает net, q на объединении дат: (…, 17, M)."""
    lead = np.shape(plist[0])[:-1]
    net, q = np.zeros(lead + (len(plist), len(per.daty))), np.zeros(lead + (len(plist), len(per.daty)))
    for i, p in enumerate(plist):
        p = np.asarray(p, float)
        net[..., i, per.idx[i]] = isp.chistaya(p, e, per.lr[i], per.lo[i], per.lc[i], c)
        q[..., i, per.idx[i]] = isp.v_pozicii(p, e)
    return net, q


def _iz_net(per, net, q):
    """net, q: (17, M). Возвращает (шесть показателей, торговый ряд портфеля)."""
    met = [metriki.metriki_bumagi(q[i, ix], net[i, ix]) for i, ix in enumerate(per.idx)]
    port = metriki.portfel(pd.DataFrame(net.T, index=per.daty), pd.DataFrame(np.abs(q).T, index=per.daty), per.rf, per.kr)
    v = [metriki.pokazateli_portfelya(port)["sharpe_izbytochnyj"]] + [float(np.mean([m[k] for m in met])) for k in KLYUCHI[1:]]
    return v, port["trading_ret"].values


def pokazateli_kombinacii(per, plist, e, c=metriki.KOMISSIYA):
    """Одна стратегия: позиции по бумагам -> (шесть показателей, торговый ряд портфеля)."""
    net, q = net_i_q(per, plist, e, c)
    return _iz_net(per, net, q)


def pokazateli_klejki(per, poz, e, c=metriki.KOMISSIYA):
    """poz: {sid: {ticker: позиции строк периода}} -> {(sid, ключ): значение, ('S1/S2','korrelyaciya'): ...}."""
    out, trad = {}, {}
    for sid, d in poz.items():
        v, trad[sid] = pokazateli_kombinacii(per, [d[t] for t in per.bumagi], e, c)
        out.update({(sid, k): x for k, x in zip(KLYUCHI, v)})
    if len(trad) == 2:
        out[("S1/S2", "korrelyaciya")] = metriki.korrelyaciya(trad["S1"], trad["S2"])
    return out


def poz_perioda_iz_klejki(kub, per, kl, sid):
    """{ticker: позиции строк периода} из клеток klejka() (годы подряд, строки года в порядке дат)."""
    out = {}
    for t in per.bumagi:
        out[t] = np.concatenate([kl[(sid, t, g)]["poz"] for g in (2022, 2023, 2024, 2025)])
        assert len(out[t]) == per.b[t] - per.a[t], f"{t}: {len(out[t])} строк против периода {per.b[t] - per.a[t]}"
    return out
