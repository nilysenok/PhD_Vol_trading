"""K36: общее для тестов `test_kontr_pr_k36_*` — синтетика полей `razryv_otkr.maks`, `razryv_otkr.stop` (10-минутные бары руками, помощник K28) и `dop.ibs`, `dop.shirota` (дневной движок,
дневные бары руками). Сети и настоящих данных нет.

Дневной движок: 40 дневных баров, база S1 — z цены (окно 20, порог 2,0, `vhod.baza = cena`), бар 25 — закрытие 90 (длинный сигнал) либо 110 (короткий), остальные бары плоские по 100;
в базе единственный сигнал — на баре 25. Источник — словарь {тикер: DataFrame}.
"""
import numpy as np
import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import shirota, signaly, variant

pl, mut, ro, istochnik, COMM = K.pl, K.mut, K.ro, K.istochnik, K.COMM
N, T = 40, 25
VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
BUMAGI = shirota.BUMAGI


def df_bary(bary, propustit=(), start="2020-01-01"):
    """Дневные бары из [(open, high, low, close)]; номера из `propustit` — баров нет (строки не создаются)."""
    d = pd.bdate_range(start, periods=len(bary))
    rows = [(d[i], *b, 1000.0, "den") for i, b in enumerate(bary) if i not in propustit]
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume", "sessiya"])


def bary_zakrytij(c):
    """Бары по закрытиям: open = предыдущее закрытие, high/low — на 0,01 шире."""
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    return list(zip(o, np.maximum(o, c) + 0.01, np.minimum(o, c) - 0.01, c))


def bary_t(b25, fon=100.0):
    """40 плоских баров (fon), бар 25 — b25 = (open, high, low, close)."""
    return [(fon,) * 4] * T + [tuple(b25)] + [(fon,) * 4] * (N - T - 1)


def pravilo(dop=None, napravleniya="obe"):
    p = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": VYH, "napravleniya": napravleniya, **({"dop": dop} if dop else {})}
    return variant.iz_slovarya({"id": "k36_d", "S1": p, "S2": p}).S1


def gotov(dfs, dop=None, modul=signaly, **kw):
    """Nabor дневного движка для AFLT; dfs — {тикер: DataFrame} (один DataFrame — только AFLT)."""
    dfs = {"AFLT": dfs} if isinstance(dfs, pd.DataFrame) else dfs
    return modul.gotovit(modul.Istochnik(lambda tf: dfs, lambda tf: None), "AFLT", "S1", pravilo(dop, **kw))


ZAKR_25 = {"dn": 90.0, "up": 112.0, "nt": 100.0}      # закрытие бара 25: «внизу» (z ≈ −4), «вверху» (z ≈ +4), нейтральная бумага


def vselennaya(c25_aflt, drugie, bez_bara=(), budushchee=None):
    """{тикер: DataFrame}: AFLT с закрытием c25_aflt на баре 25; `drugie` — {тикер: 'dn' | 'up' | 'nt'} для остальных бумаг (остальные 17 бумаг, не названные, — не создаются);
    `bez_bara` — тикеры без бара 25 (бар 26 у них закрывается по `budushchee`, если задано: 'dn' | 'up'); все остальные бары плоские по 100 с чередованием 100 / 101 (σ > 0)."""
    def ryad(c25, c26=None):
        c = np.array([100.0 + (t % 2) for t in range(N)])
        c[T] = c25
        if c26 is not None:
            c[T + 1] = c26
        return c
    out = {"AFLT": df_bary(bary_zakrytij(ryad(c25_aflt)))}
    for tk, k in drugie.items():
        if tk in bez_bara:
            c = ryad(ZAKR_25["nt"], ZAKR_25[budushchee] if budushchee else None)
            out[tk] = df_bary(bary_zakrytij(c), propustit=(T,))
        else:
            out[tk] = df_bary(bary_zakrytij(ryad(ZAKR_25[k])))
    return out


def tikery(n, krome="AFLT"):
    return [t for t in BUMAGI if t != krome][:n]
