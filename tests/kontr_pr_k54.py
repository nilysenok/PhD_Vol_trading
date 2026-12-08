"""K54: общее для тестов `test_kontr_pr_k54_*` — синтетика блоков `polosa_chas`, `polosa_den` и поля `razryv_otkr.porog_likvid` (10-минутные бары руками, помощники K28, K51). Сети и настоящих данных нет.

День — бары с началом 09:50 + 10·i минут (i = 0…54, последний бар 18:50): часы 10:00 … 18:00 по шесть баров. Бар задаётся `(минута суток, open, high, low, close)`; `den_chasov(zakr)` — день из девяти
часов, закрытия часов `zakr` (бар 09:50 — плоский на закрытии первого часа, если не задан `p0`), все цены внутри часа равны закрытию. `izm = {(номер часа 0…8, номер бара в часе 0…5): (o, h, l, c)}` — замена бара.
Независимые формулы (циклы, `statistics`) — `etalon_chas`, `etalon_den`.
"""
import statistics

import numpy as np
import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import signaly

COMM = K.COMM
CHASOV = 9


def den_chasov(zakr, p0=None, izm=None, propusk=()):
    """День из девяти часов: [(минута, o, h, l, c)]; propusk — минуты суток, баров с которыми нет (неполный час)."""
    p0 = zakr[0] if p0 is None else p0
    bary = [(590, p0, p0, p0, p0)]
    for h, c in enumerate(zakr):
        for i in range(6):
            o, hi, lo, cl = (izm or {}).get((h, i), (c, c, c, c))
            bary.append((600 + 60 * h + 10 * i, o, hi, lo, cl))
    return [b for b in bary if b[0] not in propusk]


def df_dnej(dni, start="2015-01-05", obem=1e6):
    rows = []
    for d, bary in zip(K.daty(len(dni), start), dni):
        rows += [(d + pd.Timedelta(minutes=m), o, h, l, c, obem, "osnovnaya") for m, o, h, l, c in bary]
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume", "sessiya"])


def istochnik(dni, sob=None, tikery=None, start="2015-01-05"):
    """Источник: одна бумага AFLT (dni) либо {тикер: дни} (tikery); start — первый день (рабочий)."""
    dfs = {t: df_dnej(d, start) for t, d in (tikery or {"AFLT": dni}).items()}
    n = max(len(d) for d in (tikery or {"AFLT": dni}).values())
    return signaly.Istochnik(lambda tf: dfs, lambda tf: K.indeks_df(n), sob)


def porog(dl, kr=None):
    return {"dlinnye": dl, "korotkie": dl if kr is None else kr}


def blok_chas(sila="polosa", okno=5, kd=2.0, kk=None, cel=0.5, s="10:00", po="16:00", maks=None, zapret=None):
    return {"sila": sila, "okno": okno, "porog_storon": porog(kd, kk), "cel": cel, "s": s, "po": po, "maks_signalov": maks, "zapret_korotkih": zapret}


def blok_den(sila="polosa", okno=5, kd=2.0, kk=None, dnej=5, cel=None, maks=None, zapret=None):
    return {"sila": sila, "okno": okno, "porog_storon": porog(kd, kk), "dnej": dnej, "cel": cel, "maks_signalov": maks, "zapret_korotkih": zapret}


def variant_(imya, b1, b2=None, napravleniya="obe", pr_kw=None, **kw):
    """Вариант с блоком `imya` у обеих стратегий: S1 — блок b1 (`z`), S2 — b2 (`polosa`; по умолчанию b1 с sila = polosa)."""
    b2 = b2 or {**b1, "sila": "polosa"}
    if imya == "polosa_den":                                  # у дневной: цель только у S1 (по умолчанию 0,5), у S2 её нет
        b1, b2 = {**b1, "cel": 0.5 if b1.get("cel") is None else b1["cel"]}, {**b2, "cel": None}
    d = lambda b: K.pravila_d(imya, b, napravleniya, **(pr_kw or {}))
    return K.variant_(d({**b1, "sila": "z"}), d(b2), **kw)


def pravila(imya, blok, sid="S2", napravleniya="obe", pr_kw=None):
    """Набор правил S1 (`z`) либо S2 (`polosa`) с блоком `imya`; поля блока — `blok`."""
    return getattr(variant_(imya, blok, {**blok, "sila": "polosa"}, napravleniya, pr_kw), sid)


def sdelki(modul, dd, p, e=0, chislo=None, sob=None, dop=None, start="2015-01-05"):
    """Сделки `modul.sdelki` по бумаге AFLT: [(бар входа, цена входа, бар выхода, цена выхода, сторона)]; фильтры не мешают (dop — свои)."""
    from moex_volatility.kontr.pravila import vnutridnevnye as vn
    vh = istochnik(dd, sob, None, start).ryad("10m", "osnovnaya", "AFLT", sob is not None, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), dop or (np.ones(vh.n, dtype=bool),) * 2, p, e, 0, chislo)


def bary_ryada(dd):
    """Бары ряда AFLT (по индексу бара в ряду): [(день, минута, o, h, l, c)]."""
    return [(k, *b) for k, den in enumerate(dd) for b in den]


# ---- независимые формулы ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def etalon_chas(dni, sila, okno, kd, kk, s="10:00", po="16:00"):
    """{(день, час): (+1 | −1, база цели)} — сигналы часовых баров по независимой формуле. dni — [[(минута, o, h, l, c)]]: часовой бар — шесть баров hh:00 … hh:50; в ряд входят только полные часы;
    текущий бар в окно не входит; часы, чей последний бар — последний бар дня, сигнала не дают; z — последние `okno` определённые доходности, polosa — последние `okno` закрытий."""
    ser = []
    for k, den in enumerate(dni):
        m = {x[0]: x[1:] for x in den}
        for hh in range(10, 19):
            if all(hh * 60 + 10 * i in m for i in range(6)):
                ser.append((k, hh, m[hh * 60 + 50][3], max(m) == hh * 60 + 50, den[0][1]))
    ch = {(k, hh): c for k, hh, c, _, _ in ser}
    r = []
    for k, hh, c, _, o0 in ser:
        base = ch.get((k, hh - 1), o0 if hh == 10 else None)
        r.append(None if base is None else (c / base - 1.0, base))
    out = {}
    for j, (k, hh, c, posl, _) in enumerate(ser):
        if posl or not (int(s[:2]) <= hh <= int(po[:2])):
            continue
        if sila == "polosa":
            w = [x[2] for x in ser[max(0, j - okno):j]] if j >= okno else None
            if w is None or max(w) == min(w):
                continue
            mu, sd = statistics.mean(w), statistics.stdev(w)
            if c < mu - kd * sd:
                out[(k, hh)] = (1, mu)
            elif c > mu + kk * sd:
                out[(k, hh)] = (-1, mu)
            continue
        if r[j] is None:
            continue
        pred = [x[0] for x in r[:j] if x is not None][-okno:]
        if len(pred) < okno or max(pred) == min(pred):
            continue
        sd = statistics.stdev(pred)
        if r[j][0] <= -kd * sd:
            out[(k, hh)] = (1, r[j][1])
        elif r[j][0] >= kk * sd:
            out[(k, hh)] = (-1, r[j][1])
    return out


def etalon_den(cl, sila, okno, kd, kk):
    """{день: (+1 | −1, R3)} — сигналы дневных закрытий cl по независимой формуле (циклы): polosa — окно из `okno` закрытий до D−1 включительно, z — R3 против σ дневных доходностей за `okno` дней до D−3."""
    out = {}
    for k in range(len(cl)):
        if sila == "polosa":
            if k < okno:
                continue
            w = cl[k - okno:k]
            if max(w) == min(w):
                continue
            mu, sd = statistics.mean(w), statistics.stdev(w)
            if cl[k] < mu - kd * sd:
                out[k] = (1, None)
            elif cl[k] > mu + kk * sd:
                out[k] = (-1, None)
            continue
        if k < okno + 3:
            continue
        w = [cl[d] / cl[d - 1] - 1.0 for d in range(k - 3 - okno + 1, k - 2)]
        if max(w) == min(w):
            continue
        sd, r3 = statistics.stdev(w), cl[k] / cl[k - 3] - 1.0
        if r3 <= -kd * sd * 3 ** 0.5:
            out[k] = (1, r3)
        elif r3 >= kk * sd * 3 ** 0.5:
            out[k] = (-1, r3)
    return out


def sluchajnye_dni(rng, n_dnej, propuski=0.0, shag=0.004):
    """Случайное блуждание: n_dnej дней по 55 баров (o, h, l, c); бар начинается с закрытия предыдущего; propuski — доля баров, выброшенных наугад (неполные часы)."""
    p, dni = 100.0, []
    for _ in range(n_dnej):
        den = []
        for i in range(55):
            c = p * (1.0 + rng.normal(0.0, shag))
            den.append((590 + 10 * i, p, max(p, c) * 1.0005, min(p, c) * 0.9995, c))
            p = c
        dni.append([b for b in den if b[0] == 590 or rng.random() >= propuski])
    return dni
