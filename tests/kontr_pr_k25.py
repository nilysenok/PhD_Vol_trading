"""K25: общее для тестов `test_kontr_pr_k25_*` — синтетика блока `rang` с известным ответом, карточка, независимые формулы (pandas / простые циклы), мутанты.
Сети и настоящих данных нет.

Известный ответ: 5 бумаг, 8 календарных недель (40 рабочих дней с понедельника 05.01.2015; неделя 8 — последняя ряда индекса, не закрыта). Дневная доходность
бумаги j в неделе w: r = M[w][j] + E[день недели], E — одинаков у всех, сумма E = 0. Окно σ = 5 дней = ровно неделя, поэтому σ у всех бумаг равна σ(E), а
оценка z = (5·M + ΣE)/(σ(E)·√5) упорядочена как M: худшие — с наименьшим M (руками, из таблицы). Открытие бара = закрытие предыдущего (разрывов нет).
"""
import math

import numpy as np
import pandas as pd

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import pokazateli_schet as ps, rang_schet, signaly, variant

TIK = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH")
E = (0.002, -0.001, 0.001, -0.002, 0.0)
M = {1: (0, 0, 0, 0, 0),
     2: (-3, -1, 2, -5, 0), 3: (1, -4, -2, -1, 3), 4: (-2, -3, 1, -1, 2), 5: (2, -6, -4, 1, -2), 6: (-5, 1, -1, -3, 0), 7: (-4, 0, -2, 2, -6),
     8: (1, 1, 1, 1, 1)}             # в единицах 0,001 на день
NED = 8
N = 5 * NED
COMM = 0.0005
# худшие два по неделям 2…7 (руками из таблицы M): после недели w
VYBOR = {2: {"AFLT", "IRAO"}, 3: {"ALRS", "HYDR"}, 4: {"AFLT", "ALRS"}, 5: {"ALRS", "HYDR"}, 6: {"AFLT", "IRAO"}, 7: {"LKOH", "AFLT"}}
PER = ps.Period(pd.Timestamp("2015-01-05"), pd.Timestamp("2015-12-31"), None, 0)


def daty(n=N, start="2015-01-05"):
    return pd.bdate_range(start, periods=n)


def dohodnosti(n=N, m=M):
    """r[j][d] — дневная ln-доходность бумаги j на баре d (бар 0 — 0)."""
    return {j: [0.0] + [m[d // 5 + 1][j] * 0.001 + E[d % 5] for d in range(1, n)] for j in range(len(TIK))}


def df_iz(r, start=100.0, d=None, hook=None):
    """DataFrame баров: close = старт·exp(кумулятивная сумма), open = закрытие предыдущего бара (разрывов нет)."""
    c = start * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    x = pd.DataFrame({"datetime": d if d is not None else daty(len(c)), "open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                      "close": c, "volume": np.full(len(c), 1e6), "sessiya": "den"})
    return x if hook is None else hook(x)


def indeks(n=N, start="2015-01-05", seed=77, rost=0.0005):
    """Индекс с ростом (фильтр рынка «выше средней» открыт при rost > 0)."""
    r = np.random.default_rng(seed).normal(rost, 0.002, n)
    return df_iz(r, 1500.0, daty(n, start))


def bary_zn(n=N, m=M):
    r = dohodnosti(n, m)
    return {t: df_iz(np.array(r[j]), 100.0 + j) for j, t in enumerate(TIK)}


def istochnik(bary=None, ind=None, sobytiya=None):
    bary = bary_zn() if bary is None else bary
    ind = indeks() if ind is None else ind
    return signaly.Istochnik(lambda tf: bary, lambda tf: ind, sobytiya)


def rang_d(sid="S1", okno=1, n=2, sila_okno=5, porog=None, sila=None):
    return {"period": "nedelya", "okno": okno, "n": n, "sila": sila or ("z" if sid == "S1" else "polosa"), "sila_okno": sila_okno, "porog": porog}


def pravila_d(sid="S1", vyhod=None, rang=None, **kw):
    d = {"tf_signala": "1d", "tf_vhoda": "1d", "napravleniya": "dlinnye", "vyhod": vyhod or {"srednyaya": {"tip": "net"}}, "rang": rang or rang_d(sid)}
    d.update(kw)
    return d


def variant_(s1=None, s2=None, vid="rang_t", **kw):
    return variant.iz_slovarya({"id": vid, "S1": s1 or pravila_d("S1"), "S2": s2 or pravila_d("S2"), "den": "fajl", **kw})


def pravila(sid="S1", **kw):
    """Набор правил `sid` с `rang`; kw — как у `pravila_d` (vyhod, rang, фильтры)."""
    v = variant_(pravila_d("S1", **kw) if sid == "S1" else None, pravila_d("S2", **kw) if sid == "S2" else None)
    return getattr(v, sid)


def baru(ist, p, sid="S1", es=(0, 1), bumagi=TIK, n=N):
    return rang_schet.baru(ist, sid, p, es, bumagi, COMM, 0, False, "fajl", {t: (0, n) for t in bumagi})


def schitat(ist, v, es=(0, 1), bumagi=TIK):
    return ps.schitat_variant(ist, v, PER, S.stavka_const, es=es, bumagi=bumagi)


def sostav_pandas(bary, ind, w_okno=1, n=2, sila_okno=5, sila="z", porog=None, dopusk=None):
    """Независимый расчёт состава: pandas rolling, недели — `W-SUN`, L(W) — последний день недели в индексе, последняя неделя индекса не закрыта.
    Возвращает {номер недели по порядку закрытых: [тикеры]}."""
    kal = pd.DatetimeIndex(ind["datetime"])
    nedeli = pd.Series(kal, index=kal).groupby(pd.Grouper(freq="W-SUN")).agg("max").dropna().tolist()[:-1]
    out = {}
    for i, L in enumerate(nedeli):
        s = {}
        for t, df in bary.items():
            c = df.set_index("datetime")["close"]
            if L not in c.index or (dopusk is not None and not dopusk[t][L]):
                continue
            if sila == "z":
                if i < w_okno:
                    continue
                c0 = c[c.index <= nedeli[i - w_okno]]
                if c0.empty:
                    continue
                k = int(((c.index > nedeli[i - w_okno]) & (c.index <= L)).sum())
                r = np.log(c).diff()
                sig = r.rolling(sila_okno).std(ddof=1)[L]
                if not (sig > 0):
                    continue
                s[t] = math.log(c[L] / c0.iloc[-1]) / (sig * math.sqrt(k))
            else:
                w = c[c.index <= L].tail(sila_okno)
                if len(w) < sila_okno or w.std(ddof=1) == 0:
                    continue
                s[t] = (c[L] - w.mean()) / w.std(ddof=1)
        kand = sorted((t for t in s if porog is None or s[t] < -porog), key=lambda t: (s[t], variant.BUMAGI.index(t)))
        out[i + 1] = kand[:n]
    return out


# ---- мутанты: подмена текста модуля (замена обязана найтись ровно один раз), модуль собирается заново -------------------------------------------------------

def mutirovat(modul, staroe, novoe):
    """Копия модуля `modul` с текстовой заменой `staroe` → `novoe` (одно вхождение обязательно). Возвращает новый модуль."""
    import types
    from pathlib import Path
    tekst = Path(modul.__file__).read_text(encoding="utf-8")
    assert tekst.count(staroe) == 1, f"мутант: {staroe!r} встречается {tekst.count(staroe)} раз"
    m = types.ModuleType(modul.__name__ + "_mut")
    m.__package__, m.__file__ = modul.__package__, modul.__file__
    exec(compile(tekst.replace(staroe, novoe), modul.__file__, "exec"), m.__dict__)
    return m


MUTANTY = {      # имя: (модуль, было, стало)
    "luchshie": ("rang", "kand.sort(key=lambda t: (ocenki[t], poryadok[t]))", "kand.sort(key=lambda t: (-ocenki[t], poryadok[t]))"),
    "bar_posle": ("rang_schet", "rg.ocenka_z(ryady[t].c, k, k0, r.sila_okno)", "rg.ocenka_z(ryady[t].c, k + 1, k0, r.sila_okno)"),
    "okno_odna_nedelya": ("rang_schet", "Ls[i - r.okno], side=\"right\"", "Ls[i - 1], side=\"right\""),
    "rynok_ne_primenyaetsya": ("rang_schet", " & signaly._fil_rynok(ist, ryad, p, den)", " & np.ones(ryad.n, dtype=bool)"),
    "otbor_kazhdyj_den": ("rang_schet", "Ls = zakrytye_nedeli(ist, p, den)", "Ls = sorted((ist.indeks(\"1d\", p.sessii, den).t // SUTKI).tolist())[:-1]"),
    "komissiya_pri_sohranenii": ("rang_schet", "                hotet_zakryt = not sel[t]\n                held = 0 if sel[t] else held",
                                 "                hotet_zakryt = True\n                hotet_otkryt = bool(sel[t])\n                held = 0"),
}


def s_mutantom(imya, monkeypatch):
    """Подменяет в пакете модуль мутанта (для `rang` — и ссылку `rg` внутри `rang_schet`); возвращает (rang_schet, rang) мутантные/настоящие."""
    from moex_volatility.kontr.pravila import rang, rang_schet as rs
    modul, staroe, novoe = MUTANTY[imya]
    if modul == "rang":
        mr = mutirovat(rang, staroe, novoe)
        monkeypatch.setattr(rs, "rg", mr)
        return rs, mr
    return mutirovat(rs, staroe, novoe), rang
