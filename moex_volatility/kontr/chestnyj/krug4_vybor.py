"""K10: виды выбора круга 4 (размер и состав набора) для клетки (стратегия, бумага, год, исполнение). Определения — KRUG_4_opredeleniya.md.

Результат — как у `krug3_vybor.rezultat`: {'ks': int64 по рангу, 'ocenki': float64, 'rezerv': bool | None, 'top10': [(k, оценка)] | None (только для наборов до 50)}.
Окно — `krug_okno.pravilo_okna` (одно место); Шарп окна — `krug_okno.sharpe_vektor` (округлён до 9 знаков). Ничьи — меньший индекс комбинации.
Модули `krug_okno`, `krug2_vybor` вызываются через атрибуты модуля: тесты честности подменяют правило окна и экспозицию мутантами.
"""
import numpy as np

from . import krug2_vybor as kv2, krug3_vybor as kv3, krug_okno as ko

POISKI_KRUGA_4 = ("top_n", "obshchie_n", "eksp_n")
DOLYA_SETKI = 0.01


def razmer(kriterij, K):
    """Размер набора по критерию ключа: `n<число>` — число комбинаций; `dolya1` — 1 % сетки, round(K/100) (700 для S1, 233 для S2)."""
    if kriterij == "dolya1":
        return int(round(K * DOLYA_SETKI))
    if kriterij.startswith("n") and kriterij[1:].isdigit():
        return int(kriterij[1:])
    raise ValueError(f"критерий {kriterij}")


def luchshie(score, n):
    """Индексы n лучших по убыванию score; ничья — меньший индекс."""
    return np.argsort(-score, kind="stable")[:n]


def dopusk_ekspozicii(ex):
    """Y10: допущены комбинации с экспозицией окна строго больше 5 %."""
    return np.asarray(ex) > kv2.POROG_EKSP


def top_n(kub, sid, t, god, okno, e, ic, kriterij):
    """Y01–Y07, Y09: N лучших по Шарпу окна на всей сетке бумаги, без фильтра и резерва."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    top = luchshie(sh, razmer(kriterij, len(sh)))
    return kv3.rezultat(top, sh[top])


def sredniy_sharpe(kub, sid, bumagi, god, okno, e, ic):
    """Y08: среднее по бумагам Шарпа окна каждой комбинации (каждая бумага — по своему окну; без сделок — 0), округлено до 9 знаков."""
    return np.round(np.stack([ko.sharpe_vektor(kub, sid, t, god, okno, e, ic) for t in bumagi]).mean(axis=0), 9)


def obshchie_n(kub, sid, bumagi, god, okno, e, ic, kriterij):
    """Y08: один набор на все бумаги — N комбинаций с наибольшим средним Шарпом окна по бумагам."""
    sr = sredniy_sharpe(kub, sid, bumagi, god, okno, e, ic)
    top = luchshie(sr, razmer(kriterij, len(sr)))
    return kv3.rezultat(top, sr[top])


def eksp_n(kub, sid, t, god, okno, e, ic, kriterij):
    """Y10: допущены комбинации с экспозицией окна > 5 %; среди них N лучших по Шарпу; не хватает — добор лучшими по Шарпу из недопущенных (резерв)."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    adm = dopusk_ekspozicii(kv2.ekspoziciya_okna(kub, sid, t, god, okno, e))
    n = razmer(kriterij, len(sh))
    top, rezerv = kv2.pervye(adm, -sh, n=n)
    return kv3.rezultat(top, sh[top], bool(rezerv))


def vybor(kub, klyuch, sid, t, god, e, bumagi=None):
    """Выбор клетки по ключу варианта; для `obshchie_n` нужен список бумаг (результат не зависит от t)."""
    okno, poisk, kriterij, ic, filtr = klyuch
    if poisk == "top_n":
        return top_n(kub, sid, t, god, okno, e, ic, kriterij)
    if poisk == "obshchie_n":
        return obshchie_n(kub, sid, bumagi, god, okno, e, ic, kriterij)
    if poisk == "eksp_n":
        return eksp_n(kub, sid, t, god, okno, e, ic, kriterij)
    raise ValueError(f"поиск {poisk}")
