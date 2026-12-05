"""K11: выбор круга 7 (T01–T09) для клетки (стратегия, бумага, год Y, исполнение): N лучших комбинаций полной сетки по t-статистике годовых сумм. Определения — KRUG_7_opredeleniya.md.

t — ровно Z03: `krug5_kriterii.t_godov` по годовым ячейкам `krug5_vybor.godovye`; окно — `krug_okno.pravilo_okna` (одно место; тесты подменяют его мутантами). Модули `kv5`, `ko` вызываются
через атрибуты: тесты честности подменяют `godovye`, `pravilo_okna`, `sharpe_vektor` мутантами.
Результат — как у `krug3_vybor.rezultat`: {'ks', 'ocenki' (t), 'rezerv': None, 'top10' (только для наборов до 50)} (+ 'polnyj' — все ключи ранжирования, для теста честности).
"""
import numpy as np

from . import krug5_kriterii as kr, krug5_vybor as kv5, krug_okno as ko
from .krug3_vybor import rezultat


def ocenka_kletki(kub, sid, t, god, e, kl):
    """t по годовым ячейкам окна одной бумаги (K,): среднее / стандартное отклонение (ddof = 1) годовых сумм; «в конец» — −∞."""
    return kr.t_godov(kv5.godovye(kub, sid, t, god, kl.okno, e, kl.ic)[2])


def ocenka_obshchaya(kub, sid, bumagi, god, e, kl):
    """T06: t по массиву «бумага × год окна» (все бумаги, каждая по своему окну): ячейки всех бумаг склеены по оси лет, одно среднее и одно стандартное отклонение (ddof = 1)."""
    S = [kv5.godovye(kub, sid, t, god, kl.okno, e, kl.ic)[2] for t in bumagi]
    return kr.t_godov(np.concatenate(S, axis=1))


def klyuchi_rangirovaniya(ocenka, kub, sid, t, god, e, kl):
    """Ключи «меньше — лучше»: t; при `nichya = sharpe` (T09) вторым — Шарп окна (`krug_okno.sharpe_vektor`, 9 знаков) — ничья по t решается большим Шарпом, затем меньшим индексом."""
    if kl.nichya == "indeks":
        return [-ocenka]
    if kl.nichya == "sharpe":
        return [-ocenka, -ko.sharpe_vektor(kub, sid, t, god, kl.okno, e, kl.ic)]
    raise ValueError(f"ничьи {kl.nichya}")


def vybor(kub, sid, t, god, e, kl, n, bumagi=None, polnyj=False):
    """Выбор клетки: n лучших по ключу kl (`Klyuch`); для общего набора (T06) нужен список бумаг — результат не зависит от t."""
    if kl.obshchie:
        if kl.nichya != "indeks":
            raise ValueError("общие: ничьи только по индексу")
        ocenka = ocenka_obshchaya(kub, sid, bumagi, god, e, kl)
        kluchi = [-ocenka]
    else:
        ocenka = ocenka_kletki(kub, sid, t, god, e, kl)
        kluchi = klyuchi_rangirovaniya(ocenka, kub, sid, t, god, e, kl)
    ks = kr.top(kluchi, n)
    r = rezultat(ks, ocenka[ks])
    if polnyj:
        r["polnyj"] = np.vstack(kluchi)
    return r


def srez(r, n):
    """Первые n комбинаций ранжирования (префикс): набор размера n ≤ размера r."""
    return rezultat(r["ks"][:n], r["ocenki"][:n])
