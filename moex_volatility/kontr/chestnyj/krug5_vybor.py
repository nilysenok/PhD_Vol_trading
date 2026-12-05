"""K10: выбор круга 5 (Z01–Z09) для клетки (стратегия, бумага, год Y, исполнение): 50 лучших комбинаций полной сетки по критерию окна. Определения — KRUG_5_opredeleniya.md.

Окно — `krug_okno.pravilo_okna` (одно место; тесты подменяют его мутантами): расширяющееся, годы 2015…Y−1 минус последняя сессия Y−1. Комиссия отбора 0,40 % (ic = 0).
Z01/Z02 считаются по дневным рядам net из позиций куба и цен (блоками по комбинациям; строки окна [a0, E) — ни одной цены с первой сессии года Y); Z03–Z09 — по годовым ячейкам куба.
Результат, как у `krug3_vybor.rezultat`: {'ks', 'ocenki', 'rezerv': None, 'top10': [(k, оценка)]} (+ 'polnyj' — все ключи ранжирования по сетке, для теста честности).
"""
import numpy as np

from . import krug5_kriterii as kr, krug_okno as ko, tri_ispolneniya as isp
from .krug3_vybor import rezultat
from .krug5_karta import KRITERII, TOP

OKNO = ("rash",)
IC = 0
_ODIN_PROHOD = ("sortino", "kalmar")        # оба по одному дневному проходу


def godovye(kub, sid, t, god, okno=OKNO, e=0, ic=IC):
    """(годы окна, n, S, S2): ячейки лет окна (K, L); в последнем году — без последней строки, если так велит `pravilo_okna`."""
    y0, yl, minus = ko.pravilo_okna(kub, god, okno)
    y = np.array(kub.yach(sid, t)[:, ko._gi(kub, y0, yl), e, ic, :], float)
    n, S, S2 = (y[:, :, i].copy() for i in range(3))
    if minus:
        nl = y[:, -1, 8]
        n[:, -1] -= 1
        S[:, -1] -= nl
        S2[:, -1] -= nl * nl
    return list(range(y0, yl + 1)), n, S, S2


def dnevnye(kub, sid, t, god, okno=OKNO, e=0, ic=IC, blok=2048):
    """(Сортино, Кальмар) (K,) по дневным net на строках окна [a0, E); цены — `lr/lo/lc[:E]` (строка E−1 не берёт цену первой сессии Y)."""
    a0, E = ko.okno_strok(kub, t, god, okno)
    P, c, comm = kub.poz(sid, t), kub.ceny(t), isp.KOMISSII[ic]
    sor, kal = np.empty(P.shape[0]), np.empty(P.shape[0])
    for i in range(0, P.shape[0], blok):
        net = isp.chistaya(np.asarray(P[i:i + blok, :E], float), e, c["lr"][:E], c["lo"][:E], c["lc"][:E], comm)[:, a0:]
        sor[i:i + blok], kal[i:i + blok] = kr.sortino(net), kr.kalmar(net)
    return sor, kal


def _klyuchi(kub, sid, t, god, e, kriterii):
    """{критерий: (оценка для таблицы, ключи ранжирования «меньше — лучше»)} для критериев из kriterii; общие проходы считаются один раз."""
    out = {}
    if any(k in _ODIN_PROHOD for k in kriterii):
        sor, kal = dnevnye(kub, sid, t, god, OKNO, e)
        out["sortino"], out["kalmar"] = (sor, [-sor]), (kal, [-kal])
    if any(k not in _ODIN_PROHOD for k in kriterii):
        gody, n, S, S2 = godovye(kub, sid, t, god, OKNO, e)
        pr = {"t_godov": kr.t_godov(S), "mediana_sharpe": kr.mediana_sharpe(n, S, S2), "hudshij_god": kr.hudshij_god(S),
              "vtoraya_polovina": kr.vtoraya_polovina(n, S, S2), "ves_let": kr.ves_let(n, S, S2, kr.vesa_let(gody, god))}
        for k, x in pr.items():
            out[k] = (x, [-x])
        if "dolya_let" in kriterii:
            d = kr.dolya_let(S)
            out["dolya_let"] = (d, [-d, -ko.sharpe_vektor(kub, sid, t, god, OKNO, e, IC)])
        if "srednij_rang" in kriterii:
            r = kr.srednij_rang(n, S, S2)
            out["srednij_rang"] = (r, [r])
    return out


def vybory_kletki(kub, sid, t, god, e, kriterii=KRITERII, polnyj=False):
    """{критерий: выбор клетки} — 50 лучших по критерию (ничьи — меньший индекс), без фильтра и резерва."""
    res = {}
    for k, (ocenka, klyuchi) in _klyuchi(kub, sid, t, god, e, kriterii).items():
        if k not in kriterii:
            continue
        ks = kr.top(klyuchi, TOP)
        res[k] = rezultat(ks, ocenka[ks])
        if polnyj:
            res[k]["polnyj"] = np.vstack(klyuchi)
    return res


def vybor(kub, sid, t, god, e, kriterij, polnyj=False):
    """Выбор клетки по одному критерию."""
    return vybory_kletki(kub, sid, t, god, e, (kriterij,), polnyj)[kriterij]
