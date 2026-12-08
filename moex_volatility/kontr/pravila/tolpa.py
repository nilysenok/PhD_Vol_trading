"""K61: поле `razryv_otkr.tolpa` — в людный день (число сигналов стратегии n > `maks_signalov`, сделок нет) открываются сделки по `brat` сигналам с наибольшим |z|.

Контракт — `KARTOCHKA_44.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K61».
z — разрыв в единицах σ бумаги: ln(O / C(D−1)) / σ, σ — `vnutridnevnye.sigma_dnej(закрытия, 20)` (окно 20, тот же код, что `sila = z`); ранг — по |z| и у S2 (основное условие `polosa_doh`). Равенство — по алфавиту тикера;
z не определён (σ = 0) — бумага в конце ранга. n — число сигналов дня, как у `maks_signalov` (`razryv_otkr.chislo_signalov`: любой стороны, до отбора, без фильтров `trend`, `rynok`).
Остальные отборы (`zapret_korotkih`, `zapas_do_celi`, допуски баров, пауза) действуют на выбранные сигналы — выбор до них, невыбранные не заменяются. Тикер известен только `chislo_signalov`: он кладёт выбор в кэш ряда.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

OKNO = 20
DOPUSTIMO = {
    "razryv_otkr.tolpa.brat": "целое 1..maks_signalov (K61; блок tolpa — ключ обязателен; при sila = z | polosa_doh | atr | z_mad | polosa_mad; нужен maks_signalov; совместимо с ves.mnozhitel, ves.posle, porog_storon, zapret_korotkih, ili, "
                              "zapas_do_celi, cel2, dobor, прочими новыми полями; прочие необязательные поля блока — ошибка загрузки) — в день, когда число сигналов стратегии n больше maks_signalov, сделки открываются "
                              "по brat сигналам с наибольшим |z| (z = ln(O / C(D−1)) / σ, окно 20 — как sila = z, и у S2 тоже; равенство — по алфавиту тикера); в дни n ≤ maks_signalov поведение прежнее; прочие отборы — после выбора",
}


@dataclass(frozen=True)
class Tolpa:
    brat: int               # без умолчаний: пропущенный ключ — ошибка загрузки


def proverit(p, r, d, v):
    """Ошибки загрузки `tolpa` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    t = r.tolpa
    if t is None:
        return
    v(isinstance(t.brat, int) and not isinstance(t.brat, bool) and t.brat >= 1, f"{d}.tolpa.brat: {t.brat!r} (целое ≥ 1)")
    v(r.maks_signalov is not None, f"{d}: tolpa требует maks_signalov")
    v(r.maks_signalov is None or not isinstance(t.brat, int) or t.brat <= r.maks_signalov, f"{d}.tolpa.brat: {t.brat!r} больше maks_signalov = {r.maks_signalov!r}")
    v(r.otbor_po_itogu is None, f"{d}: tolpa при otbor_po_itogu не определено")             # теневой счёт `otbor_po_itogu` вызывает `sdelki` с другим блоком — выбора людных дней для него нет
    ob.obshchie(p, r, d, v, "tolpa")


def z_ryada(vh, d):
    """z по дням ряда: ln(O / C(D−1)) / σ20 — тот же расчёт, что `razryv_otkr.signal` при `sila = z` (NaN — нет окна или σ = 0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]]) / vn.sigma_dnej(d.cl, OKNO)


def klyuch(r, napravleniya):
    return ("tolpa", r, napravleniya)


def vybrat(sv, chislo, maks, brat):
    """{(тикер, сутки)}: сигналы людных дней (n > maks), попавшие в brat сильнейших по |z|. sv — {тикер: (ряд, дни, bool сигнала по дням)}, chislo — {сутки: n}."""
    kand = {}
    for t, (vh, d, m) in sv.items():
        z = np.abs(z_ryada(vh, d))
        for k in np.flatnonzero(m):
            den = int(vh.t[d.nach[k]] // vn.SUTKI)
            if chislo.get(den, 0) > maks:
                kand.setdefault(den, []).append((-z[k] if math.isfinite(z[k]) else math.inf, t))
    return {(t, den) for den, a in kand.items() for _, t in sorted(a)[:brat]}


def zapomnit(sv, chislo, r, napravleniya):
    """Кладёт в кэш каждого ряда bool по дням: бумага выбрана в людный день. Вызов — `razryv_otkr.chislo_signalov` (единственное место, где известны тикеры и сигналы всех бумаг)."""
    sel = vybrat(sv, chislo, r.maks_signalov, r.tolpa.brat)
    for t, (vh, d, m) in sv.items():
        a = np.array([(t, int(vh.t[d.nach[k]] // vn.SUTKI)) in sel for k in range(d.n)], dtype=bool)
        vh.kesh(klyuch(r, napravleniya), lambda a=a: a)


def _net_vybora():
    raise ValueError("razryv_otkr.tolpa требует выбор людных дней (его кладёт razryv_otkr.chislo_signalov)")


def maska(vh, r, napravleniya):
    """bool по дням ряда vh: бумага выбрана в людный день."""
    return vh.kesh(klyuch(r, napravleniya), _net_vybora)
