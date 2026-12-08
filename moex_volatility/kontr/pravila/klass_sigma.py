"""K58: класс σ бумаги по дням — общее для полей `razryv_otkr.porog_sigma` и `razryv_otkr.cel_sigma`.

Контракт — `KARTOCHKA_41.md`, «Определение новых полей» («Класс σ»); принятые прочтения — `DVIZHOK.md`, «Дополнение K58».
σ_i(D) — `vnutridnevnye.sigma_dnej(закрытия дней, 20)` (то же, что `sila = z`; день D не входит), таблица σ всех бумаг состава — `ves_po_sigme.tablica_okna` (тот же код, что у `ves.po_sigme`);
m(D) — медиана определённых σ_j(D) по составу (из 17, имеющихся у источника, с барами в день D), включая саму бумагу. `vysokaya`: σ_i > m (строго); `nizkaya`: σ_i ≤ m;
σ_i или m не определена — бумага без класса (оба признака ложны). Тикер известен только `vnutridnevnye.dopusk` и `razryv_otkr.chislo_signalov`: они кладут признаки в кэш ряда (`zapomnit`).
"""
import numpy as np

from . import ves_po_sigme as vsg, vnutridnevnye as vn
from .shirota import BUMAGI

OKNO = 20
KLASSY = ("vysokaya", "nizkaya")
KLYUCH = ("klass_sigma",)


def tablica(ist, p, div, den):
    """Таблица σ состава (окно 20): один расчёт на источник — кэш на ряде первой имеющейся бумаги."""
    est = [t for t in BUMAGI if t in set(ist.tikery(p.tf_vhoda, den))]
    if not est:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0))
    pervyj = ist.ryad(p.tf_vhoda, p.sessii, est[0], div, den)
    return pervyj.kesh(("klass_sigma_tab", div, den, p.tf_vhoda, p.sessii, tuple(est)), lambda: vsg.tablica_okna(ist, p, div, den, OKNO))


def priznaki(vh, tab):
    """(vysokaya, nizkaya) — bool по дням ряда vh: класс бумаги по σ до дня D и медиане σ состава в день D."""
    d, (sutki, z) = vn.Dni(vh), tab
    sig = vn.sigma_dnej(d.cl, OKNO)
    dni = vh.t[d.nach] // vn.SUTKI
    i = np.minimum(np.searchsorted(sutki, dni), max(len(sutki) - 1, 0))
    est = (len(sutki) > 0) & (sutki[i] == dni) if len(sutki) else np.zeros(d.n, dtype=bool)
    m = np.full(d.n, np.nan)
    for k in np.flatnonzero(est):
        zs = z[i[k]][np.isfinite(z[i[k]])]
        if len(zs):
            m[k] = float(np.median(zs))
    opr = np.isfinite(sig) & np.isfinite(m)
    with np.errstate(invalid="ignore"):
        return opr & (sig > m), opr & ~(sig > m)


def zapomnit(ist, vh, tiker, p, div, den):
    """Кладёт признаки класса в кэш ряда vh; `porog_sigma` и `cel_sigma` = null — ничего не делает."""
    r = p.razryv_otkr
    if r is not None and (r.porog_sigma is not None or r.cel_sigma is not None):
        vh.kesh(KLYUCH, lambda: priznaki(vh, tablica(ist, p, div, den)))


def _net_klassa():
    raise ValueError("razryv_otkr.porog_sigma / cel_sigma требуют класс σ бумаги (его кладёт vnutridnevnye.dopusk / razryv_otkr.chislo_signalov)")


def maska(vh, klass):
    """bool по дням ряда vh: бумага названного класса (`vysokaya` | `nizkaya`) в этот день."""
    vys, niz = vh.kesh(KLYUCH, _net_klassa)
    return vys if klass == "vysokaya" else niz
