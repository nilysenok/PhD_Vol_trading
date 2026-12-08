"""K59: поле `razryv_otkr.otrasl_odin` — отбор по соседям бумаги в её отрасли: повторяют ли соседи разрыв в ту же сторону.

Контракт — `KARTOCHKA_42.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K59».
Группы — файл `pravila/gruppy/<gruppy>.csv` (тот же код чтения, что у прежних отраслевых вариантов: `novye_bazy.gruppirovka` / `sosedi`). z_j(D) = ln(O / C(D−1)) / σ_j (σ — `vnutridnevnye.sigma_dnej`, окно 20; тот же расчёт, что у `sila = z`).
Сосед — другая бумага той же группы с определённым z_j(D) (сама бумага не входит). «Повтор» у длинной сделки (разрыв вниз) — сосед с z_j ≤ −`porog`, у короткой (разрыв вверх) — сосед с z_j ≥ `porog` (тот же знак, |z_j| ≥ `porog`).
`odin`: сделка только если повтора нет (бумага без соседей проходит); `vmeste`: только если повтор есть. Тикер известен только `vnutridnevnye.dopusk`: он кладёт крайние z соседей по дням в кэш ряда (`zapomnit`).
"""
import math
from dataclasses import dataclass

import numpy as np

from . import novye_bazy as nb, obshchee_k53 as ob53, vnutridnevnye as vn
from .shirota import BUMAGI

OKNO = 20
REZHIMY = ("odin", "vmeste")
DOPUSTIMO = {
    "razryv_otkr.otrasl_odin.gruppy": "имя файла pravila/gruppy/<имя>.csv (K59; блок otrasl_odin — три ключа обязательны; при sila = z | polosa_doh | atr | z_mad | polosa_mad; совместимо с porog_storon, zapret_korotkih, ili, zapas_do_celi, "
                                      "maks_signalov, ves.mnozhitel, ves.posle, ves.tormoz, vchera_obem; прочие необязательные поля блока — ошибка загрузки), напр. otrasli — группы бумаг; сосед — другая бумага той же группы с z (окно 20, как у sila = z) в день D",
    "razryv_otkr.otrasl_odin.porog": "число > 0 (K59) — повтор: у соседа тот же знак разрыва и |z| ≥ porog (длинная сделка — z соседа ≤ −porog, короткая — ≥ porog)",
    "razryv_otkr.otrasl_odin.rezhim": "odin | vmeste (K59) — odin: сделка только если повтора нет (бумага без соседей проходит); vmeste: только если повтор есть; отбор после maks_signalov и zapas_do_celi",
}


@dataclass(frozen=True)
class OtraslOdin:
    gruppy: str             # без умолчаний: пропущенный ключ — ошибка загрузки
    porog: float
    rezhim: str


def proverit(p, r, d, v):
    """Ошибки загрузки `otrasl_odin` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.otrasl_odin
    if o is None:
        return
    try:
        nb.gruppirovka(o.gruppy)
        gruppy_ok = True
    except (ValueError, TypeError):
        gruppy_ok = False
    v(gruppy_ok, f"{d}.otrasl_odin.gruppy: {o.gruppy!r} (нужно имя файла из pravila/gruppy)")
    v(not isinstance(o.porog, bool) and math.isfinite(o.porog) and o.porog > 0, f"{d}.otrasl_odin.porog: {o.porog!r} (нужно число > 0)")
    v(o.rezhim in REZHIMY, f"{d}.otrasl_odin.rezhim: {o.rezhim!r} (odin либо vmeste)")
    ob53.obshchie(p, r, d, v, "otrasl_odin")


def z_ryada(vh, d):
    """z_i(D) по дням ряда: ln(O / C(D−1)) / σ_i(D) — тот же расчёт, что у `razryv_otkr.signal` при `sila = z` (σ — `vnutridnevnye.sigma_dnej`, окно 20); NaN — нет σ или предыдущего дня."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]]) / vn.sigma_dnej(d.cl, OKNO)


def _schet(ist, p, div, den, est):
    dn = []
    for t in est:
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d = vn.Dni(vh)
        dn.append((vh.t[d.nach] // vn.SUTKI, z_ryada(vh, d)) if d.n else (np.zeros(0, dtype=np.int64), np.zeros(0)))
    sutki = np.unique(np.concatenate([x[0] for x in dn]))
    z = np.full((len(sutki), len(est)), np.nan)
    for i, (dni, s) in enumerate(dn):
        z[np.searchsorted(sutki, dni), i] = s
    return sutki, z


def tablica(ist, p, div, den):
    """(бумаги из 17, имеющиеся у источника; сутки по возрастанию; z бумаг (дни × бумаги; NaN — нет бара или z не определена)): один расчёт на источник — кэш на ряде первой имеющейся бумаги."""
    imeyutsya = set(ist.tikery(p.tf_vhoda, den))
    est = [t for t in BUMAGI if t in imeyutsya]
    if not est:
        return est, np.zeros(0, dtype=np.int64), np.zeros((0, 0))
    pervyj = ist.ryad(p.tf_vhoda, p.sessii, est[0], div, den)
    return (est, *pervyj.kesh(("otrasl_odin_tab", div, den, p.tf_vhoda, p.sessii, tuple(est)), lambda: _schet(ist, p, div, den, est)))


def sosedi_z(vh, tiker, gruppy, tab):
    """(min, max, число) z соседей бумаги по группе `gruppy` для каждого дня ряда vh (соседи — другие бумаги той же группы с определённой z в этот день; нет соседей — NaN и 0)."""
    est, sutki, z = tab
    d = vn.Dni(vh)
    js = [est.index(t) for t in nb.sosedi(gruppy, tiker) if t in est]
    if not js or not d.n:
        return np.full(d.n, np.nan), np.full(d.n, np.nan), np.zeros(d.n, dtype=int)
    sub = z[np.searchsorted(sutki, vh.t[d.nach] // vn.SUTKI)][:, js]
    ok = np.isfinite(sub)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, sub, np.inf).min(axis=1), np.nan), np.where(n > 0, np.where(ok, sub, -np.inf).max(axis=1), np.nan), n


def zapomnit(ist, vh, tiker, p, div, den):
    """Кладёт z соседей бумаги в кэш ряда vh; `otrasl_odin` = null — ничего не делает."""
    r = p.razryv_otkr
    if r is not None and r.otrasl_odin is not None:
        g = r.otrasl_odin.gruppy
        vh.kesh(("otrasl_odin", g), lambda: sosedi_z(vh, tiker, g, tablica(ist, p, div, den)))


def _net_sosedej():
    raise ValueError("razryv_otkr.otrasl_odin требует z соседей бумаги (его кладёт vnutridnevnye.dopusk)")


def maska(vh, o):
    """(длинная, короткая): bool по дням ряда vh — сделка этой стороны разрешена. Повтор: у длинной — сосед с z ≤ −porog, у короткой — z ≥ porog; `odin` — разрешено без повтора, `vmeste` — с повтором."""
    mn, mx, _ = vh.kesh(("otrasl_odin", o.gruppy), _net_sosedej)
    with np.errstate(invalid="ignore"):
        dl, kr = mn <= -o.porog, mx >= o.porog
    return (~dl, ~kr) if o.rezhim == "odin" else (dl, kr)
