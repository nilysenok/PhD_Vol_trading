"""K58: поле `razryv_otkr.porog_sigma` — пороги сторон для бумаг названного класса σ: у бумаг класса `klass` пороги `dlinnye` / `korotkie` вместо `porog_storon`, у остальных — `porog_storon` блока.

Контракт — `KARTOCHKA_41.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K58».
Класс — `klass_sigma` (σ бумаги по 20 дням до D против медианы σ состава в день D; `vysokaya`: строго больше, `nizkaya`: не больше; нет σ или медианы — класса нет, действует `porog_storon`).
Пороги действуют на основное условие и на `ili` (оба берут пороги дня по классу — через `storony.signal`) и на `maks_signalov` (число сигналов считается по `signal`). Тикер известен только
`vnutridnevnye.dopusk` и `razryv_otkr.chislo_signalov`: они кладут класс по дням в кэш ряда (`klass_sigma.zapomnit`).
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import klass_sigma as ks, obshchee_k53 as ob53, storony as st

DOPUSTIMO = {
    "razryv_otkr.porog_sigma.klass": "vysokaya | nizkaya (K58; блок porog_sigma — три ключа обязательны; только вместе с porog_storon; при sila = z | polosa_doh | atr | z_mad | polosa_mad, ili без своего porog_storon (и без kvantil), "
                                     "porog_likvid = null; совместимо с zapret_korotkih, zapas_do_celi, ves.mnozhitel, ves.posle, ves.po_sigme, maks_signalov, cel_sigma; прочие необязательные поля блока — ошибка загрузки) — "
                                     "класс σ бумаги в день D: σ (как у sila = z, 20 дней до D, день D не входит) строго больше медианы σ состава (включая саму) — vysokaya, иначе nizkaya; нет σ или медианы — бумага без класса",
    "razryv_otkr.porog_sigma.dlinnye": "число > 0 (K58) — порог покупки (разрыв вниз) для бумаг класса klass вместо porog_storon.dlinnye; действует на основное условие и на ili; maks_signalov считает сигналы по действующим порогам",
    "razryv_otkr.porog_sigma.korotkie": "число > 0 (K58) — порог продажи (разрыв вверх) для бумаг класса klass вместо porog_storon.korotkie",
}


@dataclass(frozen=True)
class PorogSigma:
    klass: str              # без умолчаний: пропущенный ключ — ошибка загрузки
    dlinnye: float
    korotkie: float


def proverit(p, r, d, v):
    """Ошибки загрузки `porog_sigma` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.porog_sigma
    if o is None:
        return
    v(o.klass in ks.KLASSY, f"{d}.porog_sigma.klass: {o.klass!r} (vysokaya либо nizkaya)")
    v(all(not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in (o.dlinnye, o.korotkie)), f"{d}.porog_sigma: пороги {o.dlinnye!r}, {o.korotkie!r} (оба — числа > 0)")
    v(r.porog_storon is not None, f"{d}.porog_sigma: нужен porog_storon (пороги остальных бумаг)")
    v(r.ili is None or r.ili.porog_storon is None, f"{d}.porog_sigma: при ili.porog_storon (kvantil) не определено (ili берёт пороги дня по классу σ)")
    v(r.porog_likvid is None, f"{d}.porog_sigma: при porog_likvid не определено")
    ob53.obshchie(p, r, d, v, "porog_sigma")


def signal(signal_odno, vh, d, r, ind):
    """(длинная, короткая) по дням: у бумаг класса `klass` дня — по порогам `porog_sigma`, у остальных — по `porog_storon` (оба — `storony.signal`: и основное условие, и `ili`)."""
    o, ps = r.porog_sigma, r.porog_storon
    klass = ks.maska(vh, o.klass)

    def s(dl, kr):
        return st.signal(signal_odno, vh, d, replace(r, porog_sigma=None, porog_storon=st.PorogStoron(dl, kr)), ind)
    a, b = s(o.dlinnye, o.korotkie), s(ps.dlinnye, ps.korotkie)
    return np.where(klass, a[0], b[0]), np.where(klass, a[1], b[1])
