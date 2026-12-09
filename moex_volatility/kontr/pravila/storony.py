"""K48: поля `razryv_otkr.porog_storon` (порог по стороне сделки) и `razryv_otkr.filtr_dlinnyh` (фильтр покупок по тренду рынка или бумаги); допуски `zapret_korotkih`.

Контракт — `KARTOCHKA_32.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K48».
`porog_storon`: покупка (разрыв вниз) — порог `dlinnye`, продажа (разрыв вверх) — `korotkie`; заменяет `porog` основного условия и условия `ili`.
`filtr_dlinnyh`: покупка — только если закрытие D−1 выше средней закрытий D−`okno` … D−1: `rynok` — индекс (тот же ряд, что у `rynok` дневных вариантов), `trend` — сама бумага. Продажи не фильтруются.
Модуль не импортирует `vnutridnevnye` на верхнем уровне (его подключает `vnutridnevnye.dopusk`).
"""
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from . import obshchee_k53 as ob53, signaly

VIDY = ("rynok", "trend")
SILY = ("z", "polosa_doh")
DOPUSTIMO = {
    "razryv_otkr.porog_storon.dlinnye": "число > 0 (K48; только при sila = z либо polosa_doh; несовместимо с maks, podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, limit) — порог покупки (разрыв вниз); "
                                        "заменяет porog основного условия и условия ili; maks_signalov считает сигналы по порогам сторон",
    "razryv_otkr.porog_storon.korotkie": "число > 0 (K48; условия те же) — порог продажи (разрыв вверх)",
    "razryv_otkr.filtr_dlinnyh.vid": "rynok | trend (K48; только при sila = z либо polosa_doh; несовместимо с podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, limit) — покупка разрешена, только если закрытие D−1 "
                                     "выше средней закрытий D−okno … D−1: rynok — индекс (ряд поля rynok дневных вариантов), trend — сама бумага (скорректированные цены); продажи без фильтра; отбор после maks_signalov",
    "razryv_otkr.filtr_dlinnyh.okno": "целое 5..250 (K48) — окно средней фильтра, дней",
}


@dataclass(frozen=True)
class PorogStoron:
    dlinnye: float          # без умолчаний: пропущенный ключ — ошибка загрузки
    korotkie: float


@dataclass(frozen=True)
class FiltrDlinnyh:
    vid: str
    okno: int


def proverit(r, d, v):
    """Ошибки загрузки `zapret_korotkih`, `porog_storon`, `filtr_dlinnyh` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. Все null — ничего не проверяется."""
    v(r.zapret_korotkih is None or r.zapret_korotkih is True, f"{d}.zapret_korotkih: {r.zapret_korotkih!r} (true либо null)")
    ps, fd = r.porog_storon, r.filtr_dlinnyh
    if ps is not None:
        v(all(math.isfinite(x) and x > 0 for x in (ps.dlinnye, ps.korotkie)), f"{d}.porog_storon: {ps!r} (оба порога — числа > 0)")
        v(r.maks is None, f"{d}.porog_storon: при maks не определено")
    if fd is not None:
        v(fd.vid in VIDY, f"{d}.filtr_dlinnyh.vid: {fd.vid!r} (rynok либо trend)")
        v(5 <= fd.okno <= 250, f"{d}.filtr_dlinnyh.okno: {fd.okno} вне 5..250")
    if r.zapret_korotkih is None and ps is None and fd is None:
        return
    v(r.sila in SILY + ob53.NOVYE_SILY, f"{d}: при zapret_korotkih, porog_storon, filtr_dlinnyh sila только z, polosa_doh, atr, z_mad или polosa_mad")      # K53: + atr, z_mad, polosa_mad
    v(r.podtverzhdenie is None and r.otn_10 is None and r.obem_otkr is None and r.vchera is None and r.vchera_sigma is None and r.limit is None,      # K63: `stop` разрешён
      f"{d}: zapret_korotkih, porog_storon, filtr_dlinnyh при podtverzhdenie, otn_10, obem_otkr, vchera, vchera_sigma, limit не определены")


def signal(signal_odno, vh, d, r, ind):
    """(длинная, короткая) по дням: длинная — по порогу `dlinnye`, короткая — по порогу `korotkie` (и основное условие, и `ili`). signal_odno(vh, d, r, ind) — `razryv_otkr.signal`."""
    if r.porog_sigma is not None:                                            # K58: пороги по классу σ бумаги (`porog_sigma.py`)
        from . import porog_sigma
        return porog_sigma.signal(signal_odno, vh, d, r, ind)
    if r.porog_likvid is not None:                                           # K54: пороги по рангу оборота (`porog_likvid.py`)
        from . import porog_likvid
        return porog_likvid.signal(signal_odno, vh, d, r, ind)
    if r.ili is not None and r.ili.porog_storon is not None:                 # K53: у `ili` свои пороги сторон
        return signal_svoi_ili(signal_odno, vh, d, r, ind)
    def s(porog):
        i = None if r.ili is None else replace(r.ili, porog=porog)
        return signal_odno(vh, d, replace(r, porog=porog, porog_storon=None, ili=i), ind)
    return s(r.porog_storon.dlinnye)[0], s(r.porog_storon.korotkie)[1]


def signal_svoi_ili(signal_odno, vh, d, r, ind):
    """K53: (длинная, короткая) при `ili.porog_storon`: основное условие — по порогам сторон блока, условие `ili` — по своим."""
    ps, ip = r.porog_storon, r.ili.porog_storon
    def s(porog, ili_porog):
        return signal_odno(vh, d, replace(r, porog=porog, porog_storon=None, ili=replace(r.ili, porog=ili_porog, porog_storon=None)), ind)
    return s(ps.dlinnye, ip.dlinnye)[0], s(ps.korotkie, ip.korotkie)[1]


def filtr(ist, vh, p, den, f=None, nizhe=False):
    """По барам ряда `vh`: покупка разрешена (день D виден по D−1; день D в среднюю не входит).
    K60: f — другое поле (`filtr_korotkih`: тот же код, `vid` и `okno`); nizhe = True — условие «ниже средней» вместо «выше» (строго; равенство — не проходит; нет окна — False)."""
    f = p.razryv_otkr.filtr_dlinnyh if f is None else f
    if f.vid == "rynok":                                                  # тот же ряд и то же правило, что у `rynok` дневных вариантов (`signaly._fil_rynok`)
        ns = SimpleNamespace(rynok=SimpleNamespace(rezhim="vyshe", tf="1d", okno=f.okno), sessii=p.sessii)
        if nizhe:
            ns.rynok.rezhim = "nizhe"
        return signaly._fil_rynok(ist, vh, ns, den)
    from . import vnutridnevnye as vn
    d = vn.Dni(vh)
    if nizhe:
        d.cl = -d.cl                                                      # K60: «C(D−1) < средней» — то же строгое сравнение по закрытиям с обратным знаком
    with np.errstate(invalid="ignore"):
        ok = np.r_[np.nan, d.cl[:-1]] > vn.okna(d.cl, f.okno).mean(axis=1)      # C(D−1) > среднее C(D−okno) … C(D−1); нет окна — NaN — False
    return np.repeat(ok, d.baru)
