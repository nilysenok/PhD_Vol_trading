"""K13: расчёт варианта целиком: правила → сигналы → автомат (по годам при отборе по прошлому) → дневные ряды → показатели.

`schitat_variant(ist, variant, per, stavka_fn, es)` возвращает {e: Rezultat} для исполнений e ∈ es (0 — закрытие t, 1 — открытие t+1).

Без отбора по прошлому автомат идёт по всему ряду бумаги одним прогоном (параметры постоянные), показатели — с начала периода.
С отбором (режим параметров не «postoyannye» либо отбор по прибыльности): для каждого года Y из периода выбор по свободным прогонам
на окне до конца Y−1 (`otbor_bumag.okno`), затем прогон года с плоского состояния и принудительным закрытием позиции на последнем баре года.
Показатели считаются только по годам с окном отбора не короче `per.min_let` лет (разработка: 2017–2021); период пишется в `Rezultat.period`.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .. import metriki
from . import ansambl, avtomat, impuls, lozhnyj_proboj, maks_pozicij as mp, nochnoj, oborot, otbor_bumag, pokazateli, polosa_chas, polosa_den, rang_schet, razryv_div_schet, razryv_otkr, sborka_zagruzka, shok, signaly, variant, ves

ISPOLNENIYA = {0: "zakrytie_t", 1: "otkrytie_t1"}
KOMISSIYA = metriki.KOMISSIYA


@dataclass(frozen=True)
class Period:
    nachalo: pd.Timestamp
    konec: pd.Timestamp
    nachalo_okna: Optional[pd.Timestamp] = None     # нижняя граница окон отбора (разработка: её начало; ворота: нет)
    min_let: int = 2
    kal_nachalo: Optional[pd.Timestamp] = None      # K20: календарные границы для шкалы «в год» (умолчание — nachalo / konec)
    kal_konec: Optional[pd.Timestamp] = None


RAZRABOTKA = Period(pd.Timestamp("2015-03-27"), pd.Timestamp("2021-12-30"), pd.Timestamp("2015-03-27"), 2, pd.Timestamp("2015-03-27"),
                    pd.Timestamp("2021-12-31"))
VOROTA = Period(pd.Timestamp("2022-01-03"), pd.Timestamp("2026-02-03"), None, 0, pd.Timestamp("2022-01-01"), pd.Timestamp("2026-02-03"))
SHKALY = ("252", "kalendarnaya")


@dataclass
class RezStr:
    port: pd.DataFrame
    met: list
    shest: dict
    sdelki: np.ndarray
    sdelki_tik: dict
    bumagi: tuple
    ryady: dict = field(default_factory=dict)
    n_chlenov: int = 1          # K18: число членов ансамбля (1 — без ансамбля); «сделок всего» = число сделок всех членов / n_chlenov
    dni_vhoda: dict = field(default_factory=dict)       # K20: {тикер: день входа каждой сделки (datetime64[D])} — по нему сделка относится к срезу
    chleny: dict = field(default_factory=dict)          # K29: у сборки {метка члена: портфель члена}; у обычного варианта пусто


@dataclass
class Rezultat:
    e: int
    period: str
    S1: RezStr
    S2: RezStr
    korr: float
    gody: dict = field(default_factory=dict)
    shkala: str = "252"             # K20: "252" (деление на 252, прежнее) или "kalendarnaya" (G по календарным дням)
    kal: Optional[tuple] = None     # K20: (первый, последний календарный день периода показателей) при шкале kalendarnaya
    let: Optional[float] = None     # K20: G этого периода


class _Lru:
    def __init__(self, n):
        self.n, self.d = n, OrderedDict()

    def get(self, k, f):
        if k in self.d:
            self.d.move_to_end(k)
            return self.d[k]
        v = self.d[k] = f()
        if len(self.d) > self.n:
            self.d.popitem(last=False)
        return v


def _segmentirovano(p):
    return p.parametry.rezhim != "postoyannye" or p.otbor.pribylnost is not None


def _goda(p, per):
    if not _segmentirovano(p):
        return None
    ok = [y for y in range(per.nachalo.year, per.konec.year + 1)
          if per.nachalo_okna is None or y - per.min_let >= per.nachalo_okna.year]
    if not ok:
        raise ValueError("нет лет с достаточным окном отбора")
    return ok


def _granicy(daty, a, b):
    """[ia, ib) баров с датой в [a, b]."""
    return (int(np.searchsorted(daty, np.datetime64(a, "D"), side="left")),
            int(np.searchsorted(daty, np.datetime64(b, "D"), side="right")))


def _nachalo(p, per):
    """Первый день показателей стратегии: начало периода либо 1 января первого года с достаточным окном отбора."""
    goda = _goda(p, per)
    return per.nachalo if goda is None else max(per.nachalo, pd.Timestamp(goda[0], 1, 1))


def _baru(ist, sid, p, es, per, bumagi, comm, yakor, razgon, nach, vybory=None, div=False, den="fajl"):
    """Позиция, доход, комиссия по барам и сделки одного набора правил (член ансамбля либо обычный вариант): (pos, gro, kom, sdel), каждый — {e: {тикер}}."""
    kombo = variant.komplekty(p.parametry) if p.parametry.rezhim != "postoyannye" else [{}]
    pr = [variant.primenit(p, k) for k in kombo]
    nk = len(pr)
    vh = {t: ist.ryad(p.tf_vhoda, p.sessii, t, False, den) for t in bumagi}
    daty = {t: vh[t].t.astype("datetime64[ns]").astype("datetime64[D]") for t in bumagi}
    lru = _Lru(60 if nk > 1 else 40)
    nab = lambda t, ci: lru.get((t, ci), lambda: signaly.gotovit(ist, t, sid, pr[ci], div, den))
    par = {e: avtomat.parametry(p, e, comm, zakr=False, yakor=yakor) for e in es}
    goda = _goda(p, per)
    pa_pb = {t: _granicy(daty[t], nach, per.konec) for t in bumagi}
    if p.rang is not None:          # K25: раз в неделю N худших; позиции и комиссия — `rang_schet.py`
        return rang_schet.baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb)
    if p.razryv_div is not None:    # K27: закрытие дивидендного разрыва; события, позиции и комиссия — `razryv_div_schet.py`
        return razryv_div_schet.baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb)
    for blok in (nochnoj, razryv_otkr, impuls, lozhnyj_proboj, shok, polosa_chas, polosa_den):     # K28, K35, K46, K54b: внутридневные (`polosa_den` — многодневные сделки на тех же барах, `vnutridnevnye.raschet`) блоки на 10-минутных барах (`nochnoj.py`, …, общее — `vnutridnevnye.py`)
        if getattr(p, blok.__name__.rsplit(".", 1)[1]) is not None:
            return blok.baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb)
    pos = {e: {t: np.zeros(vh[t].n) for t in bumagi} for e in es}
    gro = {e: {t: np.zeros(vh[t].n) for t in bumagi} for e in es}
    kom = {e: {t: np.zeros(vh[t].n) for t in bumagi} for e in es}
    sdel = {e: {t: [] for t in bumagi} for e in es}
    sil = {e: {t: [] for t in bumagi} for e in es}          # K41: сила сигнала каждой сделки (для `maks_pozicij`)
    if goda is None:
        nabory = {t: nab(t, 0) for t in bumagi}
        dop = otbor_bumag.maska_n_sil([nabory[t].t for t in bumagi], [nabory[t].sig for t in bumagi], [nabory[t].sila for t in bumagi],
                                      [(razgon, vh[t].n) for t in bumagi], p.otbor.n_sil)
        dop = oborot.k_maske(ist, p, bumagi, [vh[t].t for t in bumagi], dop, den)          # K38: `otbor.oborot` (null — без изменений)
        for t, d in zip(bumagi, dop):
            for e in es:
                x = avtomat.zapusk(nabory[t], d, razgon, vh[t].n, par[e])
                pos[e][t], gro[e][t], kom[e][t] = x[0], x[1], x[2]
                if p.maks_pozicij is not None:      # K41: сделки полностью (отбор — ниже, `maks_pozicij.primenit`), фильтр по периоду — после отбора
                    sdel[e][t].append(x[3])
                    sil[e][t].append(mp.sily(nabory[t], x[3], e))
                else:
                    sdel[e][t].append(x[3][(x[3][:, 0] >= pa_pb[t][0]) & (x[3][:, 0] < pa_pb[t][1])] if len(x[3]) else x[3])
    else:
        fr = {e: {} for e in es}
        if nk > 1 or p.otbor.pribylnost is not None:
            for ci in range(nk):
                for t in bumagi:
                    nb = nab(t, ci) if nk == 1 else signaly.gotovit(ist, t, sid, pr[ci], div, den)
                    for e in es:
                        x = avtomat.zapusk(nb, np.ones(vh[t].n, dtype=bool), 0, vh[t].n, par[e])
                        r = pokazateli.dnevnoj(vh[t].t, x[0], x[1], x[2], 0, vh[t].n)
                        fr[e][(t, ci)] = (r["dni"], r["net"])
        for e in es:
            pz = avtomat.parametry(p, e, comm, zakr=True, yakor=yakor)
            for y in goda:
                kb = otbor_bumag.vybor_goda(fr[e], bumagi, nk, p.parametry, p.otbor, y, per.nachalo_okna)
                if vybory is not None:
                    vybory[(sid, e, y)] = dict(kb)          # для тестов честности: что выбрано на год y (комбинация или None)
                torg = [t for t in bumagi if kb[t] is not None]
                rng = {t: _granicy(daty[t], max(per.nachalo, pd.Timestamp(y, 1, 1)), min(per.konec, pd.Timestamp(y, 12, 31))) for t in torg}
                nb = {t: nab(t, kb[t]) for t in torg}
                dop = otbor_bumag.maska_n_sil([nb[t].t for t in torg], [nb[t].sig for t in torg], [nb[t].sila for t in torg],
                                              [rng[t] for t in torg], p.otbor.n_sil)
                dop = oborot.k_maske(ist, p, torg, [nb[t].t for t in torg], dop, den)
                for t, d in zip(torg, dop):
                    a, b = rng[t]
                    if b <= a:
                        continue
                    x = avtomat.zapusk(nb[t], d, a, b, pz)
                    pos[e][t][a:b], gro[e][t][a:b], kom[e][t][a:b] = x[0][a:b], x[1][a:b], x[2][a:b]
                    sdel[e][t].append(x[3])
                    sil[e][t].append(mp.sily(nb[t], x[3], e))
    if p.maks_pozicij is not None:      # K41: второй проход по готовым сделкам всех бумаг (позиции, доход, комиссия и список сделок отклонённых убираются)
        res = [mp.primenit(p.maks_pozicij, e, bumagi, pos[e], gro[e], kom[e], {t: np.vstack(sdel[e][t]) if sdel[e][t] else np.zeros((0, 4)) for t in bumagi},
                           {t: np.concatenate(sil[e][t]) if sil[e][t] else np.zeros(0) for t in bumagi},
                           {t: daty[t].astype(np.int64) for t in bumagi}, pa_pb) for e in es]
        pos, gro, kom = ({e: r[i] for e, r in zip(es, res)} for i in range(3))
        sdel = {e: {t: [r[3][t]] for t in bumagi} for e, r in zip(es, res)}
    return pos, gro, kom, sdel


def barnye_ryady(ist, sid, p, es, per, bumagi, comm, yakor, razgon, nach, vybory=None, div=False, den="fajl"):
    """(pos, gro, kom, sdel) набора правил по барам. K18: при `p.ansambl` — среднее по членам (`ansambl.py`). K29: выделено из `_strategiya` без изменений."""
    chleny = variant.chleny(p)
    summa = None
    for c in chleny:
        x = _baru(ist, sid, c, es, per, bumagi, comm, yakor, razgon, nach, vybory, div, den)
        summa = x if summa is None else ansambl.slozhit(summa, x)
    return ves.umnozhit(summa if len(chleny) == 1 else ansambl.usrednit(summa, len(chleny)), p)      # K39: `ves` (null — без изменений)


def _strategiya(ist, sid, p, es, per, bumagi, comm, yakor, razmetka, razgon, nach, vybory=None, div=False, den="fajl"):
    """{e: (дневные ряды по бумагам, сделки по бумагам)}. K18: при `p.ansambl` ряды баров — среднее по членам (`ansambl.py`), дальше код тот же."""
    pos, gro, kom, sdel = barnye_ryady(ist, sid, p, es, per, bumagi, comm, yakor, razgon, nach, vybory, div, den)
    vh = {t: ist.ryad(p.tf_vhoda, p.sessii, t, False, den) for t in bumagi}
    pa_pb = {t: _granicy(vh[t].t.astype("datetime64[ns]").astype("datetime64[D]"), nach, per.konec) for t in bumagi}
    out = {}
    for e in es:
        ry = {}
        for t in bumagi:
            a, b = pa_pb[t]
            ry[t] = pokazateli.dnevnoj(vh[t].t, pos[e][t], gro[e][t], kom[e][t], a, b, razmetka)
        sd = {t: (np.vstack(sdel[e][t]) if sdel[e][t] else np.zeros((0, 4))) for t in bumagi}
        dv = {t: np.asarray(vh[t].t).astype("datetime64[ns]").astype("datetime64[D]")[sd[t][:, 0].astype(int)] for t in bumagi}
        out[e] = (ry, sd, dv)
    return out


def _opisat(nach, konec):
    return f"{nach:%d.%m.%Y}-{konec:%d.%m.%Y}"


def kalendar(nach, per):
    """K20: календарные границы периода показателей — начало периода (его календарная дата, а не первая сессия) либо 1 января года отбора."""
    a = per.kal_nachalo if per.kal_nachalo is not None and nach == per.nachalo else nach
    return a, per.kal_konec if per.kal_konec is not None else per.konec


def schitat_variant(ist, v, per, stavka_fn, es=(0, 1), bumagi=variant.BUMAGI, comm=KOMISSIYA, yakor=False, razmetka="realizaciya",
                    razgon=0, vybory=None, shkala="252"):
    """{e: Rezultat}. v — variant.Variant; per — Period; stavka_fn(daty) → (rf_cd, kr_ann); vybory — словарь для записи выбора по годам.
    shkala: "252" (умолчание, деление на 252 — числа прежние) или "kalendarnaya" (K20: G = календарные дни периода / 365,25)."""
    if shkala not in SHKALY:
        raise ValueError(f"shkala = {shkala!r}; допустимо {SHKALY}")
    if isinstance(v, sborka_zagruzka.Sborka):      # K29: сумма стратегий других вариантов (`sborka_schet.py`)
        from . import sborka_schet
        return sborka_schet.schitat(ist, v, per, stavka_fn, es, tuple(bumagi), comm, yakor, razmetka, razgon, shkala)
    bumagi = tuple(bumagi)
    res = {}
    nach = max(_nachalo(v.S1, per), _nachalo(v.S2, per))        # общий период показателей: оба ряда оцениваются на одних и тех же днях
    kal = kalendar(nach, per) if shkala == "kalendarnaya" else None
    let = None if kal is None else pokazateli.let_perioda(*kal)
    for sid in ("S1", "S2"):
        res[sid] = _strategiya(ist, sid, getattr(v, sid), es, per, bumagi, comm, yakor, razmetka, razgon, nach, vybory, v.dividendy, v.den)
    out = {}
    for e in es:
        rs = {}
        for sid in ("S1", "S2"):
            ry, sd, dv = res[sid][e]
            port, met = pokazateli.portfel_ryadov(ry, bumagi, stavka_fn, let)
            rs[sid] = RezStr(port, met, pokazateli.shest(port, met, let), np.vstack(list(sd.values())), sd, bumagi, ry,
                             len(variant.chleny(getattr(v, sid))), dv)
        u = rs["S1"].port.index.union(rs["S2"].port.index)
        korr = metriki.korrelyaciya(rs["S1"].port["trading_ret"].reindex(u, fill_value=0.0).values,
                                    rs["S2"].port["trading_ret"].reindex(u, fill_value=0.0).values)
        out[e] = Rezultat(e, _opisat(nach, per.konec), rs["S1"], rs["S2"], korr,
                          {s: pokazateli.po_godam(rs[s].port, kal) for s in ("S1", "S2")}, shkala, kal, let)
    return out
