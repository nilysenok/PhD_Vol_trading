"""K28: блок `razryv_otkr` набора правил — разрыв на открытии: вход против разрыва на открытии, выход до закрытия того же дня.

Контракт — `KARTOCHKA_17.md`, «Определение нового блока»; принятые прочтения — `DVIZHOK.md`, «Дополнение K28». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Сигнал дня D: открытие O первого бара дня и дни ≤ D−1 (в окно O не входит); от исполнения не зависит. Позиция через ночь не переносится.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import ili as il, kalendar as kl, limit_razryva as lr, obem_otkr as oo, podtverzhdenie as pt, polosa_10m as p10, polosa_doh as pd_, razryv_indeks as ri, vchera as vc, vchera_sila as vs, vnutridnevnye as vn
from . import diapazon as dg, storony as st, zapret_korotkih as zk       # K48
from . import uderzhanie as uz, ves_po_sile as vps, vtoroj_den as vd     # K49
from . import odin_storony as os_, povtor as pv                          # K50
from . import cel_posle as cpo, mediana_razryva as mr, oborot_rang as orn, ves_storon as vst      # K51
from . import dolya_oborota as dob, obshchee_k53 as ob53, sila_atr as sa, sila_mad as sm, za_diapazon as zd      # K53
from . import porog_likvid as pl                                         # K54
from . import pered as pr, rynok_bar1 as rb1, zapas_do_celi as zdc       # K55
from . import cel2 as c2, ves_dnya as vd2                                # K56
from . import otbor_po_itogu as oi, pauza_bumagi as pb, ves_po_sigme as vsg      # K57
from . import cel_sigma as cs, klass_sigma as ks, kvantil as kq, porog_sigma as ps_      # K58
from . import otrasl_odin as oro, vchera_obem as vo                      # K59
from . import bez_bumag as bb, filtr_korotkih as fk, sklonnost as sk     # K60
from . import dobor as db, tolpa as tl                                   # K61
from .shirota import BUMAGI

SILY = ("z", "polosa", "polosa_razryva", "polosa_10m", "polosa_doh", *vs.SILY, "diapazon", *ob53.NOVYE_SILY)      # K48: + diapazon (только S1); K53: + atr, z_mad, polosa_mad
SILA_SID = {"S1": ("z", "vchera_z", "diapazon", "atr", "z_mad"), "S2": ("z", "polosa", "polosa_razryva", "polosa_10m", "polosa_doh", "vchera_polosa", "polosa_mad")}      # K30: у S2 добавлено `polosa_razryva`; K41: `polosa_10m`; K42: `polosa_doh` и `z` (круг 28: тот же вход, другой выход); K46: `vchera_z` (S1), `vchera_polosa` (S2); K53: `atr`, `z_mad` (S1), `polosa_mad` (S2)
BEZ_POLOSY = ("polosa", "polosa_10m", "polosa_doh")                  # силы, при которых `maks`, `otnositelno_indeksa`, `otn_10` не определены


@dataclass(frozen=True)
class RazryvOtkr:
    sila: str = "z"
    okno: int = 20
    porog: float = 1.5
    cel: Optional[float] = None
    vyhod_vremya: Optional[str] = None
    maks: Optional[float] = None            # K36: null | верхняя граница силы сигнала (в хэш при null не входит)
    stop: Optional[float] = None            # K36: null | уровень остановки в долях разрыва (в хэш при null не входит)
    maks_signalov: Optional[int] = None     # K37: null | не больше стольких бумаг из 17 с сигналом в день (в хэш при null не входит)
    otnositelno_indeksa: Optional[bool] = None  # K37: null | true — разрыв за вычетом разрыва индекса (в хэш при null не входит)
    otn_10: Optional[bool] = None           # K38: null | true — разрыв относительно индекса на баре 10:00 (в хэш при null не входит)
    vnutri: Optional[float] = None          # K41: null | число ≥ 0 (только при sila = polosa) — вчерашнее закрытие внутри полосы шириной vnutri (в хэш при null не входит)
    podtverzhdenie: Optional[bool] = None   # K42: null | true — вход после подтверждения баром, следующим за баром сигнала (в хэш при null не входит)
    obem_otkr: Optional[oo.ObemOtkr] = None  # K44: null | {okno, maks | min} — отбор по объёму первого бара дня (`obem_otkr.py`; в хэш при null не входит)
    vchera: Optional[str] = None            # K44: null | po | protiv — знак вчерашней доходности относительно разрыва (`vchera.py`; в хэш при null не входит)
    vchera_sigma: Optional[vc.VcheraSigma] = None  # K44: null | {maks | min} — размер вчерашней доходности в σ (`vchera.py`; в хэш при null не входит)
    ili: Optional[il.Ili] = None            # K46: null | {sila, okno, porog} — второе условие входа, объединение «или» (`ili.py`; в хэш при null не входит)
    limit: Optional[lr.Limit] = None        # K47: null | {dolya, srok} — лимитный вход при продолжении разрыва (`limit_razryva.py`; в хэш при null не входит)
    pereryv: Optional[str] = None           # K47: null | bez | tolko — отбор по перерыву перед днём D (`kalendar.py`; в хэш при null не входит)
    bez_otsechki: Optional[bool] = None     # K47: null | true — сделок нет в день дивидендной отсечки (`kalendar.py`; в хэш при null не входит)
    zapret_korotkih: Optional[bool] = None  # K48: null | true — в дни запрета коротких продаж короткая сделка не открывается (`zapret_korotkih.py`; в хэш при null не входит)
    porog_storon: Optional[st.PorogStoron] = None    # K48: null | {dlinnye, korotkie} — порог по стороне сделки (`storony.py`; в хэш при null не входит)
    filtr_dlinnyh: Optional[st.FiltrDlinnyh] = None  # K48: null | {vid, okno} — фильтр покупок по тренду рынка или бумаги (`storony.py`; в хэш при null не входит)
    uderzhanie_dnej: Optional[int] = None   # K49: null | 1 | 2 — удержание через ночь при недостигнутой цели (`uderzhanie.py`; в хэш при null не входит)
    vtoroj_den: Optional[str] = None        # K49: null | dobavit | tolko — вход второго дня (`vtoroj_den.py`; в хэш при null не входит)
    maks_signalov_storony: Optional[int] = None  # K50: null | не больше стольких бумаг той же стороны с сигналом в день; заменяет maks_signalov (`odin_storony.py`; в хэш при null не входит)
    cel_storon: Optional[os_.CelStoron] = None   # K50: null | {dlinnye, korotkie} — cel по стороне сделки (`odin_storony.py`; в хэш при null не входит)
    povtor: Optional[int] = None            # K50: null | 1 | 2 — повторный вход после выхода по цели (`povtor.py`; в хэш при null не входит)
    cel_posle: Optional[cpo.CelPosle] = None     # K51: null | {vremya, cel} — цель ближе к цене входа с заданного бара (`cel_posle.py`; в хэш при null не входит)
    oborot_rang: Optional[orn.OborotRang] = None  # K51: null | {okno, luchshie | hudshie} — отбор бумаг по рангу среднего оборота (`oborot_rang.py`; в хэш при null не входит)
    mediana_maks: Optional[float] = None    # K51: null | k — сделки дня только при |медиана g / σ по 17 бумагам| ≤ k (`mediana_razryva.py`; в хэш при null не входит)
    dolya_oborota: Optional[dob.DolyaOborota] = None  # K53: null | {kapital_mln, dolya} — размер сделки ограничен долей оборота первого бара (`dolya_oborota.py`; в хэш при null не входит)
    za_diapazon: Optional[str] = None       # K53: null | obe | dlinnye — открытие за вчерашним диапазоном (`za_diapazon.py`; в хэш при null не входит)
    porog_likvid: Optional[pl.PorogLikvid] = None  # K54: null | {okno, luchshie, dlinnye, korotkie} — пороги сторон для наиболее ликвидных бумаг (`porog_likvid.py`; в хэш при null не входит)
    rynok_bar1: Optional[str] = None        # K55: null | protiv | po | otn_protiv — первый бар остального рынка (`rynok_bar1.py`; в хэш при null не входит)
    pered: Optional[pr.Pered] = None        # K55: null | {vid, dnej, znak, porog} — движение бумаги перед разрывом (`pered.py`; в хэш при null не входит)
    zapas_do_celi: Optional[float] = None   # K55: null | x, % — запас до цели от цены входа не меньше x (`zapas_do_celi.py`; в хэш при null не входит)
    cel2: Optional[c2.Cel2] = None          # K56: null | {dolya, cel} — выход в два приёма: доля на цели cel, остаток на дальней цели либо на закрытии дня (`cel2.py`; в хэш при null не входит)
    otbor_po_itogu: Optional[oi.OtborPoItogu] = None  # K57: null | {min_sdelok} — бумага пропускается, пока теневой итог правила по ней не положителен (`otbor_po_itogu.py`; в хэш при null не входит)
    pauza_bumagi: Optional[int] = None      # K57: null | k — после состоявшейся сделки бумага k торговых дней не торгуется (`pauza_bumagi.py`; в хэш при null не входит)
    porog_sigma: Optional[ps_.PorogSigma] = None  # K58: null | {klass, dlinnye, korotkie} — пороги сторон для бумаг класса σ (`porog_sigma.py`; в хэш при null не входит)
    cel_sigma: Optional[cs.CelSigma] = None  # K58: null | {klass, cel} — доля разрыва для цели бумаг класса σ (`cel_sigma.py`; в хэш при null не входит)
    otrasl_odin: Optional[oro.OtraslOdin] = None  # K59: null | {gruppy, porog, rezhim} — отбор по соседям бумаги в отрасли (`otrasl_odin.py`; в хэш при null не входит)
    vchera_obem: Optional[vo.VcheraObem] = None  # K59: null | {okno, maks | min} — отбор по вчерашнему дневному объёму бумаги (`vchera_obem.py`; в хэш при null не входит)
    sklonnost: Optional[sk.Sklonnost] = None  # K60: null | {okno, maks} — отбор по корреляции разрыва и движения дня бумаги за прошлые дни (`sklonnost.py`; в хэш при null не входит)
    bez_bumag: Optional[tuple] = None       # K60: null | список тикеров — по названным бумагам сделок нет, сигналы входят в счёт maks_signalov (`bez_bumag.py`; в хэш при null не входит)
    filtr_korotkih: Optional[fk.FiltrKorotkih] = None  # K60: null | {vid, okno, znak} — фильтр коротких по тренду рынка или бумаги (`filtr_korotkih.py`; в хэш при null не входит)
    dobor: Optional[db.Dobor] = None        # K61: null | {shag, dolya} — добор в ту же сделку при расширении разрыва (`dobor.py`; в хэш при null не входит)
    tolpa: Optional[tl.Tolpa] = None        # K61: null | {brat} — в людные дни сделки по brat сигналам с наибольшим |z| (`tolpa.py`; в хэш при null не входит)


DOPUSTIMO = {
    "razryv_otkr.sila": "z (S1; с K42 и S2 — тот же вход, другой выход): z =ln(O / C(D−1)) / σ, длинная при z < −porog, короткая при z > porog | polosa (только S2): O ≤ SMA − porog·σ_C (длинная), O ≥ SMA + porog·σ_C (короткая), по okno закрытиям дней ≤ D−1 | polosa_razryva (только S2, K30): G = ln(O / C(D−1)), длинная при G(D) ≤ M − porog·S, короткая при G(D) ≥ M + porog·S, M и S (ddof = 1) по okno последним определённым G раньше D | "
                          "polosa_10m (только S2, K41): SMA и σ (ddof = 1) по okno закрытиям 10-минутных баров основной сессии до дня D; O строго ниже SMA − porog·σ — длинная, выше SMA + porog·σ — короткая | "
                          "polosa_doh (только S2, K42): r(d) = C(d) / C(d−1) − 1, m и σ (ddof = 1) по okno значениям r(D−okno)…r(D−1), g = O / C(D−1) − 1; g < m − porog·σ — длинная, g > m + porog·σ — короткая (строго)",
    "razryv_otkr.okno": "целое 5..250 — окно σ или SMA и σ_C, дней (при sila = polosa_10m — число 10-минутных баров)",
    "razryv_otkr.podtverzhdenie": "null или true (K42; несовместимо с otn_10, stop) — бар подтверждения — следующий за первым баром дня: закрытие в сторону возврата (покупка — выше его открытия) и цель cel в барах сигнала и подтверждения не достигнута; "
                                  "вход — по закрытию бара подтверждения (закрытие t) либо по открытию следующего бара; цель — с бара после бара входа (закрытие t) либо с бара входа; maks_signalov считает сигналы до подтверждения",
    "razryv_otkr.vnutri": "null или число ≥ 0 (K41; только при sila = polosa) — сигнал polosa дополнительно требует |C(D−1) − SMA| ≤ vnutri·σ_C (та же полоса, граница включена)",
    "razryv_otkr.porog": "число > 0 — S1: порог z; S2: k полосы",
    "razryv_otkr.cel": "null или число (0, 1] — доля разрыва, при закрытии которой выход по уровню U = O + cel·(C(D−1) − O)",
    "razryv_otkr.vyhod_vremya": "null (выход по закрытию последнего бара дня) или строка ЧЧ:ММ — начало 10-минутного бара основной сессии, по закрытию которого выход",
    "razryv_otkr.maks": "null или число > porog (K36; только при sila = z либо polosa_razryva) — входа нет, если |z| > maks (z) либо разрыв G вне M ± maks·S (polosa_razryva); граница включена",
    "razryv_otkr.stop": "null или число > 0 (K36) — остановка W = O·(1 − stop·|g|) длинной, O·(1 + stop·|g|) короткой, g = O / C(D−1) − 1; проверяется с бара после бара входа, раньше цели: бар открылся за W — выход по открытию, иначе low ≤ W (high ≥ W) — по W; цель и остановка в одном баре — остановка",
    "razryv_otkr.maks_signalov": "null или целое ≥ 1 (K37) — в день, когда число бумаг из 17 с сигналом этой же стратегии (любой стороны, после maks, до самого maks_signalov) больше значения, сделок нет ни по одной бумаге",
    "razryv_otkr.otnositelno_indeksa": "null или true (K37; только при sila = z либо polosa_razryva) — разрыв g^отн = g − g^инд (индекс — 10-минутные бары основной сессии), σ по относительным дневным доходностям; знак g противоположен g^отн — сигнала нет",
    **oo.DOPUSTIMO, **vc.DOPUSTIMO, **il.DOPUSTIMO, **lr.DOPUSTIMO, **kl.DOPUSTIMO, **zk.DOPUSTIMO, **st.DOPUSTIMO, **uz.DOPUSTIMO, **vd.DOPUSTIMO, **os_.DOPUSTIMO, **pv.DOPUSTIMO, **cpo.DOPUSTIMO, **orn.DOPUSTIMO, **mr.DOPUSTIMO, **dob.DOPUSTIMO, **zd.DOPUSTIMO, **pl.DOPUSTIMO, **rb1.DOPUSTIMO, **pr.DOPUSTIMO, **zdc.DOPUSTIMO, **c2.DOPUSTIMO, **oi.DOPUSTIMO, **pb.DOPUSTIMO, **ps_.DOPUSTIMO, **cs.DOPUSTIMO, **oro.DOPUSTIMO, **vo.DOPUSTIMO, **sk.DOPUSTIMO, **bb.DOPUSTIMO, **fk.DOPUSTIMO, **db.DOPUSTIMO, **tl.DOPUSTIMO,       # K44, K46, K47, K48, K49, K50, K51, K53, K54, K55, K56, K57, K58, K59, K60, K61
    "razryv_otkr.otn_10": "null или true (K38; только при sila = z либо polosa_razryva; несовместимо с otnositelno_indeksa, maks, stop) — момент решения: бар 10:00 бумаги и индекса (нет любого — сигнала нет), "
                          "g^отн = ln(P / C(D−1)) − ln(I / C^инд(D−1)), P, I — открытия баров 10:00; вход — по P (закрытие t) либо по открытию следующего бара; цель U = P·exp(−cel·g^отн) с бара после бара входа",
}
DOPUSTIMO["razryv_otkr.sila"] += " | " + vs.OPISANIE["razryv_otkr.sila"] + " | " + dg.OPISANIE["razryv_otkr.sila"] + " | " + sa.OPISANIE + " | " + sm.OPISANIE      # K46, K48, K53


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `razryv_otkr` (контракт 17). v(условие, сообщение) бросает VariantOshibka. p.razryv_otkr = null — ничего не проверяется."""
    r = p.razryv_otkr
    if r is None:
        return
    d = f"{imya}.razryv_otkr"
    vn.oshibki(p, d, v, "razryv_otkr")
    v(r.sila in SILY and (imya not in SILA_SID or r.sila in SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z или vchera_z, у S2 z, polosa, polosa_razryva, polosa_10m, polosa_doh или vchera_polosa)")
    v(5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 5..250")
    v(math.isfinite(r.porog) and (r.porog > 0 or (r.sila == "diapazon" and r.porog == 0)), f"{d}.porog: {r.porog!r}")      # K48: у diapazon porog = 0 — без условия на размер
    v(r.cel is None or (math.isfinite(r.cel) and 0 < r.cel <= 1), f"{d}.cel: {r.cel!r} вне (0, 1]")
    v(r.vyhod_vremya is None or vn.vremya(r.vyhod_vremya) is not None, f"{d}.vyhod_vremya: {r.vyhod_vremya!r}")
    v(r.maks is None or (math.isfinite(r.maks) and r.maks > r.porog), f"{d}.maks: {r.maks!r} (нужно число больше porog = {r.porog!r})")         # K36
    v(r.maks is None or r.sila not in BEZ_POLOSY, f"{d}.maks: при sila = polosa (polosa_10m) не определён")
    v(r.stop is None or (math.isfinite(r.stop) and r.stop > 0), f"{d}.stop: {r.stop!r}")
    v(r.maks_signalov is None or r.maks_signalov >= 1, f"{d}.maks_signalov: {r.maks_signalov!r} (нужно целое ≥ 1)")      # K37
    v(r.otnositelno_indeksa is None or r.otnositelno_indeksa is True, f"{d}.otnositelno_indeksa: {r.otnositelno_indeksa!r} (true либо null)")
    v(r.otnositelno_indeksa is None or r.sila not in BEZ_POLOSY, f"{d}.otnositelno_indeksa: при sila = polosa (polosa_10m) не определено")
    v(r.otn_10 is None or r.otn_10 is True, f"{d}.otn_10: {r.otn_10!r} (true либо null)")                                   # K38
    v(r.otn_10 is None or (r.sila not in BEZ_POLOSY and r.otnositelno_indeksa is None and r.maks is None and r.stop is None),
      f"{d}.otn_10: при sila = polosa, otnositelno_indeksa, maks, stop не определено")
    v(r.vnutri is None or (math.isfinite(r.vnutri) and r.vnutri >= 0 and r.sila == "polosa"), f"{d}.vnutri: {r.vnutri!r} (число ≥ 0, только при sila = polosa)")     # K41
    v(r.podtverzhdenie is None or r.podtverzhdenie is True, f"{d}.podtverzhdenie: {r.podtverzhdenie!r} (true либо null)")        # K42
    v(r.podtverzhdenie is None or (r.otn_10 is None and r.stop is None), f"{d}.podtverzhdenie: при otn_10, stop не определено")
    oo.proverit(r, d, v), vc.proverit(r, d, v), il.proverit(r, d, v), vs.proverit(r, d, v), lr.proverit(r, d, v), kl.proverit(r, d, v)      # K44, K46, K47
    st.proverit(r, d, v), dg.proverit(r, d, v)      # K48
    uz.proverit(r, d, v), vd.proverit(r, d, v)      # K49
    os_.proverit(r, d, v, p), pv.proverit(r, d, v)  # K50
    cpo.proverit(p, r, d, v), orn.proverit(p, r, d, v), mr.proverit(p, r, d, v)      # K51
    sa.proverit(p, r, d, v), sm.proverit(p, r, d, v), dob.proverit(p, r, d, v), zd.proverit(p, r, d, v)      # K53
    pl.proverit(p, r, d, v)      # K54
    rb1.proverit(p, r, d, v), pr.proverit(p, r, d, v), zdc.proverit(p, r, d, v)      # K55
    c2.proverit(p, r, d, v)      # K56
    oi.proverit(p, r, d, v), pb.proverit(p, r, d, v)      # K57
    ps_.proverit(p, r, d, v), cs.proverit(p, r, d, v)     # K58
    oro.proverit(p, r, d, v), vo.proverit(p, r, d, v)     # K59
    sk.proverit(p, r, d, v), bb.proverit(p, r, d, v), fk.proverit(p, r, d, v)     # K60
    db.proverit(p, r, d, v), tl.proverit(p, r, d, v)     # K61
    v(all(x is None for x in (r.obem_otkr, r.vchera, r.vchera_sigma)) or (r.podtverzhdenie is None and r.otn_10 is None and r.stop is None),
      f"{d}: obem_otkr, vchera, vchera_sigma при podtverzhdenie, otn_10, stop не определены")


def polosa_razryva(g, okno):
    """K30: (M, S) для каждого дня D — среднее и стандартное отклонение (ddof = 1) по `okno` последним определённым G(d), d < D (G(D) в окно не входит;
    день без G пропускается). NaN — нет `okno` значений; S = NaN при нулевом размахе окна (S = 0 — сигнала нет, как у σ K28)."""
    idx = np.flatnonzero(np.isfinite(g))
    c = np.searchsorted(idx, np.arange(len(g)))                      # сколько определённых G раньше дня k
    w = vn.okna(np.r_[g[idx], np.nan], okno)[c]
    return w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def storony(g, m, s, porog):
    """(длинная, короткая): G ≤ M − porog·S; G ≥ M + porog·S (граница включена; NaN — сигнала нет)."""
    return g <= m - porog * s, g >= m + porog * s


def signal_10(vh, d, r, ind):
    """K38: (длинная, короткая) при `otn_10`: оценка g^отн на баре 10:00 (открытия бумаги и индекса) по прошлым дням; NaN — сигнала нет. Знак стороны — как у разрыва: ниже — длинная."""
    if ind is None:
        raise ValueError("razryv_otkr.otn_10 требует ряд индекса")
    _, g, rd = ri.razryv_10(vh, d, ind)
    if r.sila == "polosa_razryva":
        m, s = polosa_razryva(g, okno=r.okno)                        # (именованный аргумент: мутанты K30 ищут строку вызова в `signal` по тексту)
        return storony(g, m, s, r.porog)
    z = g / ri.sigma_ryada(x=rd, okno=r.okno)                       # (именованные аргументы: прежние мутанты K37 ищут строку вызова в `signal` по тексту)
    return z < -r.porog, z > r.porog


def signal(vh, d, r, ind=None):
    """(длинная, короткая) по дням: оценка по открытию O первого бара дня и дням ≤ D−1. ind (K37) — ряд индекса 10-минутных баров: нужен при `otnositelno_indeksa` и `otn_10` (K38, бар 10:00)."""
    if r.porog_storon is not None:                                   # K48: порог по стороне сделки (`storony.py`)
        return st.signal(signal, vh, d, r, ind)
    if r.ili is not None:                                            # K46: основное условие или `ili` (`ili.py`)
        return il.signal(signal, vh, d, r, ind)
    if r.sila == "kvantil":                                          # K58: условие `ili` — разрыв против собственной истории (`kvantil.py`; основным `sila` быть не может)
        return kq.signal(vh, d, r)
    if r.sila == "diapazon":                                         # K48: пробой диапазона последних дней (`diapazon.py`)
        return dg.signal(vh, d, r)
    if r.sila == "atr":                                              # K53: разрыв в долях среднего дневного диапазона (`sila_atr.py`)
        return sa.signal(vh, d, r)
    if r.sila in sm.SILY:                                            # K53: z и полоса доходностей с устойчивой σ (`sila_mad.py`)
        return sm.signal(vh, d, r)
    if r.sila in vs.SILY:                                           # K46: сигнал по вчерашнему дню (`vchera_sila.py`)
        return vs.signal(d, r)
    if r.otn_10:
        return signal_10(vh, d, r, ind)
    O = vh.o[d.nach]
    g = np.log(O / np.r_[np.nan, d.cl[:-1]])
    sog, rd = True, None
    if r.otnositelno_indeksa:                                        # K37: g^отн = g − g^инд; знак g противоположен g^отн — сигнала нет
        if ind is None:
            raise ValueError("razryv_otkr.otnositelno_indeksa требует ряд индекса")
        gi, rd = ri.otnositelnye(vh, d, ind)
        sog = ~(g * (g - gi) < 0)
        g = g - gi
    if r.sila == "polosa_razryva":                                   # K30: полоса по ряду самих разрывов
        m, s = polosa_razryva(g, r.okno)
        dl, kr = storony(g, m, s, r.porog)
        if r.maks is not None:                                       # K36: разрыв внутри M ± maks·S (границы включены)
            dl, kr = dl & (g >= m - r.maks * s), kr & (g <= m + r.maks * s)
        return dl & sog, kr & sog
    if r.sila == "z":
        z = g / (vn.sigma_dnej(d.cl, r.okno) if rd is None else ri.sigma_ryada(rd, r.okno))
        dl, kr = z < -r.porog, z > r.porog
        if r.maks is not None:                                       # K36: |z| ≤ maks (граница включена)
            dl, kr = dl & (z >= -r.maks), kr & (z <= r.maks)
        return dl & sog, kr & sog
    if r.sila == "polosa_10m":                                       # K41: полоса по закрытиям 10-минутных баров до дня D
        return p10.storony(O, *p10.polosa(vh, d, r.okno), r.porog)
    if r.sila == "polosa_doh":                                       # K42: полоса по дневным доходностям дней до D; g = O / C(D−1) − 1
        return pd_.storony(O / np.r_[np.nan, d.cl[:-1]] - 1.0, *pd_.polosa(d.cl, r.okno), r.porog)
    sma, sd = vn.polosa(d.cl, r.okno)
    dl, kr = O <= sma - r.porog * sd, O >= sma + r.porog * sd
    if r.vnutri is not None:                                         # K41: вчерашнее закрытие внутри той же полосы шириной vnutri (граница включена)
        vnutri = np.abs(np.r_[np.nan, d.cl[:-1]] - sma) <= r.vnutri * sd
        dl, kr = dl & vnutri, kr & vnutri
    return dl, kr


def napravleniya(p, dl, kr):
    """K47: (длинная, короткая) с учётом `napravleniya` набора правил: `dlinnye` убирает короткие, `korotkie` — длинные."""
    return dl & (p.napravleniya != "korotkie"), kr & (p.napravleniya != "dlinnye")


def chislo_signalov(ist, p, div, den, ind):
    """K37: {календарный день (целые сутки): число бумаг из 17 (имеющихся у источника) с сигналом этой же стратегии} — любой стороны, с `maks`, без самого `maks_signalov`, без фильтров
    `trend`, `rynok` и разгона; день короче `MIN_BAROV` баров сигнала не даёт, направления — как у набора правил. Общий счёт: результат не зависит от порядка бумаг."""
    r, est, out, sv = p.razryv_otkr, set(ist.tikery(p.tf_vhoda, den)), {}, {}
    for t in (b for b in BUMAGI if b in est):
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d = vn.Dni(vh)
        pl.zapomnit(ist, vh, t, p, div, den)                         # K54: ранг оборота бумаги (`porog_likvid`; null — ничего)
        ks.zapomnit(ist, vh, t, p, div, den)                         # K58: класс σ бумаги (`porog_sigma`, `cel_sigma`; null — ничего)
        dl, kr = signal(vh, d, r, ind)
        dl = napravleniya(p, dl, kr)[0]                              # K47: `korotkie` убирает длинные из счёта (короткие — условием ниже, как прежде)
        m = (dl | (kr & (p.napravleniya != "dlinnye"))) & (d.baru >= vn.MIN_BAROV)
        for x in vh.t[d.nach[m]] // vn.SUTKI:
            out[int(x)] = out.get(int(x), 0) + 1
        sv[t] = (vh, d, m)
    if r.tolpa is not None:                                          # K61: выбор сильнейших сигналов людных дней (`tolpa.py`) — после счёта всех бумаг
        tl.zapomnit(sv, out, r, p.napravleniya)
    return out


def sdelki(vh, d, dop, p, e, razgon, ind=None, chislo=None, comm=None, tab=None):
    """Сделки одной бумаги: вход (e = 0: по открытию первого бара; e = 1: по открытию второго), выход в тот же день — по уровню (раньше), по времени или по закрытию дня.
    ind — ряд индекса (`otnositelno_indeksa`), chislo — результат `chislo_signalov` (`maks_signalov`); K57: comm — комиссия (`otbor_po_itogu`), tab — таблица σ бумаг (`ves.po_sigme`)."""
    r = p.razryv_otkr
    tn = oi.teni(sdelki, vh, d, dop, p, e, razgon, ind, chislo, comm) if r.otbor_po_itogu is not None else None      # K57: теневые сделки — тот же счёт без поля
    byli = []                                                        # K57: дни состоявшихся сделок бумаги (`pauza_bumagi`)
    dl, kr = napravleniya(p, *signal(vh, d, r, ind))
    if r.maks_signalov is not None:                                  # K37: сигналов дня больше m — сделок нет ни по одной бумаге
        if chislo is None:
            raise ValueError("razryv_otkr.maks_signalov требует число сигналов дня (chislo_signalov)")
        ok = np.array([chislo.get(int(x), 0) <= r.maks_signalov for x in vh.t[d.nach] // vn.SUTKI], dtype=bool)
        if r.tolpa is not None:                                      # K61: в людные дни — только выбранные по |z| (остальные отборы — ниже, после выбора)
            ok = ok | tl.maska(vh, r, p.napravleniya)
        dl, kr = dl & ok, kr & ok
    if r.maks_signalov_storony is not None:                          # K50: сигналов той же стороны больше n — сделок этой стороны нет ни по одной бумаге (`odin_storony.py`)
        if chislo is None:
            raise ValueError("razryv_otkr.maks_signalov_storony требует число сигналов дня по сторонам (odin_storony.chislo)")
        ol, ok = os_.maska(vh, d, chislo, r.maks_signalov_storony)
        dl, kr = dl & ol, kr & ok
    if r.vchera is not None or r.vchera_sigma is not None:           # K44: отбор по вчерашнему дню — после счёта maks_signalov (`chislo_signalov` их не знает)
        otb = vc.maska(vh, d, r)
        dl, kr = dl & otb, kr & otb
    if r.obem_otkr is not None:                                      # K44: отбор по объёму первого бара дня
        otb = oo.maska(vh, d, r.obem_otkr)
        dl, kr = dl & otb, kr & otb
    if r.pereryv is not None or r.bez_otsechki:                      # K47: календарный отбор (`kalendar.py`) — после счёта maks_signalov
        otb = kl.maska(vh, d, r)
        dl, kr = dl & otb, kr & otb
    if r.zapret_korotkih:                                            # K48: в дни запрета коротких продаж короткая сделка не открывается (после счёта maks_signalov)
        kr = kr & zk.maska(vh, d)
    if r.za_diapazon is not None:                                    # K53: открытие за вчерашним диапазоном (после счёта maks_signalov)
        dl, kr = zd.otbor(vh, d, r.za_diapazon, dl, kr)
    otr = oro.maska(vh, r.otrasl_odin) if r.otrasl_odin is not None else None                  # K59: отбор по соседям в отрасли (после maks_signalov; применяется после zapas_do_celi)
    vob = vo.maska(vh, d, r.vchera_obem) if r.vchera_obem is not None else None                # K59: отбор по вчерашнему объёму бумаги
    out, kand, zanyato = [], [], -1                                  # K49: kand — сделки блока для второго дня; zanyato — последний день открытой (удержанной) позиции
    b10, g10 = (ri.razryv_10(vh, d, ind)[:2]) if r.otn_10 else (None, None)
    rs = os_.po_storonam(r)                                          # K50: блок со своей целью для каждой стороны (`cel_storon`; без него — тот же блок)
    for k in np.flatnonzero((dl | kr) & (d.baru >= vn.MIN_BAROV)):
        if k <= zanyato:                                             # K49: пока позиция бумаги открыта, новые сигналы не исполняются
            continue
        f, l, s = int(d.nach[k]), int(d.kon[k]), (1 if dl[k] else -1)
        r = rs[s] if r.cel_sigma is None else cs.dlya_dnya(rs[s], vh, k)        # K58: цель по классу σ бумаги (`cel_sigma.py`)
        if r.otn_10:                                               # K38: решение на баре 10:00 (P — его открытие), вход — он сам либо следующий бар того же дня
            f = int(b10[k])
        if f < razgon or not dop[0 if s > 0 else 1][f] or (r.otn_10 and e == 1 and f + 1 > l):
            continue
        ie = f if e == 0 else f + 1
        pe, sdvig_U = None, (1 if r.otn_10 else 0)
        cp = d.cl[k - 1]
        U = W = None
        if r.sila in vs.SILY:                                        # K46: цель — доля вчерашнего движения от C(D−1); открытие дня D за целью — сделки нет
            godno, U = vs.uroven(vh, d, k, s, r.cel)
            if not godno:
                continue
        elif r.cel is not None:
            U = vh.o[f] * math.exp(-r.cel * g10[k]) if r.otn_10 else vh.o[f] + r.cel * (cp - vh.o[f])
        if r.podtverzhdenie:                                         # K42: вход после бара подтверждения (`podtverzhdenie.py`); нет подтверждения — сделки нет
            pod = pt.vhod(vh, f, l, s, U, e)
            if pod is None:
                continue
            ie, pe, sdvig_U = pod
        if r.obem_otkr is not None and e == 0:                       # K44: объём бара f известен на его закрытии — вход по закрытию бара f (`obem_otkr.vhod`)
            pod = oo.vhod(vh, f, s, U)
            if pod is None:
                continue
            ie, pe, sdvig_U = pod
        x = l if r.vyhod_vremya is None else vn.bar_vremeni(d, k, vn.vremya(r.vyhod_vremya))
        x = max(f if x is None else x, ie)
        if r.limit is not None:                                      # K47: лимитная заявка (`limit_razryva.py`); не исполнилась — сделки нет
            zay = lr.vhod(vh, f, x, s, e, r.limit, lr.cena(r.limit, vh.o[f], vh.o[f] / cp - 1.0, s), U)
            if zay is None:
                continue
            ie, pe, v_bare = zay
            sdvig_U = 1
            if v_bare:                                               # цель достигнута в баре входа (закрытие за целью) — выход по U
                out.append((ie, pe, ie, U, s))
                continue
        if r.zapas_do_celi is not None and not zdc.otkryvat(r.zapas_do_celi, vh.o[ie] if pe is None else pe, U, s):      # K55: запас до цели от фактической цены входа; нет — сделки и комиссии нет
            continue
        ix, px = x, vh.c[x]
        if (otr is not None and not otr[0 if s > 0 else 1][k]) or (vob is not None and not vob[k]):      # K59: `otrasl_odin`, `vchera_obem` — после `zapas_do_celi`, до `pauza_bumagi` и отбора по итогу
            continue
        if r.pauza_bumagi is not None:                               # K57: после состоявшейся сделки бумага k торговых дней не торгуется (`pauza_bumagi.py`); после `zapas_do_celi`
            if not pb.razresheno(k, byli, r.pauza_bumagi):
                continue
            byli.append(k)
        if tn is not None and not oi.mozhno(tn, k, r.otbor_po_itogu.min_sdelok):      # K57: отбор по теневому итогу бумаги в днях раньше D — последним
            continue
        if r.stop is not None:                                      # K36: W = O·(1 − s·stop·|g|), g = O / C(D−1) − 1
            W = vh.o[f] * (1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0))
        hit = urovni(vh, ie, x, s, U, W, sdvig_U) if r.cel_posle is None else cpo.urovni(urovni, vh, d, k, ie, x, s, U, W, sdvig_U, r.cel_posle, vh.o[f], cp)      # K51: смена уровня цели с бара `vremya`
        if hit is None and r.uderzhanie_dnej is not None:            # K49: цель не достигнута — позиция держится до D+n (`uderzhanie.py`)
            *hit, zanyato = uz.derzhat(vh, d, k, s, U, r.uderzhanie_dnej, urovni)
        dbr = None if r.dobor is None else db.dobrat(vh, d, k, ie, x, vh.o[ie] if pe is None else pe, abs(vh.o[f] - cp), s, hit, r.dobor)      # K61: добор — (бар, цена) либо None
        if r.cel2 is not None:                                       # K56: выход в два приёма (`cel2.py`); сделка одна, записей две (вторая — продолжение)
            out.extend(c2.razbit(vh, ie, vh.o[ie] if pe is None else pe, x, s, hit, c2.uroven2(vh.o[f], cp, r.cel2), r.cel2.dolya, urovni))
            continue
        if hit is not None:
            ix, px = hit
        out.append((ie, vh.o[ie] if pe is None else pe, ix, px, s))
        if dbr is not None:                                          # K61: добавленная часть — продолжение сделки (седьмой элемент True, как у `cel2`)
            out.append((dbr[0], dbr[1], ix, px, s, r.dobor.dolya, True))
        if r.povtor is not None:                                     # K50: повторный вход — только после выхода по цели (`povtor.py`)
            out.extend(pv.povtory(vh, f, l, s, U, hit, e, r.povtor, urovni))
        if r.vtoroj_den is not None:
            kand.append((int(k), ie, s, U))
    if r.vtoroj_den is not None:                                     # K49: вход второго дня (`vtoroj_den.py`); tolko — сделки блока в ряд не входят
        vt = vd.vtorye(vh, d, dop, e, razgon, r, kand, out, urovni)
        out = vt if r.vtoroj_den == "tolko" else out + vt
    return vsg.s_vesom(vh, d, p, tab, dob.s_vesom(vh, d, p, vst.s_vesom(p, vps.s_vesom(vh, d, p, out))))      # K49, K51, K53, K57: размер по силе сигнала (`ves.po_sile`), по стороне (`ves.storony`), долей оборота (`dolya_oborota`) и σ бумаги (`ves.po_sigme`); null — тот же список


def urovni(vh, ie, x, s, U, W, sdvig_U=0):
    """(бар, цена) первого срабатывания в барах ie…x: остановка W — с бара ie+1 и раньше цели U (бар открылся за W — по открытию, иначе по W); цель U — с бара ie + sdvig_U
    (K38: у `otn_10` sdvig_U = 1 — с бара после бара входа; бар открылся не хуже U — по открытию, иначе по U); None — ни один не сработал. U, W = None — уровня нет."""
    for b in range(ie, x + 1):
        if W is not None and b > ie:
            if s * (vh.o[b] - W) <= 0:
                return b, vh.o[b]
            if vh.l[b] <= W if s > 0 else vh.h[b] >= W:
                return b, W
        if U is not None and b >= ie + sdvig_U and (vh.h[b] >= U if s > 0 else vh.l[b] <= U):
            return b, (vh.o[b] if s * (vh.o[b] - U) >= 0 else U)
    return None


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    r = p.razryv_otkr
    ind = ist.indeks(p.tf_vhoda, p.sessii, den) if r.otnositelno_indeksa or r.otn_10 else None         # K37, K38
    chislo = chislo_signalov(ist, p, div, den, ind) if r.maks_signalov is not None else None
    if r.maks_signalov_storony is not None:                          # K50: счёт по сторонам
        chislo = os_.chislo(signal, napravleniya, ist, p, div, den, ind)
    tab = vsg.tablica(ist, p, div, den) if p.ves is not None and p.ves.po_sigme is not None else None      # K57: σ всех бумаг состава по дням (`ves.po_sigme`)
    schet = lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz, ind, chislo, comm, tab)
    return (vd2.baru if vd2.nuzhen(p) else vn.baru)(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, schet)      # K56: вес по дню (`ves.na_den`, `ves.posle`) — счёт в три прохода (`ves_dnya.py`)
