"""Ц7а: дополнительные строки таблицы владельца (Д-019, правила круга 9, п. 3; ревизор Ц9к: Ч1, Ч4, Д2). Каждая строка ≤ 60 знаков.

По лучшей паре (лучший ОТКРЫТЫЙ вариант стратегии): Шарп проверки при ряде диссертации; без 24.02–31.03.2022; без лучшего дня (дни
исключены из ряда портфеля, шкала — по оставшимся дням и исходной длине окна L); по разбросу стратегии (справочно: то же среднее избытка,
std — по результату стратегии без начисленной ставки); «Шарп проверки > 0 при PSR ≥ 0,95: k из m» и медиана отношения Шарпа проверки к
Шарпу разработки — по всем открытиям стратегии; «Просмотров проверки: N»; пометка открытий после просмотра проверки (номер >
`POSLE_PROSMOTRA`); блок «Круг 8 (до просмотра проверки)» — лучшая пара среди открытий 1–`POSLE_PROSMOTRA`. Дни открытий — сохранённые
`vorota/<№>/dni.parquet` и основной ряд ставки: данных проверки модуль не читает."""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402

POSLE_PROSMOTRA = 8  # открытия с номером больше — после просмотра периода проверки (Д-019): не чистая проверка вне выборки
PERIOD_BEZ = (pd.Timestamp("2022-02-24"), pd.Timestamp("2022-03-31"))
POROG_PSR = 0.95
S2 = ("S5", "S6")


def sharpe_bez_dnej(ryad, L, dni=(), po_razbrosu=False):
    """Шарп по формуле печати для ряда портфеля `ryad` (`c_pokazateli.ryad_portfelya`) без дней `dni`: mean(excess)·√(n'/L)/std(…, ddof=1),
    n' — оставшиеся дни, L — исходная длина окна в годах. std — по `total` (как в печати) либо по `r` (`po_razbrosu`: без начисленной ставки)."""
    r = ryad.drop(index=pd.DatetimeIndex(list(dni)), errors="ignore")
    if len(r) < 2:
        return math.nan
    return PK._sharpe(r["excess"].to_numpy(), r["r" if po_razbrosu else "total"].to_numpy(), math.sqrt(len(r) / L))


def chuvstvitelnost(dni, stavka, okno, bumagi):
    """{bez_perioda, bez_dnya, po_razbrosu, luchshij_den}: Шарп окна при исключении 24.02–31.03.2022, лучшего дня (наибольший `r`),
    Шарп по разбросу стратегии; `luchshij_den` — исключённая дата."""
    ryad = PK.ryad_portfelya(dni, stavka, okno, bumagi)
    L = ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / PK.GODOV_DNEJ
    period = ryad.index[(ryad.index >= PERIOD_BEZ[0]) & (ryad.index <= PERIOD_BEZ[1])]
    luchshij = ryad["r"].idxmax() if len(ryad) else None
    return {"bez_perioda": sharpe_bez_dnej(ryad, L, period), "bez_dnya": sharpe_bez_dnej(ryad, L, [] if luchshij is None else [luchshij]),
            "po_razbrosu": sharpe_bez_dnej(ryad, L, po_razbrosu=True), "luchshij_den": luchshij}


def chitat_dni_papki(papka, dannye=None, puti=None):
    """Читатель дней открытий для `tablica(chitat_dni=…)`: № открытия → (дни из `vorota/<№>/dni.parquet`, основной ряд ставки) | None."""
    kesh = {}

    def chitat(nomer):
        put = Path(papka) / "vorota" / str(nomer) / "dni.parquet"
        if not put.exists():
            return None
        if "stavka" not in kesh:
            if dannye is None:
                import c_dannye as dannye_
            else:
                dannye_ = dannye
            kesh["stavka"] = dannye_.stavka("proverka", "osnovnoj", puti=puti)
        return pd.read_parquet(put), kesh["stavka"]
    return chitat


def _dve(nazv, a, b, znakov=2):
    return OT._strok(f"{nazv}: S5 {OT._s(a, znakov)}; S6 {OT._s(b, znakov)}")


def _chislo(v, kolonka):
    return RE.chislo(v.get(kolonka)) if v else math.nan


def _chuvstv_pary(vyb, chitat_dni, dannye):
    """{S5|S6: chuvstvitelnost | None} для лучшего открытого варианта; нет открытия, дней или ряда ставки — None."""
    itog = {}
    for s in S2:
        v = vyb[s][1]
        dani = chitat_dni(v["nomer_otkrytiya"]) if v and chitat_dni else None
        itog[s] = chuvstvitelnost(dani[0], dani[1], dannye.OKNA["V"], sorted(dani[0]["ticker"].unique())) if dani else None
    return itog


def _psr_i_otnoshenie(reestr, vorota, s, dannye, pokaz):
    """(k, m, медиана V/R): k из m открытий стратегии с Шарпом V > 0 и PSR против нуля ≥ 0,95 (формула `dsr` при N = 1); медиана отношения
    Шарпа V к Шарпу R по открытиям с Шарпом R > 0 (иначе NaN)."""
    po_nomeru, L = {r["nomer"]: r for r in reestr}, OT._L(dannye.OKNA["V"])
    otkr, k, otn = OT.otkrytye_s(reestr, vorota, s), 0, []
    for v in otkr:
        p = OT._pok(v, "V")
        sd = OT._den(p, L)
        psr = pokaz.dsr(sd, p["n_dnej"], RE.chislo(v.get("V_skos")), RE.chislo(v.get("V_kurtosis")), 1, 0.0) if not math.isnan(sd) else math.nan
        k += int(p["sharpe_ew"] > 0 and not math.isnan(psr) and psr >= POROG_PSR)
        r_sh = RE.chislo(po_nomeru[v["nomer"]].get("R_sharpe_ew"))
        if r_sh > 0 and not math.isnan(p["sharpe_ew"]):
            otn.append(p["sharpe_ew"] / r_sh)
    return k, len(otkr), (statistics.median(otn) if otn else math.nan)


def _pozdnie(vorota):
    """Строки с пометкой «после просмотра проверки»: открытия с номером больше `POSLE_PROSMOTRA`, строки ≤ 60 знаков."""
    nomera = [f"№{v['nomer_otkrytiya']} {v['strategiya']}" for v in vorota if int(v.get("nomer_otkrytiya") or 0) > POSLE_PROSMOTRA]
    if not nomera:
        return []
    st, tek = [OT._strok(f"После просмотра проверки (открытие > {POSLE_PROSMOTRA}):")], "  "
    for x in nomera:
        if len(tek) + len(x) + 2 > OT.SHIRINA:
            st.append(tek.rstrip(", "))
            tek = "  "
        tek += x + ", "
    return st + [tek.rstrip(", ")]


def _krug8(reestr, vorota, dannye, pokaz):
    """Блок «Круг 8 (до просмотра проверки)»: лучшая пара среди открытий 1–`POSLE_PROSMOTRA` (правило — константа `vybor`)."""
    v8 = [v for v in vorota if int(v.get("nomer_otkrytiya") or 0) <= POSLE_PROSMOTRA]
    vyb = {s: OT.vybor(reestr, v8, s) for s in S2}
    pv = {s: OT._pok(vyb[s][1], "V") for s in S2}
    nom = [f"{s} {OT._yachejka_nomer(vyb[s][0] if vyb[s][1] else None)}" for s in S2]
    mera = pokaz.mera_pary(pv["S5"], pv["S6"]) if pv["S5"] and pv["S6"] else None
    plank = pokaz.planka(pv["S5"], pv["S6"]) if pv["S5"] and pv["S6"] else None
    return [OT._strok(f"Круг 8 (до просмотра проверки; открытия 1–{POSLE_PROSMOTRA}):"), OT._strok("  Варианты: " + "; ".join(nom)),
            _dve("  Шарп пров.", pv["S5"]["sharpe_ew"] if pv["S5"] else math.nan, pv["S6"]["sharpe_ew"] if pv["S6"] else math.nan),
            OT._strok(f"  Мера пары, %: пров. {OT._m(mera)}; планка {OT._p(plank)}")]


def stroki(reestr, vorota, vyb, dannye, pokaz, chitat_dni=None, prosmotry_proverki=None):
    """Строки таблицы владельца (Ц7а) под знаками разр. = пров.; `vyb` — результат `c_otchet.vybor` по S5, S6."""
    ch = _chuvstv_pary(vyb, chitat_dni, dannye)
    po = lambda k: [ch[s][k] if ch[s] else math.nan for s in S2]  # noqa: E731
    st = [_dve("Шарп пров. при ряде диссертации", *[_chislo(vyb[s][1], "V_sharpe_ew_ryad_dissertacii") for s in S2]),
          _dve("Шарп пров. без 24.02–31.03.2022", *po("bez_perioda")), _dve("Шарп пров. без лучшего дня", *po("bez_dnya")),
          _dve("Шарп пров. по разбросу стратегии", *po("po_razbrosu")), OT._strok("  (по разбросу — справочно, в меру не входит)")]
    kmr = {s: _psr_i_otnoshenie(reestr, vorota, s, dannye, pokaz) for s in S2}
    st.append(OT._strok("Шарп пров. > 0 при PSR ≥ 0,95: " + "; ".join(f"{s} {kmr[s][0]} из {kmr[s][1]}" for s in S2)))
    st.append(_dve("Медиана Шарп пров. / Шарп разр.", kmr["S5"][2], kmr["S6"][2]))
    st.append(OT._strok(f"Просмотров проверки: {OT.TIRE if prosmotry_proverki is None else prosmotry_proverki}"))
    return st + _pozdnie(vorota) + _krug8(reestr, vorota, dannye, pokaz)
