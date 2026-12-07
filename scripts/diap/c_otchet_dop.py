"""Ц7а: дополнительные строки таблицы владельца (Д-019, правила круга 9, п. 3; ревизор Ц9к: Ч1, Ч4, Д2). Каждая строка ≤ 60 знаков.

Таблица «Устойчивость проверки» для четырёх столбцов (кр.8 и отбор, Ц12в): Шарп при ряде диссертации; без 24.02–31.03.2022; без лучшего
дня (дни исключены из ряда портфеля, шкала — по оставшимся дням и исходной длине окна L); по разбросу стратегии (справочно: то же среднее
избытка, std — по результату стратегии без начисленной ставки); без лучшего 1 % сделок. «Шарп проверки > 0 при PSR ≥ 0,95: k из m» и
медиана отношения Шарпа проверки к Шарпу разработки — по всем открытиям стратегии; «Просмотров проверки» (разборы, пересчёты с
дивидендами, соседи устойчивости); пометка открытий после просмотра проверки (номер > `POSLE_PROSMOTRA`). Дни открытий — сохранённые
`vorota/<№>/dni.parquet` и основной ряд ставки: данных проверки модуль не читает."""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_otchet_tab as TB  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402

POSLE_PROSMOTRA = OT.POSLE_PROSMOTRA  # # открытия с номером больше — после просмотра периода проверки (Д-019): не чистая проверка вне выборки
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


ZAG_POZDNIE = "откр. стр. ст.  Шарп р→п    дох.,%  прос.,%  мера,%"


def stroka_pozdnego(v, r):
    """Строка таблицы открытий после просмотра: номер открытия, строка реестра `v['nomer']`, стратегия, Шарп разработки (строка реестра `r`)
    → проверки, доходность, просадка и мера проверки, % (из строки vorota `v`); колонки — под `ZAG_POZDNIE`."""
    shr = OT._s(RE.chislo(r.get("R_sharpe_ew"))) if r else TIRE
    shp = f"{shr}→{OT._s(RE.chislo(v.get('V_sharpe_ew')))}"
    return OT._strok(f"{v['nomer_otkrytiya']:>5} {v['nomer']:>4} {v['strategiya']:<3}  {shp:<12}{OT._s(RE.chislo(v.get('V_dohodnost_pct')), 1):>6}  "
                     f"{OT._s(RE.chislo(v.get('V_prosadka_pct')), 1):>7}  {OT._s(100 * RE.chislo(v.get('V_mera')), 1):>6}")


def _pozdnie(reestr, vorota):
    """Таблица открытий после просмотра проверки (номер > `POSLE_PROSMOTRA`, Ц15а п. 3): строка на открытие, по номеру открытия; под ней —
    «все — отбор, не проверка вне выборки»; строки ≤ 60 знаков."""
    otkr = sorted((v for v in vorota if int(v.get("nomer_otkrytiya") or 0) > POSLE_PROSMOTRA), key=lambda v: int(v["nomer_otkrytiya"]))
    if not otkr:
        return []
    po_nomeru = {r["nomer"]: r for r in reestr}
    return ([OT._strok(f"После просмотра проверки (открытие > {POSLE_PROSMOTRA}):"), OT._strok(ZAG_POZDNIE)]
            + [stroka_pozdnego(v, po_nomeru.get(v["nomer"])) for v in otkr] + [OT._strok("все — отбор, не проверка вне выборки")])


def _prosmotry_proverki(razborov, peresch, ustoj_stroki):
    """«Просмотров проверки»: записей разборов (`prosmotry_proverki.csv`), пересчётов с дивидендами (`peresch.csv`), соседей устойчивости
    (`ustoj_prosmotry.csv`); нет данных — «—»."""
    n = lambda x: TIRE if x is None else str(x)  # noqa: E731
    return [OT._strok("Просмотров проверки:"), OT._strok(f"  записей разборов: {n(razborov)}"),
            OT._strok(f"  пересчётов с дивидендами: {n(None if peresch is None else len(peresch))}"),
            OT._strok(f"  соседей (устойчивость): {n(None if ustoj_stroki is None else len(ustoj_stroki))}")]


def stroki(reestr, vorota, dannye, pokaz, prosmotry_proverki=None, peresch=None, ustoj_stroki=None):
    """Строки таблицы владельца (Ц7а) под знаками разр. = пров.: PSR (k из m) и медиана по открытиям стратегии, просмотры проверки,
    пометка «после просмотра». Строки по лучшей паре — таблица `stroki_c10` (четыре столбца)."""
    kmr = {s: _psr_i_otnoshenie(reestr, vorota, s, dannye, pokaz) for s in S2}
    st = [OT._strok("Шарп пров. > 0 при PSR ≥ 0,95: " + "; ".join(f"{s} {kmr[s][0]} из {kmr[s][1]}" for s in S2)),
          _dve("Медиана Шарп пров. / Шарп разр.", kmr["S5"][2], kmr["S6"][2])]
    return st + _prosmotry_proverki(prosmotry_proverki, peresch, ustoj_stroki) + _pozdnie(reestr, vorota)


# ---------- круг 10 (ДОП3 раздел 6): новые строки для обеих пар (кр.8 и отбор) ----------

TIRE = OT.TIRE
PARAMETRY_VYHODA = ("vremya_vyhoda", "vyhod_okno")  # сдвиг выхода на бар: `parametr` строк `ustoj_prosmotry.csv` (с префиксом `vtoroe.` или без)


def chitat_sdelki_papki(papka):
    """Читатель сделок открытий для `tablica(chitat_sdelki=…)`: № открытия → таблица `vorota/<№>/sdelki.csv` (`vhod`, `vyhod` — даты) | None."""
    def chitat(nomer):
        put = Path(papka) / "vorota" / str(nomer) / "sdelki.csv"
        return pd.read_csv(put, parse_dates=["vhod", "vyhod"]) if put.exists() else None
    return chitat


def sdvig_vyhoda(ustoj_stroki, s, hash_bazy, pravilo=None):
    """(мин, макс) Шарпа V строк устойчивости базы `hash_bazy` со сдвигом времени выхода (`vremya_vyhoda`, `vtoroe.vremya_vyhoda`,
    `vyhod_okno`); `pravilo` — 'nochnoe' (без `vtoroe.`), 'vtoroe' (только `vtoroe.`), None — все; строк нет (или нет числа) — None."""
    def podhodit(u):
        p = u.get("parametr") or ""
        return p.split(".")[-1] in PARAMETRY_VYHODA and (pravilo is None or p.startswith("vtoroe.") == (pravilo == "vtoroe"))
    sh = [RE.chislo(u.get("V_sharpe_ew")) for u in (ustoj_stroki or []) if u.get("strategiya") == s and u.get("hash_bazy") == hash_bazy and podhodit(u)]
    sh = [x for x in sh if not math.isnan(x)]
    return (min(sh), max(sh)) if sh else None


def _bez_1pct(dni_stavka, sdelki, okno, dolya=ST.DOLYA_SDELOK):
    """(Шарп окна без лучшей доли сделок — `c_stress.bez_luchshih_sdelok`, 1 % по умолчанию, круг 11: `ST.DOLYA_SDELOK_5` — 5 %; снято
    сделок); нет дней или сделок — (NaN, None)."""
    if dni_stavka is None or sdelki is None:
        return math.nan, None
    dni, stavka = dni_stavka
    d1, k = ST.bez_luchshih_sdelok(dni, sdelki, okno, dolya)
    return PK.pokazateli(d1, stavka, okno, sorted(dni["ticker"].unique()))["sharpe_ew"], k


def _srez_2026(dni_stavka, dannye):
    """Срез ряда портфеля полного окна V по `OKNA["V26"]` (`c_pokazateli.srez_goda`: один способ, раздел 5); нет дней — None."""
    if dni_stavka is None:
        return None
    dni, stavka = dni_stavka
    return PK.srez_goda(PK.ryad_portfelya(dni, stavka, dannye.OKNA["V"], sorted(dni["ticker"].unique())), *dannye.OKNA["V26"])


def _ustojchivost(pary, dni, chitat_sdelki, okno):
    """Таблица «Устойчивость проверки» для `OT.KOL`: ряд диссертации, без 24.02–31.03.2022, без лучшего дня, по разбросу, без 1 % и без 5 %
    сделок (сохранённые `dni.parquet` и `sdelki.csv` открытия; у кр.8 — числа открытия, без дивидендов, как строка 1 %)."""
    kol, v, row = OT.KOL, {k: pary[k][1] for k in OT.KOL}, OT._tablica_strok
    sdelki = {k: chitat_sdelki(v[k]["nomer_otkrytiya"]) if chitat_sdelki and v[k] else None for k in kol}
    b1 = {k: _bez_1pct(dni[k], sdelki[k], okno) for k in kol}
    b5 = {k: _bez_1pct(dni[k], sdelki[k], okno, ST.DOLYA_SDELOK_5) for k in kol}
    ch = {k: chuvstvitelnost(dni[k][0], dni[k][1], okno, sorted(dni[k][0]["ticker"].unique())) if dni[k] else {} for k in kol}
    po = lambda nazv, kluch: row(nazv, [OT._s(ch[k].get(kluch, math.nan)) for k in kol])  # noqa: E731
    return [OT._strok("Устойчивость проверки (окно V, Шарп)"), row("показатель", OT.ZAG),
            row("Ряд диссертации", [OT._s(_chislo(v[k], "V_sharpe_ew_ryad_dissertacii")) for k in kol]),
            po("Без 24.02–31.03", "bez_perioda"), po("Без лучшего дня", "bez_dnya"), po("По разбросу", "po_razbrosu"),
            row("Шарп без 1% сд.", [OT._s(b1[k][0]) for k in kol]), row("Снято сделок", [OT.TIRE if b1[k][1] is None else str(b1[k][1]) for k in kol]),
            row("Шарп без 5% сд.", [OT._s(b5[k][0]) for k in kol]), row("Снято сд. (5%)", [OT.TIRE if b5[k][1] is None else str(b5[k][1]) for k in kol]),
            OT._strok("  по разбросу — справочно, в меру не входит")]


def _yanvar(dni, dannye):
    """Таблица «Январь–февраль 2026 (срез ряда, 05.01–03.02)» для `OT.KOL`; пометка «мало дней» под ней."""
    kol, row = OT.KOL, OT._tablica_strok
    jf = {k: _srez_2026(dni[k], dannye) for k in kol}
    st = [OT._strok("Январь–февраль 2026 (срез ряда, 05.01–03.02)"), row("показатель", OT.ZAG),
          row("Шарп", [OT._s(jf[k]["sharpe_ew"]) if jf[k] else OT.TIRE for k in kol]),
          row("Дох. за срез, %", [OT._s(jf[k]["dohodnost_pct"]) if jf[k] else OT.TIRE for k in kol]),
          row("Дней", [str(jf[k]["n_dnej"]) if jf[k] else OT.TIRE for k in kol])]
    malo = [z for k, z in zip(kol, OT.ZAG) if jf[k] and jf[k]["n_dnej"] < OT.MALO_DNEJ]
    return st + ([OT._strok(f"  мало дней (< {OT.MALO_DNEJ}): " + ", ".join(malo))] if malo else [])


def _diapazon(sd):
    return "не запускалось" if sd is None else f"{OT._s(sd[0])} … {OT._s(sd[1])}"


def _est_vtoroe(r, ustoj_stroki, s, h):
    """У варианта есть второе правило: в описании строки реестра `vtoroe` или среди соседей базы есть параметр `vtoroe.…`."""
    try:
        op = json.loads((r or {}).get("opisanie") or "{}")
    except ValueError:
        op = {}
    return bool(op.get("vtoroe")) or any(u.get("strategiya") == s and u.get("hash_bazy") == h and (u.get("parametr") or "").startswith("vtoroe.")
                                         for u in (ustoj_stroki or []))


def _baza_s_div(k, v, po_peresch, bd):
    """База сдвига у столбца кр.8, открытого без дивидендов (`OT.bez_dividendov`), при наличии строки `peresch.csv` пары: Шарп V этой строки
    (текстом) — соседи кр.8 считаются с дивидендами (ДОП4 раздел 8). Иначе (отбор, открыто с дивидендами, строки пересчёта нет) — None."""
    if k[1] != "kr8" or not v or bd is None or not OT.bez_dividendov(v, bd):
        return None
    p = po_peresch.get((v["strategiya"], v["hash"]))
    return None if p is None else OT._s(_chislo(p, "V_sharpe_ew"))


def _sdvig(pary, ustoj_stroki, peresch=None, bd=None):
    """Сдвиг выхода ± бар (мин … макс Шарпа V) рядом с базой (Шарп варианта). У варианта со вторым правилом — две строки: выход ночного
    правила и выход второго правила. Нет строк у кр.8 — причина словами (соседи считались только для пар отбора; прежний код). Круг 11
    (ДОП4 раздел 9): у кр.8, открытого без дивидендов, при наличии строк соседей и строки `peresch.csv` база — Шарп V пересчёта, подпись
    «база с див.», под блоком — пояснение «кр.8: база и соседи — с дивидендами (просмотр)»."""
    st, s_div, po_peresch = [OT._strok("Сдвиг выхода ± бар: мин … макс (Шарп V)")], False, TB.peresch_posl(peresch)
    for k, z in zip(OT.KOL, OT.ZAG):
        r, v = pary[k]
        if not v:
            st.append(OT._strok(f"  {z}: не запускалось"))
            continue
        s, h, baza = k[0], v["hash"], OT._s(_chislo(v, "V_sharpe_ew"))
        if k[1] == "kr8" and not any(u.get("strategiya") == s and u.get("hash_bazy") == h for u in (ustoj_stroki or [])):
            st += [OT._strok(f"  {z} (база {baza}): не считалось —"), OT._strok("    соседи считались только для пар отбора; прежний код")]
            continue
        bd_ = _baza_s_div(k, v, po_peresch, bd)
        nazv = f"{z} (база {baza})" if bd_ is None else f"{z} (база с див. {bd_})"
        s_div = s_div or bd_ is not None
        if _est_vtoroe(r, ustoj_stroki, s, h):
            st += [OT._strok(f"  {nazv}:"), OT._strok("    выход ночного правила: " + _diapazon(sdvig_vyhoda(ustoj_stroki, s, h, "nochnoe"))),
                   OT._strok("    выход второго правила: " + _diapazon(sdvig_vyhoda(ustoj_stroki, s, h, "vtoroe")))]
        else:
            st.append(OT._strok(f"  {nazv}: " + _diapazon(sdvig_vyhoda(ustoj_stroki, s, h))))
    return st + ([OT._strok("  кр.8: база и соседи — с дивидендами (просмотр)")] if s_div else [])


def stroki_c10(pary, dannye, chitat_dni, chitat_sdelki, ustoj_stroki, peresch=None, bd=None):
    """Строки для колонок `OT.KOL`: таблица устойчивости (ряд диссертации, без 24.02–31.03.2022, без лучшего дня, по разбросу, без лучшего
    1 % и 5 % сделок и число снятых); срез января–февраля 2026; сдвиг выхода ± бар; упрощение про дивиденд. Нет дней/сделок/строк — «—»
    (сдвиг — «не запускалось»). `peresch` — строки `peresch.csv`, `bd` — `OT.sha_bez_div(vorota)`: база сдвига кр.8 — по пересчёту с дивидендами
    (`_sdvig`); без них — как прежде."""
    kol, okno = OT.KOL, dannye.OKNA["V"]
    dni = {k: chitat_dni(pary[k][1]["nomer_otkrytiya"]) if chitat_dni and pary[k][1] else None for k in kol}
    return (_ustojchivost(pary, dni, chitat_sdelki, okno) + [""] + _yanvar(dni, dannye) + [""] + _sdvig(pary, ustoj_stroki, peresch, bd)
            + ["", OT._strok("Упрощение: дивиденд зачтён в день отсечки, после налога 13 %")])
