"""Ц12в: части таблицы владельца (правка по разбору Ц12а, `krugi/c10_razbor_otcheta.md`): шапка-легенда; пересчёт с дивидендами из
`cel/peresch.csv` (хэш там записан как `<хэш>@<sha8>`, ключ поиска — часть до «@»); таблицы «как открыто / с дивидендами» для пар кр.8 и
отбора, мера пары с дивидендами; повтор варианта новым кодом; одна формула попыток; таблица DSR для четырёх столбцов. Данных не читает.
Каждая строка ≤ 60 знаков (`c_otchet._strok`)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_reestr as RE  # noqa: E402

S2 = ("S5", "S6")
TIRE = OT.TIRE
LEGENDA = ("кр.8 — итог вне выборки (открытия 1–8)",
           "отб. — отбор после просмотра проверки (открытия с 9)",
           "Отст. — отставание от цели, %; Мера — наибольшее отставание",
           "Планка: 0 — Шарп обеих > 0; 1 — > 0,5; 2 — > 1,0;",
           "  3–5 — отставание ≤ 20/10/5 %; 6 — все не хуже цели",
           "DSR — вероятность, что Шарп не случаен при N попыток",
           "PSR — то же при одной попытке (N = 1)",
           "Янв.–фев. 2026 — срез дневного ряда проверки, 05.01–03.02")


def legenda():
    """Шапка-легенда (8 строк): что значат кр.8, отб., Отст., Мера, планка, DSR, PSR и срез января–февраля 2026."""
    return [OT._strok(x) for x in LEGENDA]


LEGENDA_C11 = ("Просадка — средняя из просадок 17 бумаг",
               "Шарп зависит от размера позиции: свободные деньги",
               "  получают ставку; размер выбран по мере на разработке",
               "Без 5 % сд.: убраны 5 % сделок с лучшим результатом")


def legenda_c11():
    """Добавка к шапке (Ц15а п. 4): что такое просадка, откуда зависимость Шарпа от размера позиции, что значит «без 5 % сд.»."""
    return [OT._strok(x) for x in LEGENDA_C11]


def razmer_stroka(pary):
    """«Размер позиции: …» под главной таблицей: `razmer` описания (JSON в `opisanie` строки реестра) для четырёх столбцов `OT.KOL`;
    столбец без открытия, строка без описания или описание без `razmer` (у настоящих строк реестра он есть всегда) — «—»."""
    def razmer(k):
        r, v = pary[k]
        op = json.loads(r["opisanie"]) if v is not None and r is not None and r.get("opisanie") else {}
        return OT._s(op["razmer"]) if op.get("razmer") is not None else TIRE
    return OT._strok("Размер позиции: " + "; ".join(razmer(k) for k in OT.KOL))


def otkrytie_stroka(pary):
    """«Открытие №: …» — номера открытий (не строк реестра) в порядке столбцов `OT.KOL`."""
    return OT._strok("Открытие №: " + ", ".join(str(v["nomer_otkrytiya"]) if v else TIRE for v in (pary[k][1] for k in OT.KOL)))


def posledniye(reestr, pary):
    """Пары с ПОСЛЕДНЕЙ строкой реестра того же хэша на месте строки открытия: у варианта, открытого прежним кодом, это его повтор новым
    кодом (числа с дивидендами); нет строки пары — как есть."""
    posl = {(r["strategiya"], r["hash"]): r for r in reestr}
    return {k: ((posl.get((k[0], p[0]["hash"])) or p[0]) if p[0] else None, p[1]) for k, p in pary.items()}


def povtory(pary, pary_r, reestr, pokaz, bd=None):
    """Под таблицей разработки: «Повтор новым кодом: стр. N» и прежние числа открытой строки («S5 кр.8 прежним кодом: Шарп …; мера …»)
    для столбцов, где последняя строка пары — другая строка и другого кода, чем строка открытия."""
    po_nomeru = {r["nomer"]: r for r in reestr}
    nov, star = [], []
    for k, z in zip(OT.KOL, OT.ZAG):
        v, posl = pary[k][1], pary_r[k][0]
        old = po_nomeru.get(v["nomer"]) if v else None
        if v is not None and bd is not None and not OT.bez_dividendov(v, bd):
            continue  # открыто кодом с дивидендами: «прежнего кода» у него нет
        if old is None or posl is None or old["nomer"] == posl["nomer"] or old.get("sha_koda") == posl.get("sha_koda"):
            continue
        p = OT._pok(old, "R")
        nov.append(f"{z} {posl['nomer']}")
        star.append(OT._strok(f"{z} прежним кодом: Шарп {OT._s(p['sharpe_ew'])}; мера {OT._m(pokaz.mera(k[0], p))}"))
    return ([OT._strok("Повтор новым кодом: стр. реестра"), OT._strok("  " + "; ".join(nov))] + star) if nov else []


# ---------- пересчёт с дивидендами ----------

def peresch_posl(peresch):
    """{(стратегия, хэш открытия): последняя строка `peresch.csv`}; хэш в файле — `<хэш>@<sha8>`, ключ — часть до «@»."""
    return {(p["strategiya"], p["hash"].split("@")[0]): p for p in (peresch or [])}


def sha8(p):
    """Код пересчёта: часть хэша после «@» (нет — первые 8 знаков `sha_koda` строки)."""
    return p["hash"].split("@")[1] if "@" in p["hash"] else (p.get("sha_koda") or "")[:8]


def s_div(para, bd, po_peresch):
    """(показатели V с дивидендами | None, строка peresch | None): открытие с дивидендами (`bez_dividendov` ложно; `bd` — множество
    `sha_koda` открытий 1–16) — его числа; без дивидендов — пересчёт (если есть)."""
    v = para[1]
    if v is None:
        return None, None
    if not OT.bez_dividendov(v, bd):
        return OT._pok(v, "V"), None
    p = po_peresch.get((v["strategiya"], v["hash"]))
    return (OT._pok(p, "V"), p) if p else (None, None)


def est_peresch(pary, t, po_peresch, bd):
    """Есть ли у пары `t` вариант, открытый прежним кодом и пересчитанный (тогда нужна таблица «как открыто / с дивидендами»)."""
    return any(s_div(pary[(s, t)], bd, po_peresch)[1] is not None for s in S2)


def tablica_div(pary, t, po_peresch, bd, pokaz):
    """Таблица «как открыто / с дивидендами» пары `t`: окно V из `vorota.csv` и с дивидендами; под ней — «пересчёт кодом <sha8>»
    всегда, когда в таблице есть числа из `peresch.csv` (код движка пересчёта; проверка заново не читалась)."""
    kol = [(s, i) for s in S2 for i in (0, 1)]
    seti, kody = {}, set()
    for s, i in kol:
        pok, p = (OT._pok(pary[(s, t)][1], "V"), None) if i == 0 else s_div(pary[(s, t)], bd, po_peresch)
        seti[(s, i)] = pok
        if p is not None:
            kody.add(sha8(p))
    st = [OT._tablica_strok("показатель", ["S5 откр.", "S5 с див.", "S6 откр.", "S6 с див."])]
    for nazv, k in OT.POKAZ6:
        st.append(OT._tablica_strok(nazv, [OT._s(seti[c][k]) if seti[c] else TIRE for c in kol]))
    mera = [OT._s(100 * pokaz.mera(c[0], seti[c]), 1) if seti[c] and not math.isnan(seti[c]["sharpe_ew"]) else TIRE for c in kol]
    st.append(OT._tablica_strok("Мера, %", mera))
    return st + [OT._strok(f"пересчёт кодом {x}") for x in sorted(kody)]


def para_div(pary, po_peresch, bd, pokaz):
    """Строки «Мера пары отбора с дивидендами», то же для кр.8 и планка: у каждого варианта — число с дивидендами (открытый новым кодом —
    его открытие, прежним — пересчёт); нет числа у одного из двух — «—»."""
    itog = {}
    for t in ("kr8", "otb"):
        a, b = (s_div(pary[(s, t)], bd, po_peresch)[0] for s in S2)
        ok = a and b and not math.isnan(a["sharpe_ew"]) and not math.isnan(b["sharpe_ew"])
        itog[t] = (pokaz.mera_pary(a, b), pokaz.planka(a, b)) if ok else (None, None)
    return [OT._strok(f"Мера пары кр.8 с дивидендами, %: {OT._m(itog['kr8'][0])}"),
            OT._strok(f"Мера пары отбора с дивидендами, %: {OT._m(itog['otb'][0])}"),
            OT._strok(f"Планка с дивидендами: кр.8 {OT._p(itog['kr8'][1])}; отб. {OT._p(itog['otb'][1])}")]


# ---------- попытки и DSR ----------

def popytki_stroki(reestr, prosmotry, dannye):
    """Просмотры вне реестра и ОДНА формула попыток: варианты этапа «Ц» в реестре (разные хэши) + до этапа «Ц» + просмотры разработки."""
    st = [OT._strok(f"Просмотров вне реестра: {TIRE}")] if prosmotry is None else [OT._strok(
        f"Просмотров вне реестра: S5 {prosmotry.get('S5', 0)}, S6 {prosmotry.get('S6', 0)} (всего {prosmotry.get('S5', 0) + prosmotry.get('S6', 0)})")]
    st.append(OT._strok("Попыток (варианты этапа «Ц» в реестре, без повторов):"))
    for s in S2:
        a, b, c = RE.popytki(reestr, s), dannye.PREZHNIE_POPYTKI[s], (prosmotry or {}).get(s, 0)
        chasti = f"этап «Ц» {a}; до этапа «Ц» {b}" + (f"; просмотры {c}" if prosmotry is not None else "")
        st.append(OT._strok(f"  {s}: {chasti} = {a + b + c}"))
    return st


def dsr_tablica(reestr, vorota, pary, pary_r, dannye, pokaz, prosmotry, ustoj):
    """Таблица DSR для столбцов `OT.KOL`: разработка при N = попытки; проверка при N = открытия + просмотры устойчивости; проверка при
    N = попытки + открытия. Строка пары разработки — последняя строка реестра (числа, показанные в таблице разработки)."""
    kol = OT.KOL
    nr = {s: OT.chislo_razr(reestr, s, dannye, prosmotry) for s in S2}
    nu = {s: OT.chislo_prov(reestr, vorota, s, ustoj) for s in S2}
    nv = {s: nr[s] + len(OT.otkrytye_s(reestr, vorota, s)) for s in S2}
    d1 = [OT._dsr_razr(reestr, k[0], pary_r[k][0], dannye, pokaz, prosmotry) for k in kol]
    d2 = [OT._dsr_prov(reestr, vorota, k[0], pary[k][1], dannye, pokaz, nu[k[0]]) for k in kol]
    d3 = [OT._dsr_prov(reestr, vorota, k[0], pary[k][1], dannye, pokaz, nv[k[0]]) for k in kol]
    row, f = OT._tablica_strok, lambda xs: [OT._s(x) for x in xs]  # noqa: E731
    return [OT._strok("DSR при N попыток (разр. — разработка, пров. — проверка)"), row("показатель", OT.ZAG), row("DSR разр.", f(d1)),
            row("DSR пров. N откр", f(d2)), row("DSR пров. N всех", f(d3)),
            row("N разр.=попыток", [str(nr[k[0]]) for k in kol]), row("N откр.+соседи", [str(nu[k[0]]) for k in kol]),
            row("N попыт.+откр.", [str(nv[k[0]]) for k in kol])]
