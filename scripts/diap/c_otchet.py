"""Ц3: таблица владельца (стык 24): `tablica(reestr, vorota)` → текст, каждая строка ≤ 60 знаков, десятичная запятая, проценты.

Столбцы: «показатель» (16 знаков) и четыре по 11: S5 разр., S5 пров., S6 разр., S6 пров. «Пров.» — окно V лучшего ОТКРЫТОГО варианта
стратегии (правило `luchshij` карточки), «разр.» — окно R того же варианта; нет открытых — «разр.» берётся у лучшего по разработке из всех
попыток, «пров.» — «—». Номера показанных вариантов — отдельной строкой. Рядом вторая таблица для 2022–2025 (V25) и строка
«январь–февраль 2026» (V26, только смотреть). Числа берутся из строк реестра и `vorota.csv`; данных не читает.
DSR: разработка — N = разные хэши Ц + прежние попытки (62/74) + просмотры разработки своей стратегии, V — дисперсия дневных Шарпов строк Ц;
проверка — N = число открытий + просмотры устойчивости (рядом вторая строка при N всех попыток); N печатается строкой рядом (Ц7а).
Строки по лучшей паре без дней, ряд диссертации, PSR, просмотры проверки, круг 8 — `c_otchet_dop.py`."""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402

SHIRINA, W0, WC = 60, 16, 11
TIRE = "—"
POKAZ6 = (("Шарп", "sharpe_ew"), ("Доходность, %", "dohodnost_pct"), ("Просадка, %", "prosadka_pct"),
          ("Приб. дней, %", "dolya_pribylnyh_dnej_pct"), ("Экспозиция, %", "ekspoziciya_pct"), ("Сделок в год", "sdelok_vhodov_v_god"))
OTST = (("Отст. Шарп, %", "sharpe_ew"), ("Отст. дох., %", "dohodnost_pct"), ("Отст. просад, %", "prosadka_pct"),
        ("Отст. приб.дн, %", "dolya_pribylnyh_dnej_pct"))
MALO_DNEJ = 30
POSLE_PROSMOTRA = 8  # открытия с № > 8 — отбор (круг 9 и далее); 1–8 — круг 8, итог вне выборки (Д-021, п. 3)
KOL = (("S5", "kr8"), ("S6", "kr8"), ("S5", "otb"), ("S6", "otb"))
ZAG = ("S5 кр.8", "S6 кр.8", "S5 отб.", "S6 отб.")


class OtkazOtcheta(Exception):
    """Отчёт невозможен: последние строки реестра открытий отбора не пересчитаны текущим кодом (`c.py --otchet` → код 2)."""


def _s(x, znakov=2):
    """Число с десятичной запятой; NaN — тире; «-0,00» не бывает."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return TIRE
    t = f"{x:.{znakov}f}"
    if float(t) == 0:
        t = f"{0:.{znakov}f}"
    return t.replace(".", ",")


def _strok(t):
    if len(t) > SHIRINA:
        raise ValueError(f"строка таблицы длиннее {SHIRINA} знаков ({len(t)}): {t!r}")
    return t


def _tablica_strok(metka, yachejki):
    return _strok(metka.ljust(W0) + "".join(y.rjust(WC) for y in yachejki))


def _pok(r, okno):
    """Словарь показателей из строки реестра (окно R…) или vorota (V…): числа; нет строки — None."""
    if r is None:
        return None
    return {k: RE.chislo(r.get(f"{okno}_{k}")) for k in RE.POKAZ9}


def _L(okno):
    return ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / 365.25


def _den(pok, L):
    """Дневной Шарп из годового: `sharpe_ew / √(n/L)`; нет данных — NaN."""
    n = pok["n_dnej"] if pok else math.nan
    return pok["sharpe_ew"] / math.sqrt(n / L) if pok and n and n > 0 and not math.isnan(pok["sharpe_ew"]) else math.nan


def _unikalnye(stroki):
    """По строке на каждую пару (стратегия, хэш): последнее вхождение (самый свежий пересчёт, строки-повторы после смены кода), порядок
    — по первому появлению пары."""
    po_pare = {}
    for r in stroki:
        po_pare[(r["strategiya"], r["hash"])] = r
    return list(po_pare.values())


def vybor(reestr, vorota, s):
    """(строка реестра лучшего варианта s, строка vorota или None): лучший открытый; нет открытых — лучший ДОПУЩЕННЫЙ по разработке
    (двойники наследуют допуск). Правило лучшего — константа `PR.PRAVILO_LUCHSHEGO`: наименьшая `R_mera`, при равенстве — больший
    `R_sharpe_ew`, меньший номер; поле `luchshij` карточек не читается."""
    po_nomeru = {r["nomer"]: r for r in reestr}
    otkr = {v["nomer"]: v for v in vorota if v["strategiya"] == s and v["nomer"] in po_nomeru}
    lo = PR.luchshij([po_nomeru[n] for n in otkr])
    if lo is not None:
        return lo, otkr[lo["nomer"]]
    return PR.luchshij([r for r in _unikalnye(reestr) if r["strategiya"] == s and r.get("dopushchen") == "1"]), None


def luchshij_po_proverke(vorota, s):
    """Строка vorota с наименьшей `V_mera` среди открытий s (равенство — больший `V_sharpe_ew`, меньший номер); нет — None. Выбор
    ЗАДНИМ ЧИСЛОМ — по самой проверке, в отбор не идёт."""
    vozm = [v for v in vorota if v["strategiya"] == s and not math.isnan(RE.chislo(v.get("V_mera")))]
    if not vozm:
        return None
    return min(vozm, key=lambda v: (RE.chislo(v["V_mera"]), -RE.chislo(v.get("V_sharpe_ew")) if not math.isnan(RE.chislo(v.get("V_sharpe_ew")))
                                    else math.inf, int(v["nomer"])))


def chislo_razr(reestr, s, dannye, prosmotry=None):
    """N DSR разработки (Ц7а, Д-018 п. 7): разные хэши Ц + прежние попытки + просмотры разработки этой стратегии (`prosmotry_*_<S>.csv`;
    `prosmotry_proverki.csv` и `ustoj_prosmotry.csv` сюда не входят). `prosmotry` None — без просмотров."""
    return RE.popytki(reestr, s) + dannye.PREZHNIE_POPYTKI[s] + (prosmotry or {}).get(s, 0)


def otkrytye_s(reestr, vorota, s):
    """Открытые варианты стратегии (строки vorota; по паре одна, последняя; только с номером в реестре)."""
    po_nomeru = {r["nomer"]: r for r in reestr}
    return _unikalnye([v2 for v2 in vorota if v2["strategiya"] == s and v2["nomer"] in po_nomeru])


def chislo_prov(reestr, vorota, s, ustoj=None):
    """N DSR проверки (Ц7а): все открытия стратегии + просмотры устойчивости стратегии (строки `ustoj_prosmotry.csv`; `ustoj` None — нет)."""
    return len(otkrytye_s(reestr, vorota, s)) + (ustoj or {}).get(s, 0)


def dsr_okna(okno, reestr, vorota, s, stroka, dannye, pokaz, dop=0, n=None):
    """Единственное определение DSR (Ц15а п. 5; им пользуются отчёт и пакет лучшего варианта) → (DSR, N).
    `okno` 'R': `stroka` — строка реестра; N = хэши + прежние попытки + `dop` (просмотры разработки стратегии); разброс — дневные Шарпы
    всех строк реестра стратегии (одна на хэш); меньше двух строк или NaN — DSR NaN.
    `okno` 'V': `stroka` — строка vorota; N = открытия стратегии + `dop` (просмотры устойчивости); разброс — дневные Шарпы ОТКРЫТИЙ (не
    соседей); одно открытие: при N = 1 разброс 0, иначе DSR NaN. `n` — явный N (таблица при N всех попыток). `stroka` None — NaN."""
    if okno == "R":
        sd = [_den(_pok(x, "R"), _L(dannye.OKNA["R"])) for x in _unikalnye(reestr) if x["strategiya"] == s]
        N = chislo_razr(reestr, s, dannye, {s: dop}) if n is None else n
        disp = statistics.variance(sd) if len(sd) > 1 and not any(math.isnan(x) for x in sd) else math.nan
    else:
        sd = [_den(_pok(x, "V"), _L(dannye.OKNA["V"])) for x in otkrytye_s(reestr, vorota, s)]
        N = chislo_prov(reestr, vorota, s, {s: dop}) if n is None else n
        disp = statistics.variance(sd) if len(sd) > 1 and not any(math.isnan(x) for x in sd) else (0.0 if N == 1 else math.nan)
    if stroka is None or math.isnan(disp):
        return math.nan, N
    p = _pok(stroka, okno)
    return pokaz.dsr(_den(p, _L(dannye.OKNA[okno])), p["n_dnej"], RE.chislo(stroka.get(f"{okno}_skos")), RE.chislo(stroka.get(f"{okno}_kurtosis")),
                     N, disp), N


def _dsr_razr(reestr, s, r, dannye, pokaz, prosmotry=None):
    return dsr_okna("R", reestr, [], s, r, dannye, pokaz, (prosmotry or {}).get(s, 0))[0]


def _dsr_prov(reestr, vorota, s, v, dannye, pokaz, n_popytok=None):
    """DSR проверки в таблице; `n_popytok` None — N = число открытий стратегии (прежнее правило)."""
    return dsr_okna("V", reestr, vorota, s, v, dannye, pokaz, n=n_popytok)[0]


def _blok(seti, pokaz):
    """Строки таблицы для набора {(s, 'kr8'|'otb'): pok}; столбцы `KOL` (ДОП3 раздел 6): S5 кр.8, S6 кр.8, S5 отб., S6 отб."""
    kol = KOL
    ok = {k: bool(seti[k]) and not math.isnan(seti[k]["sharpe_ew"]) for k in kol}
    otst = {k: pokaz.otstavaniya(k[0], seti[k]) if ok[k] else None for k in kol}
    mera = {k: pokaz.mera(k[0], seti[k]) if ok[k] else None for k in kol}
    st = [_tablica_strok("показатель", ZAG)]
    for nazv, k in POKAZ6:
        st.append(_tablica_strok(nazv, [_s(seti[c][k]) if seti[c] else TIRE for c in kol]))
    for nazv, k in OTST:
        st.append(_tablica_strok(nazv, [_s(100 * otst[c][k], 1) if otst[c] else TIRE for c in kol]))
    st.append(_tablica_strok("Мера, %", [_s(100 * mera[c], 1) if mera[c] is not None else TIRE for c in kol]))
    return st, mera


def _para(seti, t, pokaz):
    """(мера пары, планка) пары t ('kr8'|'otb'); нет одной из стратегий — (None, None)."""
    a, b = seti[("S5", t)], seti[("S6", t)]
    if not a or not b or math.isnan(a["sharpe_ew"]) or math.isnan(b["sharpe_ew"]):
        return None, None
    return pokaz.mera_pary(a, b), pokaz.planka(a, b)


def _nomer_otk(v):
    return int(v.get("nomer_otkrytiya") or 0)


def vybor_otbora(reestr, vorota, s):
    """(последняя строка реестра пары, строка vorota) — лучшая по правилу среди открытий с № > `POSLE_PROSMOTRA` (отбор, раздел 6 ДОП3);
    `R_mera` — из ПОСЛЕДНЕЙ строки реестра пары (стратегия, хэш). Нет таких открытий — (None, None)."""
    posl = {(r["strategiya"], r["hash"]): r for r in reestr}
    otkr = {v["hash"]: v for v in vorota if v["strategiya"] == s and _nomer_otk(v) > POSLE_PROSMOTRA and (s, v["hash"]) in posl}
    lo = PR.luchshij([posl[(s, h)] for h in otkr])
    return (lo, otkr[lo["hash"]]) if lo is not None else (None, None)


def nepereschitannye(reestr, vorota, sha):
    """Открытия отбора (№ > `POSLE_PROSMOTRA`), у которых последняя строка реестра пары не с текущим `sha_koda` (нет строки — тоже)."""
    posl = {(r["strategiya"], r["hash"]): r for r in reestr}
    return [f"{v['strategiya']} №{v['nomer_otkrytiya']}" for v in vorota
            if _nomer_otk(v) > POSLE_PROSMOTRA and posl.get((v["strategiya"], v["hash"]), {}).get("sha_koda") != sha]


def _pary(reestr, vorota):
    """{(s, 'kr8'|'otb'): (строка реестра, строка vorota)}: кр.8 — лучший среди открытий 1–8 по строкам, под которыми открыто (нет открытий —
    лучший допущенный по разработке, vorota None); отбор — `vybor_otbora`."""
    v8 = [v for v in vorota if _nomer_otk(v) <= POSLE_PROSMOTRA]
    return {**{(s, "kr8"): vybor(reestr, v8, s) for s in ("S5", "S6")}, **{(s, "otb"): vybor_otbora(reestr, vorota, s) for s in ("S5", "S6")}}


def _m(x):
    return TIRE if x is None else _s(100 * x, 1)


def _yachejka_nomer(r):
    return f"№{r['nomer']}" if r else TIRE


def _stroka_reestra(para, okno):
    """Строка, чей номер печатается в «№ варианта»: окна проверки — строка реестра, под которой вариант ОТКРЫТ (`nomer` строки vorota);
    окно R — она же, а без открытия — строка пары. Знак «№» — только у строки реестра (номер открытия печатается словом)."""
    return para[1] if para[1] else (para[0] if okno == "R" else None)


def _tablica_okna(pary, okno, pokaz):
    """(строки таблицы окна 'R' | 'V' | 'V25' для четырёх колонок, {пара: (мера, планка)}); после заголовка — строка № вариантов.
    Для 'R' `pary[k][0]` — строка, чьи числа показаны (последняя строка пары: у открытого прежним кодом — его повтор новым)."""
    seti = {k: _pok(pary[k][0] if okno == "R" else pary[k][1], okno) for k in KOL}
    st, _ = _blok(seti, pokaz)
    st.insert(1, _tablica_strok("№ варианта", [_yachejka_nomer(_stroka_reestra(pary[k], okno)) for k in KOL]))
    return st, {t: _para(seti, t, pokaz) for t in ("kr8", "otb")}


def _pary_stroki(para):
    (mk, pk), (mo, po) = para["kr8"], para["otb"]
    return [_strok(f"Мера пары, %: кр.8 {_m(mk)}; отб. {_m(mo)}"), _strok(f"Планка: кр.8 {_p(pk)}; отб. {_p(po)}")]


POSLEDNEE_BEZ_DIV = 16  # дивиденды введены в круге 10 (Д-021): открытия 1–16 — без дивидендов, первое с ними — 17-е


def sha_bez_div(vorota):
    """Множество `sha_koda` открытий 1–`POSLEDNEE_BEZ_DIV` в `vorota` (не текущий `sha_koda`: правка отчёта его меняет)."""
    return {v.get("sha_koda") for v in vorota if _nomer_otk(v) <= POSLEDNEE_BEZ_DIV}


def bez_dividendov(stroka_otkrytiya, bd):
    """Открытие сделано без дивидендов тогда и только тогда, когда его `sha_koda` — из множества `bd` (`sha_bez_div`)."""
    return stroka_otkrytiya.get("sha_koda") in bd


def _bez_div(pary, bd):
    """Числа проверки, открытые кодом без дивидендов (`bez_dividendov`), помечаются «без див.» (раздел 6 ДОП3)."""
    kol = [z for k, z in zip(KOL, ZAG) if pary[k][1] and bez_dividendov(pary[k][1], bd)]
    return [_strok("Открыто прежним кодом (без див.):"), _strok("  " + ", ".join(kol))] if kol else []


NET_UMOLCHANIJ = "Умолчания: файла umolchaniya.md нет"
ZAG_UMOLCHANIJ = "Умолчания, принятые без владельца"


def _perenos(tekst):
    """Строка → строки ≤ `SHIRINA` знаков, перенос по словам; продолжение — отступ в два пробела; слово длиннее `SHIRINA − 2` — `OtkazOtcheta`."""
    out, tek = [], ""
    for slovo in tekst.split():
        if len(slovo) > SHIRINA - 2:
            raise OtkazOtcheta(f"отчёт невозможен: слово в umolchaniya.md длиннее {SHIRINA - 2} знаков ({len(slovo)}): {slovo[:20]}…")
        probnaya = f"{tek} {slovo}" if tek else slovo
        if len(probnaya) <= SHIRINA:
            tek = probnaya
        else:
            out.append(tek)
            tek = "  " + slovo
    return out + ([tek] if tek else [])


def stroki_umolchanij(tekst):
    """Раздел «Умолчания, принятые без владельца» (ДОП5 раздел 7): строки с `#` и пустые пропускаются, остальные — `_perenos`. `tekst` None
    или без строк — одна строка «Умолчания: файла umolchaniya.md нет» (раздел не пропадает молча)."""
    stroki = [s for s in (tekst or "").splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if not stroki:
        return [_strok(NET_UMOLCHANIJ)]
    return [_strok(ZAG_UMOLCHANIJ)] + [x for s in stroki for x in _perenos(s)]


ZAG_POYASNENIJ = "Пояснения"


def stroki_poyasnenij(tekst):
    """Раздел «Пояснения» (Ц21а): строки с `#` и пустые пропускаются, остальные — `_perenos`, как в разделе умолчаний. `tekst` None или без
    строк — пустой список (раздел не печатается вовсе, без заглушки)."""
    stroki = [s for s in (tekst or "").splitlines() if s.strip() and not s.lstrip().startswith("#")]
    return [_strok(ZAG_POYASNENIJ)] + [x for s in stroki for x in _perenos(s)] if stroki else []


def tablica(reestr, vorota, dannye=None, pokaz=None, prosmotry=None, ustoj=None, prosmotry_proverki=None, chitat_dni=None,
            peresch=None, ustoj_stroki=None, chitat_sdelki=None, umolchaniya=None, poyasneniya=None):
    """Текст таблицы владельца (ДОП3 раздел 6). `reestr`, `vorota` — списки словарей `c_reestr.chitat`, `chitat_csv`; `prosmotry` — число
    просмотров вне реестра (None — «—»); `ustoj` — {S5, S6}: число строк `ustoj_prosmotry.csv` (N DSR проверки), `ustoj_stroki` — сами
    строки (сдвиг выхода); `prosmotry_proverki` — число строк `prosmotry_proverki.csv`; `chitat_dni(№ открытия)` → (дни, ряд ставки) | None,
    `chitat_sdelki(№)` → таблица сделок | None; `peresch` — строки `peresch.csv` (таблица В). Колонки: пара круга 8 (открытия 1–8) и пара
    отбора (открытия ≥ 9, последние строки реестра); открытия отбора с непересчитанной строкой — `OtkazOtcheta`. Строка > 60 знаков —
    ValueError."""
    if dannye is None:
        import c_dannye as dannye
    if pokaz is None:
        import c_pokazateli as pokaz
    sha = dannye.sha_koda()
    plohie = nepereschitannye(reestr, vorota, sha)
    if plohie:
        raise OtkazOtcheta("отчёт невозможен: последняя строка реестра открытия отбора не с текущим sha_koda (пересчёт `--run` не сделан): "
                           + ", ".join(plohie))
    import c_otchet_dop as DOP  # поздний импорт: модули используют форматтеры этого
    import c_otchet_tab as TB
    pary = _pary(reestr, vorota)
    pary_r = TB.posledniye(reestr, pary)
    po_peresch = TB.peresch_posl(peresch)
    bd = sha_bez_div(vorota)
    pyas = stroki_poyasnenij(poyasneniya)  # Ц21а: после легенды, до таблицы владельца
    ot = TB.legenda() + TB.legenda_c11() + ([""] + pyas if pyas else []) + ["", _strok("Таблица владельца: проверка 2022 – 03.02.2026")]
    stV, paraV = _tablica_okna(pary, "V", pokaz)
    ot += stV + [TB.razmer_stroka(pary), TB.otkrytie_stroka(pary)] + _pary_stroki(paraV) + _bez_div(pary, bd) + TB.para_div(pary, po_peresch, bd, pokaz)
    ot += _svodka(reestr, vorota, pary, pary_r, dannye, pokaz, prosmotry, ustoj,
                  {"prosmotry_proverki": prosmotry_proverki, "peresch": peresch, "ustoj_stroki": ustoj_stroki})
    ot += ["", _strok("Разработка 2015–2021")] + _tablica_okna(pary_r, "R", pokaz)[0] + TB.povtory(pary, pary_r, reestr, pokaz, bd)
    ot += ["", _strok("Круг 8: как открыто / с дивидендами")] + TB.tablica_div(pary, "kr8", po_peresch, bd, pokaz)
    if TB.est_peresch(pary, "otb", po_peresch, bd):
        ot += ["", _strok("Отбор: как открыто / с дивидендами")] + TB.tablica_div(pary, "otb", po_peresch, bd, pokaz)
    st25, para25 = _tablica_okna(pary, "V25", pokaz)
    ot += ["", _strok("Проверка 2022–2025 (рядом)")] + st25 + _pary_stroki(para25)
    ot += [""] + DOP.stroki_c10(pary, dannye, chitat_dni, chitat_sdelki, ustoj_stroki, peresch=peresch, bd=bd)  # база сдвига кр.8 — peresch.csv
    ot += [""] + stroki_umolchanij(umolchaniya)
    return "\n".join(ot) + "\n"


def _p(x):
    return TIRE if x is None else str(x)


def _zadnim_chislom(vorota):
    """Три строки: лучшая по проверке (задним числом, мера V) по стратегиям — среди ВСЕХ открытий; в отбор не идёт."""
    yach = []
    for s in ("S5", "S6"):
        v = luchshij_po_proverke(vorota, s)
        yach.append(f"{s} {TIRE}" if v is None else f"{s} №{v['nomer']} мера V {_s(100 * RE.chislo(v['V_mera']), 1)}")
    chisla = {s: sum(1 for v in vorota if v["strategiya"] == s) for s in ("S5", "S6")}
    return [_strok("Лучшая по проверке (выбрана задним числом):"), _strok("  " + "; ".join(yach)),
            _strok(f"  среди всех {len(vorota)} открытий (S5 {chisla['S5']}, S6 {chisla['S6']})")]


def _svodka(reestr, vorota, pary, pary_r, dannye, pokaz, prosmotry=None, ustoj=None, dop=None):
    """Строки под таблицей: попытки (одна формула) и открытия, просмотры вне реестра, лучшая по проверке задним числом, таблица DSR для
    четырёх столбцов, знаки; `dop` — `prosmotry_proverki`, `peresch`, `ustoj_stroki` для строк `c_otchet_dop`."""
    import c_otchet_tab as TB
    st = TB.popytki_stroki(reestr, prosmotry, dannye)
    otk = {s: len({v["hash"] for v in vorota if v["strategiya"] == s}) for s in ("S5", "S6")}
    st.append(_strok(f"Открытий: S5 {otk['S5']}, S6 {otk['S6']}"))
    st += _zadnim_chislom(vorota)
    st += TB.dsr_tablica(reestr, vorota, pary, pary_r, dannye, pokaz, prosmotry, ustoj)
    po_nomeru = {r["nomer"]: r for r in reestr}
    for s in ("S5", "S6"):
        znaki = [(RE.chislo(po_nomeru[v["nomer"]]["R_sharpe_ew"]), RE.chislo(v["V_sharpe_ew"])) for v in _unikalnye(
            [x for x in vorota if x["strategiya"] == s and x["nomer"] in po_nomeru])]
        k, m = pokaz.dolya_sovpavshih_znakov(znaki)
        st.append(_strok(f"Знак разр.=пров. {s}: {k} из {m}" if m else f"Знак разр.=пров. {s}: {TIRE}"))
    if dop is not None:
        import c_otchet_dop as DOP  # поздний импорт: модуль использует форматтеры этого
        st += DOP.stroki(reestr, vorota, dannye, pokaz, **dop)
    return st
