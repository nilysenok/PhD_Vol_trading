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


def _dsr_razr(reestr, s, r, dannye, pokaz, prosmotry=None):
    if r is None:
        return math.nan
    sd = [_den(_pok(x, "R"), _L(dannye.OKNA["R"])) for x in _unikalnye(reestr) if x["strategiya"] == s]
    if len(sd) < 2 or any(math.isnan(x) for x in sd):
        return math.nan
    p = _pok(r, "R")
    return pokaz.dsr(_den(p, _L(dannye.OKNA["R"])), p["n_dnej"], RE.chislo(r.get("R_skos")), RE.chislo(r.get("R_kurtosis")),
                     chislo_razr(reestr, s, dannye, prosmotry), statistics.variance(sd))


def otkrytye_s(reestr, vorota, s):
    """Открытые варианты стратегии (строки vorota; по паре одна, последняя; только с номером в реестре)."""
    po_nomeru = {r["nomer"]: r for r in reestr}
    return _unikalnye([v2 for v2 in vorota if v2["strategiya"] == s and v2["nomer"] in po_nomeru])


def chislo_prov(reestr, vorota, s, ustoj=None):
    """N DSR проверки (Ц7а): все открытия стратегии + просмотры устойчивости стратегии (строки `ustoj_prosmotry.csv`; `ustoj` None — нет)."""
    return len(otkrytye_s(reestr, vorota, s)) + (ustoj or {}).get(s, 0)


def _dsr_prov(reestr, vorota, s, v, dannye, pokaz, n_popytok=None):
    """DSR проверки; `n_popytok` None — N = число открытий стратегии (прежнее правило). Дисперсия — дневные Шарпы открытий; при N > 1 и
    одном открытии дисперсия не определена — NaN."""
    if v is None:
        return math.nan
    L = _L(dannye.OKNA["V"])
    otkr = otkrytye_s(reestr, vorota, s)
    sd = [_den(_pok(x, "V"), L) for x in otkr]
    n = len(otkr) if n_popytok is None else n_popytok
    disp = statistics.variance(sd) if len(sd) > 1 and not any(math.isnan(x) for x in sd) else (0.0 if n == 1 else math.nan)
    p = _pok(v, "V")
    return pokaz.dsr(_den(p, L), p["n_dnej"], RE.chislo(v.get("V_skos")), RE.chislo(v.get("V_kurtosis")), n, disp)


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


def _tablica_v(pary, peresch, pokaz):
    """Таблица В «Круг 8: как открыто / с дивидендами»: окно V пары кр.8 из `vorota.csv` и из `peresch.csv` (последняя строка той же пары)."""
    po_pare = {(p["strategiya"], p["hash"]): p for p in (peresch or [])}
    kol = [(s, t) for s in ("S5", "S6") for t in (0, 1)]
    seti = {}
    for s, t in kol:
        v = pary[(s, "kr8")][1]
        seti[(s, t)] = _pok(v if t == 0 else (po_pare.get((s, v["hash"])) if v else None), "V")
    st = [_tablica_strok("показатель", ["S5 откр.", "S5 с див.", "S6 откр.", "S6 с див."])]
    for nazv, k in POKAZ6:
        st.append(_tablica_strok(nazv, [_s(seti[c][k]) if seti[c] else TIRE for c in kol]))
    mera = [_s(100 * pokaz.mera(c[0], seti[c]), 1) if seti[c] and not math.isnan(seti[c]["sharpe_ew"]) else TIRE for c in kol]
    return st + [_tablica_strok("Мера, %", mera)]


def _m(x):
    return TIRE if x is None else _s(100 * x, 1)


def _yachejka_nomer(r):
    return f"№{r['nomer']}" if r else TIRE


def _tablica_okna(pary, okno, pokaz):
    """(строки таблицы окна 'R' | 'V' | 'V25' для четырёх колонок, {пара: (мера, планка)}); после заголовка — строка № вариантов."""
    seti = {k: _pok(pary[k][0] if okno == "R" else pary[k][1], okno) for k in KOL}
    st, _ = _blok(seti, pokaz)
    nomera = [pary[k][0] if (okno == "R" or pary[k][1]) else None for k in KOL]
    st.insert(1, _tablica_strok("№ варианта", [_yachejka_nomer(r) for r in nomera]))
    return st, {t: _para(seti, t, pokaz) for t in ("kr8", "otb")}


def _pary_stroki(para):
    (mk, pk), (mo, po) = para["kr8"], para["otb"]
    return [_strok(f"Мера пары, %: кр.8 {_m(mk)}; отб. {_m(mo)}"), _strok(f"Планка: кр.8 {_p(pk)}; отб. {_p(po)}")]


def _bez_div(pary, sha):
    """Числа проверки, открытые прежним кодом (`sha_koda` строки vorota ≠ текущему), помечаются «без див.» (раздел 6 ДОП3)."""
    kol = [z for k, z in zip(KOL, ZAG) if pary[k][1] and pary[k][1].get("sha_koda") != sha]
    return [_strok("Открыто прежним кодом (без див.):"), _strok("  " + ", ".join(kol))] if kol else []


def tablica(reestr, vorota, dannye=None, pokaz=None, prosmotry=None, ustoj=None, prosmotry_proverki=None, chitat_dni=None,
            peresch=None, ustoj_stroki=None, chitat_sdelki=None):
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
    pary = _pary(reestr, vorota)
    vyb = {s: pary[(s, "kr8")] for s in ("S5", "S6")}
    ot = [_strok("Таблица владельца: проверка 2022 – 03.02.2026")]
    stV, paraV = _tablica_okna(pary, "V", pokaz)
    ot += stV + _pary_stroki(paraV) + _bez_div(pary, sha)
    ot += _svodka(reestr, vorota, vyb, paraV, dannye, pokaz, prosmotry, ustoj,
                  {"chitat_dni": chitat_dni, "prosmotry_proverki": prosmotry_proverki}, pary)
    ot += ["", _strok("Разработка 2015–2021")] + _tablica_okna(pary, "R", pokaz)[0]
    ot += ["", _strok("Круг 8: как открыто / с дивидендами")] + _tablica_v(pary, peresch, pokaz)
    st25, para25 = _tablica_okna(pary, "V25", pokaz)
    ot += ["", _strok("Проверка 2022–2025 (рядом)")] + st25 + _pary_stroki(para25)
    import c_otchet_dop as DOP  # поздний импорт: модуль использует форматтеры этого
    ot += [""] + DOP.stroki_c10(pary, dannye, chitat_dni, chitat_sdelki, ustoj_stroki)
    return "\n".join(ot) + "\n"


def _p(x):
    return TIRE if x is None else str(x)


def _zadnim_chislom(vorota):
    """Две строки: лучшая по проверке (задним числом, мера V) по стратегиям; в отбор не идёт."""
    yach = []
    for s in ("S5", "S6"):
        v = luchshij_po_proverke(vorota, s)
        yach.append(f"{s} {TIRE}" if v is None else f"{s} №{v['nomer']} мера V {_s(100 * RE.chislo(v['V_mera']), 1)}")
    return [_strok("Лучшая по проверке (выбрана задним числом):"), _strok("  " + "; ".join(yach))]


def _prosmotry(prosmotry, pop, dannye):
    """Строки: просмотры вне реестра и попытки всего (разные хэши Ц + прежние + просмотры); нет данных о просмотрах — «—»."""
    if prosmotry is None:
        return [_strok(f"Просмотров вне реестра: {TIRE}")]
    vsego = sum(prosmotry.values())
    vse = {s: pop[s] + dannye.PREZHNIE_POPYTKI[s] + prosmotry.get(s, 0) for s in ("S5", "S6")}
    return [_strok(f"Просмотров вне реестра: S5 {prosmotry.get('S5', 0)}, S6 {prosmotry.get('S6', 0)} (всего {vsego})"),
            _strok(f"Попыток всего с просмотрами: S5 {vse['S5']}, S6 {vse['S6']}")]


def _dsr_stroki(reestr, vorota, vyb, dannye, pokaz, prosmotry, ustoj):
    """Строки DSR (Ц7а): разработка при N = попытки + прежние + просмотры; проверка при N = открытия + просмотры устойчивости; рядом —
    проверка при N всех попыток (N разработки + открытия). N печатается отдельной строкой рядом с каждым DSR."""
    S = ("S5", "S6")
    nr, npv = {s: chislo_razr(reestr, s, dannye, prosmotry) for s in S}, {s: chislo_prov(reestr, vorota, s, ustoj) for s in S}
    nv = {s: nr[s] + len(otkrytye_s(reestr, vorota, s)) for s in S}
    dr = {s: _dsr_razr(reestr, s, vyb[s][0], dannye, pokaz, prosmotry) for s in S}
    dp = {s: _dsr_prov(reestr, vorota, s, vyb[s][1], dannye, pokaz, npv[s]) for s in S}
    dv = {s: _dsr_prov(reestr, vorota, s, vyb[s][1], dannye, pokaz, nv[s]) for s in S}
    return [_strok(f"DSR разр.: S5 {_s(dr['S5'])}; S6 {_s(dr['S6'])}"), _strok(f"N DSR разр.: S5 {nr['S5']}; S6 {nr['S6']}"),
            _strok(f"DSR пров.: S5 {_s(dp['S5'])}; S6 {_s(dp['S6'])}"), _strok(f"N DSR пров.: S5 {npv['S5']}; S6 {npv['S6']}"),
            _strok(f"DSR пров. при N всех попыток: S5 {_s(dv['S5'])}; S6 {_s(dv['S6'])}"),
            _strok(f"N всех попыток: S5 {nv['S5']}; S6 {nv['S6']}")]


def _svodka(reestr, vorota, vyb, para, dannye, pokaz, prosmotry=None, ustoj=None, dop=None, pary=None):
    """Строки под таблицей: число попыток и открытий, просмотры, лучшая по проверке задним числом, DSR (пара кр.8, рядом — отбора), знаки;
    `dop` — словарь `prosmotry_proverki`, `chitat_dni` для строк `c_otchet_dop` (Ц7а); `vyb` — пара кр.8 по стратегиям."""
    st = []
    pop = {s: RE.popytki(reestr, s) for s in ("S5", "S6")}
    for s in ("S5", "S6"):
        pre = dannye.PREZHNIE_POPYTKI[s]
        st.append(_strok(f"Попыток {s}: {pop[s]} + {pre} прежних = {pop[s] + pre}"))
    st += _prosmotry(prosmotry, pop, dannye)
    otk = {s: len({v["hash"] for v in vorota if v["strategiya"] == s}) for s in ("S5", "S6")}
    st.append(_strok(f"Открытий: S5 {otk['S5']}, S6 {otk['S6']}"))
    st += _zadnim_chislom(vorota)
    st += _dsr_stroki(reestr, vorota, vyb, dannye, pokaz, prosmotry, ustoj)
    if pary is not None:  # пара отбора: DSR проверки при N всех попыток (разработка + открытия)
        dO = {s: _dsr_prov(reestr, vorota, s, pary[(s, "otb")][1], dannye, pokaz,
                           chislo_razr(reestr, s, dannye, prosmotry) + len(otkrytye_s(reestr, vorota, s))) for s in ("S5", "S6")}
        st.append(_strok(f"DSR пров. отб. при N всех: S5 {_s(dO['S5'])}; S6 {_s(dO['S6'])}"))
    po_nomeru = {r["nomer"]: r for r in reestr}
    for s in ("S5", "S6"):
        znaki = [(RE.chislo(po_nomeru[v["nomer"]]["R_sharpe_ew"]), RE.chislo(v["V_sharpe_ew"])) for v in _unikalnye(
            [x for x in vorota if x["strategiya"] == s and x["nomer"] in po_nomeru])]
        k, m = pokaz.dolya_sovpavshih_znakov(znaki)
        st.append(_strok(f"Знак разр.=пров. {s}: {k} из {m}" if m else f"Знак разр.=пров. {s}: {TIRE}"))
    if dop is not None:
        import c_otchet_dop as DOP  # поздний импорт: модуль использует форматтеры этого
        st += DOP.stroki(reestr, vorota, vyb, dannye, pokaz, **dop)
    return st
