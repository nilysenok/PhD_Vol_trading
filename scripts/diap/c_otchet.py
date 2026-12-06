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


def _blok(seti, okno_nazv, pokaz):
    """Строки таблицы для набора {(s, 'razr'|'prov'): pok}; порядок столбцов S5 разр., S5 пров., S6 разр., S6 пров."""
    kol = [(s, t) for s in ("S5", "S6") for t in ("razr", "prov")]
    otst = {k: pokaz.otstavaniya(k[0], seti[k]) if seti[k] and not math.isnan(seti[k]["sharpe_ew"]) else None for k in kol}
    mera = {k: pokaz.mera(k[0], seti[k]) if seti[k] and not math.isnan(seti[k]["sharpe_ew"]) else None for k in kol}
    st = [_tablica_strok("показатель", ["S5 разр.", f"S5 {okno_nazv}", "S6 разр.", f"S6 {okno_nazv}"])]
    for nazv, k in POKAZ6:
        st.append(_tablica_strok(nazv, [_s(seti[c][k]) if seti[c] else TIRE for c in kol]))
    for nazv, k in OTST:
        st.append(_tablica_strok(nazv, [_s(100 * otst[c][k], 1) if otst[c] else TIRE for c in kol]))
    st.append(_tablica_strok("Мера, %", [_s(100 * mera[c], 1) if mera[c] is not None else TIRE for c in kol]))
    return st, mera


def _para(seti, t, pokaz):
    """(мера пары, планка) окна t ('razr'|'prov'); нет одной из стратегий — (None, None)."""
    a, b = seti[("S5", t)], seti[("S6", t)]
    if not a or not b or math.isnan(a["sharpe_ew"]) or math.isnan(b["sharpe_ew"]):
        return None, None
    return pokaz.mera_pary(a, b), pokaz.planka(a, b)


def _m(x):
    return TIRE if x is None else _s(100 * x, 1)


def _yachejka_nomer(r):
    return f"№{r['nomer']}" if r else TIRE


def tablica(reestr, vorota, dannye=None, pokaz=None, prosmotry=None, ustoj=None, prosmotry_proverki=None, chitat_dni=None):
    """Текст таблицы владельца (стык 24). `reestr`, `vorota` — списки словарей `c_reestr.chitat`, `chitat_csv`; `prosmotry` — число
    просмотров вне реестра `c_reestr.chitat_prosmotry` (None — «—»; в N DSR разработки идут только просмотры своей стратегии); `ustoj` —
    {S5, S6}: строки `ustoj_prosmotry.csv` (в N DSR проверки); `prosmotry_proverki` — число строк `prosmotry_proverki.csv`; `chitat_dni(№
    открытия)` → (дни, ряд ставки) | None — для строк без дней и без периода (`c_otchet_dop`). Правило лучшего — константа (`vybor`).
    Любая строка длиннее 60 знаков — ValueError."""
    if dannye is None:
        import c_dannye as dannye
    if pokaz is None:
        import c_pokazateli as pokaz
    vyb = {s: vybor(reestr, vorota, s) for s in ("S5", "S6")}
    ot = [_strok("Таблица владельца (проценты, годовая шкала — календарная)")]
    rez = {}
    for okno_nazv, okno in (("пров.", "V"), ("пр.25", "V25")):
        seti = {(s, "razr"): _pok(vyb[s][0], "R") for s in ("S5", "S6")}
        seti.update({(s, "prov"): _pok(vyb[s][1], okno) for s in ("S5", "S6")})
        st, _ = _blok(seti, okno_nazv, pokaz)
        if okno == "V":
            st.insert(1, _tablica_strok("№ варианта", [_yachejka_nomer(vyb[s][0] if t == "razr" or vyb[s][1] else None)
                                                      for s in ("S5", "S6") for t in ("razr", "prov")]))
        rez[okno] = (st, {t: _para(seti, t, pokaz) for t in ("razr", "prov")})
    ot += rez["V"][0]
    ot += _svodka(reestr, vorota, vyb, rez["V"][1], dannye, pokaz, prosmotry, ustoj,
                  {"chitat_dni": chitat_dni, "prosmotry_proverki": prosmotry_proverki})
    ot += ["", _strok("Проверка 2022–2025 (рядом)")] + rez["V25"][0] + [_strok(f"Мера пары, %: пров. {_m(rez['V25'][1]['prov'][0])}"),
                                                                       _strok(f"Планка: пров. {_p(rez['V25'][1]['prov'][1])}")]
    ot += ["", _strok("Январь–февраль 2026 (только смотреть)")] + _yanvar(vyb)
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


def _svodka(reestr, vorota, vyb, para, dannye, pokaz, prosmotry=None, ustoj=None, dop=None):
    """Строки под таблицей: мера пары, планка, число попыток и открытий, просмотры, лучшая по проверке задним числом, DSR, знаки; `dop` —
    словарь `prosmotry_proverki`, `chitat_dni` для строк `c_otchet_dop` (Ц7а)."""
    (mr, pr), (mp, pp) = para["razr"], para["prov"]
    st = [_strok(f"Мера пары, %: разр. {_m(mr)}; пров. {_m(mp)}"), _strok(f"Планка: разр. {_p(pr)}; пров. {_p(pp)}")]
    pop = {s: RE.popytki(reestr, s) for s in ("S5", "S6")}
    for s in ("S5", "S6"):
        pre = dannye.PREZHNIE_POPYTKI[s]
        st.append(_strok(f"Попыток {s}: {pop[s]} + {pre} прежних = {pop[s] + pre}"))
    st += _prosmotry(prosmotry, pop, dannye)
    otk = {s: len({v["hash"] for v in vorota if v["strategiya"] == s}) for s in ("S5", "S6")}
    st.append(_strok(f"Открытий: S5 {otk['S5']}, S6 {otk['S6']}"))
    st += _zadnim_chislom(vorota)
    st += _dsr_stroki(reestr, vorota, vyb, dannye, pokaz, prosmotry, ustoj)
    po_nomeru = {r["nomer"]: r for r in reestr}
    for s in ("S5", "S6"):
        pary = [(RE.chislo(po_nomeru[v["nomer"]]["R_sharpe_ew"]), RE.chislo(v["V_sharpe_ew"])) for v in _unikalnye(
            [x for x in vorota if x["strategiya"] == s and x["nomer"] in po_nomeru])]
        k, m = pokaz.dolya_sovpavshih_znakov(pary)
        st.append(_strok(f"Знак разр.=пров. {s}: {k} из {m}" if m else f"Знак разр.=пров. {s}: {TIRE}"))
    if dop is not None:
        import c_otchet_dop as DOP  # поздний импорт: модуль использует форматтеры этого
        st += DOP.stroki(reestr, vorota, vyb, dannye, pokaz, **dop)
    return st


def _yanvar(vyb):
    st = []
    for s in ("S5", "S6"):
        v = vyb[s][1]
        p = _pok(v, "V26")
        if p is None:
            st.append(_strok(f"{s}: {TIRE}"))
            continue
        malo = "; мало дней" if not p["n_dnej"] >= MALO_DNEJ else ""
        st.append(_strok(f"{s}: Шарп {_s(p['sharpe_ew'])}; дох. {_s(p['dohodnost_pct'])} %{malo}"))
    return st
