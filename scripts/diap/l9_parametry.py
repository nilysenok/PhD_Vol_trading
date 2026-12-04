"""L9: таблицы 3 и 3б (по бумагам). Смысл полей параметров — по исходному коду `scripts/diap/legacy_c22a4b3/` (легенда — в l9_legenda.py)."""
import re

from l9_format import Otkaz, fmt, md_table, stroka
from l9_glavnoe import konec, svod
from l9_legenda import legenda  # noqa: F401  (точка входа для l9_otchet)

_PER = {"monthly": "месячные", "weekly": "недельные"}
_TYP = {"classic": "классические", "fibonacci": "Фибоначчи"}
_TP = {"P": "цель — центральный уровень", "next_R": "цель — следующий уровень",
       "half_to_next": "цель — полпути до следующего уровня"}
_SL = {"next_level": "стоп — следующий уровень", "next_level_half": "стоп — полпути до следующего уровня"}
_BIAS = {"ON": "смещение по тренду", "OFF": "без смещения"}
_W = r"([^\s;,]+)"
_S5 = re.compile(rf"pivot {_W} {_W}, фильтры {_W}$")
_S6 = re.compile(rf"VWAP-окно {_W}, dev {_W}, bias {_W}, фильтры {_W}$")
_S5_2026 = re.compile(r"pivot — не подбирается в коде хвоста \d+$")
_S6_2026 = re.compile(rf"VWAP-окно {_W}, dev {_W}, bias и фильтры — не подбирается в коде хвоста \d+$")
_ATR = re.compile(rf"atr tp {_W} sl {_W}$")
_PIV = re.compile(rf"pivot tp {_W} sl {_W}$")
_VW = re.compile(rf"vwap sl_dev {_W}$")
_HOLD = re.compile(r"hold (\d+)$")
_GOD = re.compile(r"(\d{4}): (\d+) конф\.$")


def _zap(s):
    return s.replace(".", ",")


def _slovo(slovar, k):
    """Русское слово для кода поля; неизвестный код (в том числе «nan») — отказ, не заглушка."""
    if k not in slovar:
        raise Otkaz(f"параметры: неизвестное значение «{k}»")
    return slovar[k]


def _nabor(k):
    if not k.isdigit():
        raise Otkaz(f"параметры: набор фильтров «{k}»")
    return k


def _signal(s):
    if m := _S5.match(s):
        return f"уровни {_slovo(_PER, m[1])} {_slovo(_TYP, m[2])}, фильтры — набор {_nabor(m[3])}"
    if m := _S6.match(s):
        return (f"VWAP за {m[1]} дн., вход при отклонении {_zap(m[2])}σ, {_slovo(_BIAS, m[3])}, "
                f"фильтры — набор {_nabor(m[4])}")
    if _S5_2026.match(s):
        return "сигнал — по умолчанию кода 2026, не подбирался"
    if m := _S6_2026.match(s):
        return f"VWAP за {m[1]} дн., вход при отклонении {_zap(m[2])}σ, смещение и фильтры не подбирались (код 2026)"
    raise Otkaz(f"параметры: не разобран сигнал «{s}»")


def _vyhod(s):
    if m := _ATR.match(s):
        return f"цель {_zap(m[1])} ATR, стоп {_zap(m[2])} ATR"
    if m := _PIV.match(s):
        return f"{_slovo(_TP, m[1])}, {_slovo(_SL, m[2])}"
    if m := _VW.match(s):
        return f"цель — VWAP, стоп — {_zap(m[1])}σ от VWAP"
    raise Otkaz(f"параметры: не разобран выход «{s}»")


def _god(chast):
    """«2024: 10 конф.; сигнал; выход; hold 5» → (год, число конфигураций, текст без года)."""
    p = chast.split("; ")
    if len(p) != 4 or not (g := _GOD.match(p[0])) or not (h := _HOLD.match(p[3])):
        raise Otkaz(f"параметры: не разобрано «{chast}»")
    return g[1], g[2], f"{_signal(p[1])}; {_vyhod(p[2])}; не дольше {h[1]} дн."


def parametry_slovami(s, chislo, tolko_god=None):
    """Параметры по годам русскими словами; подряд идущие годы с одним набором сливаются; «10 конф.» не повторяется.
    `tolko_god` — только этот год (иначе «—»)."""
    gruppy = []
    for chast in s.split(" | "):
        god, k, t = _god(chast)
        if tolko_god is not None and god != tolko_god:
            continue
        if k != chislo:
            t += f" ({k} конф.)"
        if gruppy and gruppy[-1][2] == t:
            gruppy[-1][1] = god
        else:
            gruppy.append([god, god, t])
    if tolko_god is not None:
        return "<br>".join(t for _, _, t in gruppy) or "—"
    return "<br>".join(f"{a if a == b else a + '–' + b}: {t}" for a, b, t in gruppy)


def chislo_konfiguracij(dannye):
    """Число конфигураций ансамбля — одно на все строки (из записей «N конф.» в l6_po_tikeram)."""
    k = {m[1] for r in dannye["l6_po_tikeram"] for m in re.finditer(r"(\d+) конф\.", r["parametry_po_godam"])}
    if len(k) != 1:
        raise Otkaz(f"l6_po_tikeram: число конфигураций неоднозначно: {sorted(k)}")
    return k.pop()


def _chislo_ili_tire(v):
    return fmt(v, 3) if str(v).strip() else "—"


def stroka_bumagi(r):
    """Числа строки таблицы 3/3б; у бумаги без Шарпа — «—», пометка в столбце «Примечание», число не заменяется текстом."""
    return [r["strategiya"], r["bumaga"], _chislo_ili_tire(r["sharpe_torgovyj"]), _chislo_ili_tire(r["sharpe_stavka"]),
            _chislo_ili_tire(r["sharpe_stavka_ryad_dissertacii"]), fmt(r["dohodnost_god_pct"], 2, True), fmt(r["ekspoziciya_pct"], 2, True), fmt(r["prosadka_pct"], 2, True),
            fmt(r["sdelok_vhodov"], 0), fmt(r["sdelok_v_god"], 2), r["pometka"]]


def stroka_srednego(dannye, period, strat, chislo):
    """«Среднее по N бумагам»: доходность, экспозиция, сделок в год, просадка — из l6_svod (те же числа, что в таблице 1)."""
    s = {p: svod(dannye, period, strat, p)["vosproizvedeno"] for p in
         ("dohodnost_pct", "ekspoziciya_pct", "sdelok_v_god", "prosadka_pct")}
    return [strat, f"Среднее по {chislo} бумагам", "—", "—", "—", fmt(s["dohodnost_pct"], 2, True), fmt(s["ekspoziciya_pct"], 2, True),
            fmt(s["prosadka_pct"], 2, True), "—", fmt(s["sdelok_v_god"], 2), ""]


def poslednij_den(dannye, period):
    """Строка про входы в последний день периода — из строк `vhodov_v_poslednij_den` справочной таблицы."""
    sp = dannye["l6_spravochnye"]
    chasti, poyasn = [], ""
    for s in ("S5", "S6"):
        r = stroka(sp, tip="vhodov_v_poslednij_den", period=period, strategiya=s)
        imena = re.search(r"\)\s*;\s*(.+)$", r["primechanie"])
        skobka = re.search(r"\(([^)]*)\)", r["primechanie"])
        chasti.append(f"{s} — {fmt(r['chislo'], 0)}" + (f" ({imena[1]})" if imena else ""))
        if skobka and float(r["chislo"]) > 0:
            poyasn = f" Для такого входа {skobka[1]}."
    return f"Входов в последний день периода ({konec(dannye, period)}): " + ", ".join(chasti) + "." + poyasn


def po_bumagam(dannye, period, nomer, podpis, chislo, god_hvosta=None):
    """Таблица 3/3б: бумага × стратегия (все S5, затем все S6; в конце каждой — среднее по бумагам). В 3б параметры — только `god_hvosta`."""
    rows = [r for r in dannye["l6_po_tikeram"] if r["period"] == period]
    k = chislo_konfiguracij(dannye)
    out = [f"### Таблица {nomer}. {podpis}", ""]
    st = []
    for s in ("S5", "S6"):
        part = [r for r in rows if r["strategiya"] == s]
        if len(part) != chislo:
            raise Otkaz(f"l6_po_tikeram: {s}, период {period}: строк {len(part)}, нужно {chislo}")
        for r in part:
            st.append(stroka_bumagi(r) + [parametry_slovami(r["parametry_po_godam"], k, god_hvosta)])
        st.append(stroka_srednego(dannye, period, s, chislo) + [""])
    zag = ["Стратегия", "Бумага", "Торговый Шарп (без ставки)", "Шарп с учётом ставки (ключевая ставка)",
           "Шарп с учётом ставки (ряд диссертации)", "Доходность, % годовых", "Экспозиция",
           "Просадка", "Сделок за период (входов)", "Сделок в год", "Примечание"]
    zag.append(f"Параметры {god_hvosta} (первая из {k} конфигураций ансамбля)" if god_hvosta
               else f"Параметры по годам (первая из {k} конфигураций ансамбля)")
    out += md_table(zag, st)
    if god_hvosta:
        out += ["", "Параметры остальных лет периода — как в таблице 3."]
    return out + ["", poslednij_den(dannye, period), ""]
