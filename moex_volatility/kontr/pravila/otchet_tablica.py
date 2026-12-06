"""K19: текстовые таблицы отчёта круга (`otchet.py`). Каждая строка моноширинного блока не шире 60 знаков (`SHIRINA`).

Блок варианта (K20) — шесть показателей S1 и S2 на разработке, в основном периоде 2022–03.02.2026 («осн.») и в 2022–2025 («22-25») рядом, восемь
отставаний, мера, планка у обоих; рядом — без дивидендов, следующий бар; январь–февраль 2026 отдельной строкой (без меры и планки, «не для выбора»),
(г) половины, (д) сдвиги. Все числа берутся из строк csv (`KRUG_*.csv`, `VOROTA_<id>.csv` и их двойников), ничего не считается заново.
"""
import math

import pandas as pd

SHIRINA = 60
POKAZATELI = (("sharpe_izbytochnyj", "Шарп", 2), ("dohodnost_pct", "Доходность, %", 2), ("prosadka_pct", "Просадка, %", 2),
              ("pribylnyh_pct", "Прибыльных дней, %", 1), ("ekspoziciya_pct", "Экспозиция, %", 2), ("sdelok_v_god", "Сделок в год", 2))
OTSTAVANIYA = (("sharpe", "Отст. Шарп, %"), ("dohodnost", "Отст. доходн., %"), ("prosadka", "Отст. просадка, %"), ("pribylnyh", "Отст. прибыльн., %"))
PROPUSK = "—"


def chislo(x, znakov=2, shirina=7):
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return PROPUSK.rjust(shirina)
    return f"{float(x):{shirina}.{znakov}f}"


def _znach(stroka, kolonka):
    return None if stroka is None else stroka.get(kolonka)


def _ryad(imya, yachejki, nazvanie_shirina=19):
    return imya[:nazvanie_shirina].ljust(nazvanie_shirina) + "".join(yachejki)


LEGENDA = "разраб.=2015-2021; осн.=2022-03.02.2026; 22-25=2022-2025"
NET_SREZA = "2022-2025: нет среза (открыт до К-022)"


def blok_pokazatelej(razr, vor):
    """Строки таблицы: показатели и отставания S1 и S2 на разработке, основном периоде и 2022–2025 (K20).
    razr — строка csv разработки; vor = (строка основного периода, строка 2022–2025); любая может быть None — «—»."""
    osn, p25 = vor
    stroki = []
    for s in ("S1", "S2"):
        stroki.append(_ryad(f"{s}", [x.rjust(8) for x in ("разраб.", "осн.", "22-25")]))
        for k, nazvanie, d in POKAZATELI:
            stroki.append(_ryad(nazvanie, [chislo(_znach(st, f"{s}_{k}"), d, 8) for st in (razr, osn, p25)]))
        for k, nazvanie in OTSTAVANIYA:
            stroki.append(_ryad(nazvanie, [chislo(_znach(st, f"otst_{s}_{k}"), 1, 8) for st in (razr, osn, p25)]))
    return stroki


def blok_mery(razr, vor):
    osn, p25 = vor
    stroki = [_ryad("выборка", [x.rjust(9) for x in ("разраб.", "осн.", "22-25")])]
    stroki.append(_ryad("мера, %", [chislo(_znach(st, "mera"), 1, 9) for st in (razr, osn, p25)]))
    stroki.append(_ryad("планка", [_planka(_znach(st, "planka")).rjust(9) for st in (razr, osn, p25)]))
    return stroki


def blok_2026(st):
    """Январь–февраль 2026 отдельной строкой: шесть показателей S1 и S2 и числа без пересчёта в год; по ней ничего не выбирается (нет меры и планки)."""
    zag = "янв.–фев. 2026 (не для выбора)"
    if st is None:
        return [zag + ": нет среза"]
    stroki = [zag, _ryad("показатель", [x.rjust(9) for x in ("S1", "S2")])]
    for k, nazvanie, d in POKAZATELI:
        stroki.append(_ryad(nazvanie, [chislo(_znach(st, f"{s}_{k}"), d, 9) for s in ("S1", "S2")]))
    for nazvanie, k, d in (("За отрезок, %", "otrezok_dohodnost_pct_{}", 2), ("Сделок за отрезок", "otrezok_sdelok_{}", 1)):
        stroki.append(_ryad(nazvanie, [chislo(_znach(st, k.format(s)), d, 9) for s in ("S1", "S2")]))
    stroki.append(_ryad("Дней", [chislo(_znach(st, "otrezok_dnej"), 0, 9)]))
    return stroki


def _planka(x):
    return PROPUSK if x is None or pd.isna(x) else str(int(x))


def blok_ryadom(razr, vor, razr_bez, vor_bez, razr_sled, vor_sled):
    """Рядом: Шарп S1 / S2 и мера без дивидендов и при исполнении на следующем баре (None — нет файла)."""
    stroki = [_ryad("рядом", [x.rjust(13) for x in ("разраб.", "осн.", "22-25")])]
    for nazvanie, a, b in (("без див.: Шарп", razr_bez, vor_bez), ("без див.: мера", razr_bez, vor_bez),
                           ("след. бар: Шарп", razr_sled, vor_sled), ("след. бар: мера", razr_sled, vor_sled)):
        if "Шарп" in nazvanie:
            yach = [(f"{chislo(_znach(st, 'S1_sharpe_izbytochnyj'), 2, 6)}/{chislo(_znach(st, 'S2_sharpe_izbytochnyj'), 2, 6)}").rjust(13)
                    for st in (a, *b)]
        else:
            yach = [chislo(_znach(st, "mera"), 1, 13) for st in (a, *b)]
        stroki.append(_ryad(nazvanie, yach))
    return stroki


def blok_poloviny(poloviny_vid):
    """(г): Шарпы половин разработки при основном исполнении; poloviny_vid — DataFrame строк варианта (исполнение уже выбрано) или None."""
    if poloviny_vid is None or len(poloviny_vid) == 0:
        return ["(г) половины: не считалось"]
    stroki = [_ryad("(г) Шарп половин", ["1-я".rjust(8), "2-я".rjust(8)])]
    for s in ("S1", "S2"):
        p = poloviny_vid[poloviny_vid["strategiya"] == s]
        yach = []
        for pref in ("p1_", "p2_"):
            x = p[p["period"].str.startswith(pref)]["sharpe_izbytochnyj"]
            yach.append(chislo(x.iloc[0] if len(x) else None, 2, 8))
        stroki.append(_ryad(s, yach))
    return stroki


def stroka_d(k, n):
    return "(д) сдвиги: не считалось" if n is None else f"(д) сохраняют (б): {k} из {n} сдвигов"


def blok_varianta(vid, zagolovok, razr, vor, ryadom, poloviny, d_text, st2026=None, net_sreza=False):
    """Целый блок варианта: заголовок, показатели (разработка, основной период, 2022–2025), мера, рядом, январь–февраль 2026, (г), (д).
    vor = (основной, 2022–2025); ryadom = (разр. без див., (осн., 22-25) без див., разр. след. бар, (осн., 22-25) след. бар); net_sreza — строка «нет среза»."""
    return ([f"{vid}  {zagolovok}"[:SHIRINA], LEGENDA] + blok_pokazatelej(razr, vor) + [""] + blok_mery(razr, vor) + ([NET_SREZA] if net_sreza else [])
            + [""] + blok_ryadom(razr, None, *ryadom) + [""] + blok_2026(st2026) + [""] + poloviny + [d_text])


def stroka_varianta(vid, razr_z, razr_s, malo):
    """Одна строка варианта без блока: Шарп S1/S2 при закрытии t и при следующем баре, мера, планка, «мало сделок»."""
    def sh(st, s):
        return chislo(_znach(st, f"{s}_sharpe_izbytochnyj"), 2, 6)
    return (f"{vid:<5}{sh(razr_z, 'S1')}{sh(razr_z, 'S2')}{sh(razr_s, 'S1')}{sh(razr_s, 'S2')}"
            f"{chislo(_znach(razr_z, 'mera'), 1, 8)}{_planka(_znach(razr_z, 'planka')).rjust(3)}{' мало' if malo else ''}")


ZAGOLOVOK_STROK = "id    S1зак S2зак S1сл. S2сл.  мера,% пл. "


def blokom(stroki):
    """Строки в моноширинный блок markdown; длина строки проверяется (> SHIRINA — ошибка, не обрезка)."""
    for s in stroki:
        if len(s) > SHIRINA:
            raise ValueError(f"строка таблицы {len(s)} знаков > {SHIRINA}: {s!r}")
    return ["```"] + list(stroki) + ["```"]
