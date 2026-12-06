"""K19: текстовые таблицы отчёта круга (`otchet.py`). Каждая строка моноширинного блока не шире 60 знаков (`SHIRINA`).

Блок варианта — шесть показателей S1 и S2 на разработке («раз») и на 2022–2026 («вор»), восемь отставаний, мера, планка; рядом — без дивидендов,
следующий бар, (г) половины, (д) сдвиги. Все числа берутся из строк csv (`KRUG_*.csv`, `VOROTA_<id>.csv` и их двойников), ничего не считается заново.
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


def blok_pokazatelej(razr, vor):
    """Строки таблицы: показатели и отставания; razr, vor — строки csv основного определения и исполнения (vor может быть None — не открыт)."""
    stroki = [_ryad("показатель", [s.rjust(7) for s in ("S1 раз", "S1 вор", "S2 раз", "S2 вор")])]
    for k, nazvanie, d in POKAZATELI:
        stroki.append(_ryad(nazvanie, [chislo(_znach(st, f"{s}_{k}"), d) for s in ("S1", "S2") for st in (razr, vor)]))
    for k, nazvanie in OTSTAVANIYA:
        stroki.append(_ryad(nazvanie, [chislo(_znach(st, f"otst_{s}_{k}"), 1) for s in ("S1", "S2") for st in (razr, vor)]))
    return stroki


def blok_mery(razr, vor):
    stroki = [_ryad("выборка", ["разраб.".rjust(9), "2022-26".rjust(9)])]
    stroki.append(_ryad("мера, %", [chislo(_znach(st, "mera"), 1, 9) for st in (razr, vor)]))
    stroki.append(_ryad("планка", [_planka(_znach(st, "planka")).rjust(9) for st in (razr, vor)]))
    return stroki


def _planka(x):
    return PROPUSK if x is None or pd.isna(x) else str(int(x))


def blok_ryadom(razr, vor, razr_bez, vor_bez, razr_sled, vor_sled):
    """Рядом: Шарп S1 / S2 и мера без дивидендов и при исполнении на следующем баре (None — нет файла)."""
    stroki = [_ryad("рядом", ["разраб.".rjust(14), "2022-26".rjust(14)])]
    for nazvanie, a, b in (("без див.: Шарп", razr_bez, vor_bez), ("без див.: мера", razr_bez, vor_bez),
                           ("след. бар: Шарп", razr_sled, vor_sled), ("след. бар: мера", razr_sled, vor_sled)):
        if "Шарп" in nazvanie:
            yach = [(f"{chislo(_znach(st, 'S1_sharpe_izbytochnyj'), 2, 6)}/{chislo(_znach(st, 'S2_sharpe_izbytochnyj'), 2, 6)}").rjust(14)
                    for st in (a, b)]
        else:
            yach = [chislo(_znach(st, "mera"), 1, 14) for st in (a, b)]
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


def blok_varianta(vid, zagolovok, razr, vor, ryadom, poloviny, d_text):
    """Целый блок варианта: заголовок, показатели, мера, рядом, (г), (д)."""
    return ([f"{vid}  {zagolovok}"[:SHIRINA]] + blok_pokazatelej(razr, vor) + [""] + blok_mery(razr, vor) + [""] + blok_ryadom(razr, vor, *ryadom)
            + [""] + poloviny + [d_text])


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
