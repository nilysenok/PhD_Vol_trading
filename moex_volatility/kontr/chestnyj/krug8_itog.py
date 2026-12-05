"""K11: текст `KRUG_8_itog.md` — собирается из посчитанных таблиц (числа не набираются руками). Определения — KRUG_8_opredeleniya.md, ожидание — KARTOCHKA_7_8.md."""
import pandas as pd

from . import krug2_tablicy as kt
from .krug8_karta import KONTROL, N_POPYTOK, PRAVILO_Z03_PCT, SHARPE_Z03_VYSHE

ISP_RUS = {"zakrytie_d": "закрытие d (основное)", "otkrytie_d1": "открытие d+1", "zakrytie_d1": "закрытие d+1"}


def _chislo(x, nd=1):
    return "—" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",")


def mera_z03(df5):
    """Точная мера Z03 при закрытии d из KRUG_5.csv."""
    return float(df5[(df5.variant == "Z03") & (df5.ispolnenie == "zakrytie_d")].mera_pct.iloc[0])


def _luchshij(df, nomer):
    return {r.ispolnenie: r for r in df[df.variant == nomer].itertuples()}


def _ozhidanie(df, nomer, m_z03):
    r = _luchshij(df, nomer)["zakrytie_d"] if nomer else None
    d0 = df[df.ispolnenie == "zakrytie_d"]
    planka = d0[d0.planka != "нет"]
    if r is None:
        return ["невырожденных вариантов при закрытии d нет — ожидание карточки проверить нельзя"]
    mn = min(r.S1_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj)
    ok2 = r.mera_pct < PRAVILO_Z03_PCT
    return [f"1. Лучшая невырожденная мера между 85 и 110 %: {_chislo(r.mera_pct)} % — {'сбылось' if 85 <= r.mera_pct <= 110 else 'НЕ сбылось'}.",
            f"2. Мера ниже {_chislo(PRAVILO_Z03_PCT)} % (Z03: {_chislo(m_z03, 2)} %): {'есть' if ok2 else 'нет'}; Шарп S1 / S2 лучшего {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}"
            + (f", оба выше {_chislo(SHARPE_Z03_VYSHE, 2)}: {'да' if mn > SHARPE_Z03_VYSHE else 'нет'}." if ok2 else " — пункт не применим (улучшения нет)."),
            f"3. Планку ±20 % не проходит ни один вариант при закрытии d: {'сбылось' if planka.empty else 'НЕ сбылось — проходят ' + ', '.join(planka.variant)}.",
            f"4. Число попыток: {N_POPYTOK} (по карточке; 207 прежних + 27 круга 7 + 24 круга 8)."]


def _u07(df, yakor):
    """U07 (контроль произвола ничьих): медианы и квантили 5 % / 95 % меры; где стоит Z03 (якорь, детерминированные ничьи по индексу)."""
    L = ["## U07 — контроль произвола ничьих (50 повторов, зерно 20261207; в «лучшие» не входит)", "",
         "| исполнение | медиана меры, % | квантили меры 5 % … 95 %, % | Шарп S1: медиана (5 … 95 %) | Шарп S2: медиана (5 … 95 %) | мера Z03 (якорь), % | Z03 против интервала |", "|---|---|---|---|---|---|---|"]
    for r in df[df.variant == KONTROL].itertuples():
        z = yakor[yakor.ispolnenie == r.ispolnenie].iloc[0].mera_krug8
        pos = "ниже 5 % квантиля" if z < r.mera_q05 else ("выше 95 % квантиля" if z > r.mera_q95 else "внутри 5 … 95 %")
        L.append(f"| {ISP_RUS[r.ispolnenie]} | {_chislo(r.mera_pct)} | {_chislo(r.mera_q05)} … {_chislo(r.mera_q95)} | {_chislo(r.S1_sharpe_izbytochnyj, 2)} ({_chislo(r.S1_sharpe_q05, 2)} … {_chislo(r.S1_sharpe_q95, 2)}) | "
                 f"{_chislo(r.S2_sharpe_izbytochnyj, 2)} ({_chislo(r.S2_sharpe_q05, 2)} … {_chislo(r.S2_sharpe_q95, 2)}) | {_chislo(z)} | {pos} |")
    return L + ["", "Мера Z03 — единственный «розыгрыш» ничьих по меньшему индексу; если она вне интервала розыгрышей, 86,0 % — частный случай порядка индексов, а не свойство критерия.", ""]


def _nichi(nichi):
    g = nichi[nichi.ispolnenie == "zakrytie_d"]
    L = ["## Ничьи в наборе (диагностика, определения не менялись)", "",
         "Доля клеток (стратегия × бумага × год) при закрытии d, где во всех группах оценок набора все оценки равны (набор отрезан по меньшему индексу среди равных), и где равны хотя бы в одной группе:", "",
         "| вариант | групп оценок | все группы, все оценки равны | хотя бы в одной группе | среднее число различных оценок |", "|---|---|---|---|---|"]
    L += [f"| {r.variant} | {r.grupp_ocenok} | {_chislo(r.dolya_kletok_vse_ocenki_ravny * 100, 0)} % | {_chislo(r.dolya_kletok_hotya_by_v_odnoj_gruppe * 100, 0)} % | {_chislo(r.srednee_chislo_razlichnyh_ocenok, 1)} |" for r in g.itertuples()]
    return L + [""]


def tekst(df, sv, protiv, dsr, nomer, m_z03, nichi, yakor, fakty=()):
    """nomer — лучший невырожденный при закрытии d или None; yakor — `tablica_yakorya`; fakty — готовые строки (резерв U08, процент U03)."""
    L = ["# Круг 8 — итог (сочетания критериев и окон, U01–U08; попытки 235–258)", ""]
    ld = _luchshij(df, nomer) if nomer else {}
    if ld and (ld["zakrytie_d"].planka != ld["otkrytie_d1"].planka or ld["zakrytie_d"].planka != ld["zakrytie_d1"].planka):
        L += [f"**Лучший ({nomer}) при закрытии d — планка «{ld['zakrytie_d'].planka}», при открытии d+1 — «{ld['otkrytie_d1'].planka}», при закрытии d+1 — «{ld['zakrytie_d1'].planka}»: не одна и та же.**", ""]
    L += ["Правила: `PRAVILA.md`; карточка: `KARTOCHKA_7_8.md`; определения до счёта: `KRUG_8_opredeleniya.md`. По бумагам отдельно, расширяющееся окно (U06 — четыре окна), комиссия отбора 0,40 %, усреднение. "
          f"Якорь Z03 (тот же код): {'совпал' if yakor.ok.all() else 'НЕ СОВПАЛ'} со строками `KRUG_5.csv` (максимальное расхождение {max(yakor.maks_raznica):.2e}).", "",
          "## Таблица вариантов (Шарп S1 / S2, мера, «вырожденный» при трёх исполнениях; U07 — медианы 50 повторов)", "", kt.chitaemaya(df), ""]
    L += ["## Лучший невырожденный (основное исполнение — закрытие d; без U07)", ""]
    if nomer is None:
        L += ["Невырожденных вариантов при закрытии d нет.", ""]
    else:
        r = ld["zakrytie_d"]
        L += [f"**{nomer}** — {r.imya}: мера {_chislo(r.mera_pct)} % (планка {r.planka}); Шарп S1 / S2 {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}; "
              f"экспозиция S1 / S2 {_chislo(r.S1_ekspoziciya_pct, 2)} / {_chislo(r.S2_ekspoziciya_pct, 2)} %. Лучшая невырожденная мера до круга: {_chislo(m_z03, 2)} % (Z03, круг 5) — "
              f"{'ниже' if r.mera_pct < m_z03 else 'не ниже'} на {_chislo(abs(r.mera_pct - m_z03), 2)} п. п. Попыток всего: {N_POPYTOK}. Счётчик «без улучшения» и правило остановки по порядку кругов 7 → 8 — у дирижёра.", ""]
        L += ["| исполнение | мера, % | планка | вырожд. | Шарп S1 / S2 | перцентиль Шарпа S1 в W13 | Шарпа S2 | меры |", "|---|---|---|---|---|---|---|---|"]
        for e, x in ld.items():
            p = protiv[(protiv.variant == nomer) & (protiv.ispolnenie == e)].iloc[0]
            L.append(f"| {ISP_RUS[e]} | {_chislo(x.mera_pct)} | {x.planka} | {x.vyrozhdennyj} | {_chislo(x.S1_sharpe_izbytochnyj, 2)} / {_chislo(x.S2_sharpe_izbytochnyj, 2)} | {_chislo(p.perc_S1_sharpe)} | {_chislo(p.perc_S2_sharpe)} | {_chislo(p.perc_mera)} |")
        L += ["", "Перцентили — доля 200 повторов случайного контроля W13 (то же исполнение) с меньшим значением (перцентиль меры: меньше мера — ниже перцентиль).", ""]
    L += ["## Медианы и вырожденные", "", "| исполнение | лучший невырожд. | мера, % | вырожд. из 7 | медиана меры 8, % | медиана Шарпа S1 / S2, 8 | медиана меры невырожд., % | медиана Шарпа S1 / S2, невырожд. |", "|---|---|---|---|---|---|---|---|"]
    for r in sv.itertuples():
        L.append(f"| {ISP_RUS[r.ispolnenie]} | {r.luchshij_nevyrozhdennyj} | {_chislo(r.mera_pct)} | {r.vyrozhdennyh_iz_7} | {_chislo(r.mediana_mery_8_pct)} | "
                 f"{_chislo(r.mediana_sharpe_S1_8, 2)} / {_chislo(r.mediana_sharpe_S2_8, 2)} | {_chislo(r.mediana_mery_nevyrozhd_pct)} | {_chislo(r.mediana_sharpe_S1_nevyrozhd, 2)} / {_chislo(r.mediana_sharpe_S2_nevyrozhd, 2)} |")
    L += ["", "«8» — все восемь строк карточки (U07 — медиана розыгрышей); «невырожд.» — без вырожденных и без контроля U07.", ""]
    L += _u07(df, yakor)
    L += ["## Поправка на число попыток (DSR, N = 258) и интервал бутстрапа (закрытие d)", ""]
    if dsr is None or dsr.empty:
        L += ["Лучшего нет — DSR не считается.", ""]
    else:
        L += ["| вариант | стратегия | Шарп | интервал 95 % | порог SR0 (год.) | DSR |", "|---|---|---|---|---|---|"]
        L += [f"| {r.variant} | {r.strategiya} | {_chislo(r.sharpe, 2)} | [{_chislo(r.ci95_nizh, 2)}; {_chislo(r.ci95_verh, 2)}] | {_chislo(r.porog_SR0_god, 2)} | {_chislo(r.DSR, 3)} |" for r in dsr.itertuples()]
        L += ["", f"N = {N_POPYTOK} по карточке; дисперсия Шарпов попыток — по {int(dsr.popytok_v_dispersii.iloc[0])} попыткам (таблицы KRUG_1 … KRUG_6: 207, своих 24; круг 7, считаемый параллельно, не читается). Строка Z03 — позиции якоря.", ""]
    L += _nichi(nichi)
    if fakty:
        L += ["## Факты о выборе (измерено счётчиком)", ""] + [f"- {x}" for x in fakty] + [""]
    L += ["## Сбылось ли ожидание карточки", ""] + _ozhidanie(df, nomer, m_z03) + [""]
    L += ["## Оговорки", "",
          "- Выбор варианта идёт по результату 2022–2025 (тот же период, на котором показывается): лучший из 24 завышен; правило выбора в диссертацию не идёт, пока не обосновано иначе, чем близостью к 2,00 (PRAVILA).",
          "- Ничья — по меньшему индексу (правило карточки); где доля клеток с равными оценками велика (таблица выше), набор определяется порядком индексов сетки, а не критерием; U07 измеряет этот произвол.",
          "- U01 и U06 — множества с повторами (комбинация в двух множествах весит дважды), определения п. 0.", ""]
    return "\n".join(L)
