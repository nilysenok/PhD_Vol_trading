"""K10: текст `KRUG_5_itog.md` — собирается из посчитанных таблиц (числа не набираются руками). Определения — KRUG_5_opredeleniya.md, ожидание — KARTOCHKA_4_5_6.md."""
import pandas as pd

from . import krug2_tablicy as kt
from .krug5_karta import N_POPYTOK

PLANKA_PROSHLOGO = 93.1          # карточка 4–6: лучшая невырожденная мера до круга 4 (X07); точное значение читается из KRUG_3.csv
ISP_RUS = {"zakrytie_d": "закрытие d (основное)", "otkrytie_d1": "открытие d+1", "zakrytie_d1": "закрытие d+1"}


def _chislo(x, nd=1):
    return "—" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",")


def mera_x07(df3):
    """Точная мера X07 при закрытии d из KRUG_3.csv."""
    return float(df3[(df3.variant == "X07") & (df3.ispolnenie == "zakrytie_d")].mera_pct.iloc[0])


def _luchshij(df, nomer):
    return {r.ispolnenie: r for r in df[df.variant == nomer].itertuples()}


def _ozhidanie(df, nomer, m_x07):
    r = _luchshij(df, nomer)["zakrytie_d"] if nomer else None
    d0 = df[df.ispolnenie == "zakrytie_d"]
    planka = d0[d0.planka != "нет"]
    if r is None:
        return ["невырожденных вариантов при закрытии d нет — ожидание карточки проверить нельзя"]
    ok1 = 85 <= r.mera_pct <= 105
    ok2 = r.mera_pct < m_x07
    both = min(r.S1_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj) > 0.14
    return [f"1. Лучшая невырожденная мера между 85 и 105 %: {_chislo(r.mera_pct)} % — {'сбылось' if ok1 else 'НЕ сбылось'}.",
            f"2. Формальное улучшение (мера ниже {_chislo(m_x07, 2)} % X07): {'есть' if ok2 else 'нет'}; Шарп S1 / S2 лучшего {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}, "
            f"оба выше 0,14: {'да' if both else 'нет'}" + (" — по карточке это не приближение к цели, а Шарп чуть выше нуля." if ok2 else "."),
            f"3. Планку ±20 % не проходит ни один вариант при закрытии d: {'сбылось' if planka.empty else 'НЕ сбылось — проходят ' + ', '.join(planka.variant)}.",
            f"4. Число попыток: {N_POPYTOK} (по карточке; 129 до круга 4 + 30 круга 4 + 27 круга 5)."]


def _nichi(nichi):
    """Раздел про ничьи по измеренной таблице `tablica_nichej` (основное исполнение)."""
    if nichi is None:
        return []
    g = nichi[nichi.ispolnenie == "zakrytie_d"]
    L = ["## Ничьи в наборе (диагностика, определения не менялись)", "",
         "Доля клеток (стратегия × бумага × год) при закрытии d, где все 50 оценок набора равны, т. е. 50 отрезаны по меньшему индексу среди равных (много комбинаций дают одну и ту же позицию):", "",
         "| вариант | доля клеток с 50 равными оценками | среднее число различных оценок в наборе |", "|---|---|---|"]
    L += [f"| {r.variant} | {_chislo(r.dolya_kletok_vse_50_ocenok_ravny * 100, 0)} % | {_chislo(r.srednee_chislo_razlichnyh_ocenok, 1)} |" for r in g.itertuples()]
    return L + [""]


def tekst(df, sv, protiv, dsr, nomer, m_x07, nichi=None):
    """nomer — лучший невырожденный при закрытии d или None; nichi — `tablica_nichej` или None."""
    L = ["# Круг 5 — итог (критерий отбора, Z01–Z09; попытки 160–186)", ""]
    ld = _luchshij(df, nomer) if nomer else {}
    if ld and (ld["zakrytie_d"].planka != ld["otkrytie_d1"].planka or ld["zakrytie_d"].planka != ld["zakrytie_d1"].planka):
        L += [f"**Лучший ({nomer}) при закрытии d — планка «{ld['zakrytie_d'].planka}», при открытии d+1 — «{ld['otkrytie_d1'].planka}», при закрытии d+1 — «{ld['zakrytie_d1'].planka}»: не одна и та же.**", ""]
    L += ["Правила: `PRAVILA.md`; карточка: `KARTOCHKA_4_5_6.md`; определения до счёта: `KRUG_5_opredeleniya.md`. Набор — 50 лучших по критерию окна (расширяющееся, 0,40 %), усреднение; по бумагам отдельно.", "",
          "## Таблица вариантов (Шарп S1 / S2, мера, «вырожденный» при трёх исполнениях)", "", kt.chitaemaya(df), ""]
    L += ["## Лучший невырожденный (основное исполнение — закрытие d)", ""]
    if nomer is None:
        L += ["Невырожденных вариантов при закрытии d нет.", ""]
    else:
        r = ld["zakrytie_d"]
        L += [f"**{nomer}** — {r.imya}: мера {_chislo(r.mera_pct)} % (планка {r.planka}); Шарп S1 / S2 {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}; "
              f"экспозиция S1 / S2 {_chislo(r.S1_ekspoziciya_pct, 2)} / {_chislo(r.S2_ekspoziciya_pct, 2)} %. Лучшая невырожденная мера до круга: {_chislo(m_x07, 2)} % (X07) — "
              f"{'ниже' if r.mera_pct < m_x07 else 'не ниже'} на {_chislo(abs(r.mera_pct - m_x07), 2)} п. п. Попыток всего: {N_POPYTOK}. Порядок кругов 4 → 5 → 6 и счётчик «без улучшения» — у дирижёра.", ""]
        L += ["| исполнение | мера, % | планка | вырожд. | Шарп S1 / S2 | перцентиль Шарпа S1 в W13 | Шарпа S2 | меры |", "|---|---|---|---|---|---|---|---|"]
        for e, x in ld.items():
            p = protiv[(protiv.variant == nomer) & (protiv.ispolnenie == e)].iloc[0]
            L.append(f"| {ISP_RUS[e]} | {_chislo(x.mera_pct)} | {x.planka} | {x.vyrozhdennyj} | {_chislo(x.S1_sharpe_izbytochnyj, 2)} / {_chislo(x.S2_sharpe_izbytochnyj, 2)} | {_chislo(p.perc_S1_sharpe)} | {_chislo(p.perc_S2_sharpe)} | {_chislo(p.perc_mera)} |")
        L += ["", "Перцентили — доля 200 повторов случайного контроля W13 (то же исполнение) с меньшим значением (перцентиль меры: меньше мера — ниже перцентиль).", ""]
    L += ["## Медианы и вырожденные", "", "| исполнение | лучший невырожд. | мера, % | вырожд. из 9 | медиана меры 9, % | медиана Шарпа S1 / S2, 9 | медиана меры невырожд., % | медиана Шарпа S1 / S2, невырожд. |", "|---|---|---|---|---|---|---|---|"]
    for r in sv.itertuples():
        L.append(f"| {ISP_RUS[r.ispolnenie]} | {r.luchshij_nevyrozhdennyj} | {_chislo(r.mera_pct)} | {r.vyrozhdennyh} | {_chislo(r.mediana_mery_9_pct)} | "
                 f"{_chislo(r.mediana_sharpe_S1_9, 2)} / {_chislo(r.mediana_sharpe_S2_9, 2)} | {_chislo(r.mediana_mery_nevyrozhd_pct)} | {_chislo(r.mediana_sharpe_S1_nevyrozhd, 2)} / {_chislo(r.mediana_sharpe_S2_nevyrozhd, 2)} |")
    L += ["", "## Поправка на число попыток (DSR, N = 186) и интервал бутстрапа (закрытие d)", ""]
    if dsr is None or dsr.empty:
        L += ["Лучшего нет — DSR не считается.", ""]
    else:
        L += ["| вариант | стратегия | Шарп | интервал 95 % | порог SR0 (год.) | DSR |", "|---|---|---|---|---|---|"]
        L += [f"| {r.variant} | {r.strategiya} | {_chislo(r.sharpe, 2)} | [{_chislo(r.ci95_nizh, 2)}; {_chislo(r.ci95_verh, 2)}] | {_chislo(r.porog_SR0_god, 2)} | {_chislo(r.DSR, 3)} |" for r in dsr.itertuples()]
        L += ["", f"N = {N_POPYTOK} по карточке; дисперсия Шарпов попыток — по {int(dsr.popytok_v_dispersii.iloc[0])} известным кругу 5 попыткам (30 попыток круга 4 считаются параллельно и не читаются; отступление, см. определения п. 5).", ""]
    L += _nichi(nichi)
    L += ["## Сбылось ли ожидание карточки", ""] + _ozhidanie(df, nomer, m_x07) + [""]
    L += ["## Оговорки", "",
          "- Выбор варианта идёт по результату 2022–2025 (тот же период, на котором показывается): лучший из 27 завышен; правило выбора в диссертацию не идёт, пока не обосновано иначе, чем близостью к 2,00 (PRAVILA).",
          "- Ничья — по меньшему индексу (правило карточки); где доля клеток с 50 равными оценками велика (таблица выше), набор определяется порядком индексов сетки, а не критерием.",
          "- Сортино толкуется как нисходящее отклонение при пороге 0 по всем дням окна (определения п. 2).", ""]
    return "\n".join(L)
