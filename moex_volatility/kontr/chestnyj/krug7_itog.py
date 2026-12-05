"""K11: текст `KRUG_7_itog.md` — собирается из посчитанных таблиц (числа не набираются руками). Определения — KRUG_7_opredeleniya.md, ожидание — KARTOCHKA_7_8.md."""
from . import krug2_tablicy as kt
from .krug5_itog import ISP_RUS, _chislo, _luchshij
from .krug7_karta import N_POPYTOK

PLANKA_KARTOCHKI = 86.0          # карточка 7–8: лучшая невырожденная мера прошлых кругов (Z03); точное значение читается из KRUG_1…KRUG_6.csv


def _ozhidanie(df, nomer, m_pr):
    r = _luchshij(df, nomer)["zakrytie_d"] if nomer else None
    planka = df[(df.ispolnenie == "zakrytie_d") & (df.planka != "нет")]
    if r is None:
        return ["невырожденных вариантов при закрытии d нет — ожидание карточки проверить нельзя"]
    ok1, ok2 = 85 <= r.mera_pct <= 110, r.mera_pct < m_pr
    oba = min(r.S1_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj) > 0.28
    return [f"1. Лучшая невырожденная мера между 85 и 110 %: {_chislo(r.mera_pct)} % — {'сбылось' if ok1 else 'НЕ сбылось'}.",
            f"2. Формальное улучшение (мера ниже {_chislo(m_pr, 2)} %): {'есть' if ok2 else 'нет'}; Шарп S1 / S2 лучшего {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}, "
            f"оба выше 0,28: {'да' if oba else 'нет'}. Карточка: мера ниже 86,0 % потребует Шарпа обеих стратегий выше 0,28 и маловероятна (один шанс из четырёх на круг) — "
            f"{'сбылось (улучшения нет)' if not ok2 else 'НЕ сбылось (улучшение есть)'}.",
            f"3. Планку ±20 % не проходит ни один вариант при закрытии d: {'сбылось' if planka.empty else 'НЕ сбылось — проходят ' + ', '.join(planka.variant)}.",
            f"4. Число попыток: {N_POPYTOK} (по карточке; 207 до круга 7 + 27 круга 7)."]


def _nichi(nichi):
    """Раздел про ничьи по измеренной таблице `tablica_nichej` (основное исполнение)."""
    g = nichi[nichi.ispolnenie == "zakrytie_d"]
    L = ["## Ничьи в наборе (диагностика, определения не менялись)", "",
         "Доля клеток (стратегия × бумага × год) при закрытии d, где ВСЕ оценки набора равны, т. е. набор отрезан по меньшему индексу среди равных (много комбинаций дают одну и ту же позицию). "
         "У T06 набор общий на 17 бумаг (136 клеток = 8 независимых наборов), у T05 выбор один на четыре года, у T09 оценка — t (ничьи по Шарпу окна в «равенство» не входят):", "",
         "| вариант | размер набора | доля клеток с равными оценками | среднее число различных оценок в наборе |", "|---|---|---|---|"]
    L += [f"| {r.variant} | {r.razmer_nabora} | {_chislo(r.dolya_kletok_vse_ocenki_ravny * 100, 0)} % | {_chislo(r.srednee_chislo_razlichnyh_ocenok, 1)} |" for r in g.itertuples()]
    return L + [""]


def _yakor(yakor):
    L = ["## Якорь: код круга 7 на варианте Z03", "",
         "| исполнение | мера, % (якорь) | наибольшее расхождение с Z03 в `KRUG_5.csv` | доля ничьих (якорь / круг 5) | клеток равны кэшу Z03 |", "|---|---|---|---|---|"]
    L += [f"| {ISP_RUS[r.ispolnenie]} | {_chislo(r.mera_pct, 4)} | {r.maks_raznica_s_Z03:.2e} | {_chislo(r.dolya_nichej * 100, 1)} % / {_chislo(r.dolya_nichej_krug5 * 100, 1)} % | "
          f"{r.nabory_ravny_keshu_Z03} из {r.nabory_sravneno_s_keshem_Z03} |" for r in yakor.itertuples()]
    return L + [""]


def _luchshij_blok(df, protiv, nomer, m_pr, vsego):
    ld = _luchshij(df, nomer)
    r = ld["zakrytie_d"]
    L = [f"**{nomer}** — {r.imya}: мера {_chislo(r.mera_pct)} % (планка {r.planka}); Шарп S1 / S2 {_chislo(r.S1_sharpe_izbytochnyj, 2)} / {_chislo(r.S2_sharpe_izbytochnyj, 2)}; "
         f"экспозиция S1 / S2 {_chislo(r.S1_ekspoziciya_pct, 2)} / {_chislo(r.S2_ekspoziciya_pct, 2)} %. Лучшая невырожденная мера прошлых кругов: {_chislo(m_pr, 2)} % ({vsego}) — "
         f"{'ниже' if r.mera_pct < m_pr else 'не ниже'} на {_chislo(abs(r.mera_pct - m_pr), 2)} п. п. Попыток всего: {N_POPYTOK}. Порядок кругов 7 → 8 и счётчик «без улучшения» — у дирижёра.", "",
         "| исполнение | мера, % | планка | вырожд. | Шарп S1 / S2 | перцентиль Шарпа S1 в W13 | Шарпа S2 | меры |", "|---|---|---|---|---|---|---|---|"]
    for e, x in ld.items():
        p = protiv[(protiv.variant == nomer) & (protiv.ispolnenie == e)].iloc[0]
        L.append(f"| {ISP_RUS[e]} | {_chislo(x.mera_pct)} | {x.planka} | {x.vyrozhdennyj} | {_chislo(x.S1_sharpe_izbytochnyj, 2)} / {_chislo(x.S2_sharpe_izbytochnyj, 2)} | {_chislo(p.perc_S1_sharpe)} | {_chislo(p.perc_S2_sharpe)} | {_chislo(p.perc_mera)} |")
    return L + ["", "Перцентили — доля 200 повторов случайного контроля W13 (то же исполнение) с меньшим значением (перцентиль меры: меньше мера — ниже перцентиль).", ""]


def _dsr(dsr):
    if dsr is None or dsr.empty:
        return ["Лучшего нет — DSR не считается.", ""]
    L = ["| вариант | стратегия | Шарп | интервал 95 % | порог SR0 (год.) | DSR |", "|---|---|---|---|---|---|"]
    L += [f"| {r.variant} | {r.strategiya} | {_chislo(r.sharpe, 2)} | [{_chislo(r.ci95_nizh, 2)}; {_chislo(r.ci95_verh, 2)}] | {_chislo(r.porog_SR0_god, 2)} | {_chislo(r.DSR, 3)} |" for r in dsr.itertuples()]
    return L + ["", f"N = {N_POPYTOK} по карточке; дисперсия Шарпов попыток — по {int(dsr.popytok_v_dispersii.iloc[0])} попыткам (все доступные таблицы KRUG_1…KRUG_6 и KRUG_7).", ""]


def tekst(df, sv, protiv, dsr, nomer, proshlaya, nichi, yakor):
    """nomer — лучший невырожденный при закрытии d или None; proshlaya — (вариант, круг, мера %) лучшего прошлых кругов; nichi — `tablica_nichej`; yakor — `tablica_yakorya`."""
    m_pr, vsego = proshlaya[2], f"{proshlaya[0]}, круг {proshlaya[1]}"
    L = ["# Круг 7 — итог (окрестность критерия t-статистики, T01–T09; попытки 208–234)", ""]
    ld = _luchshij(df, nomer) if nomer else {}
    if ld and (ld["zakrytie_d"].planka != ld["otkrytie_d1"].planka or ld["zakrytie_d"].planka != ld["zakrytie_d1"].planka):
        L += [f"**Лучший ({nomer}) при закрытии d — планка «{ld['zakrytie_d'].planka}», при открытии d+1 — «{ld['otkrytie_d1'].planka}», при закрытии d+1 — «{ld['zakrytie_d1'].planka}»: не одна и та же.**", ""]
    L += ["Правила: `PRAVILA.md`; карточка: `KARTOCHKA_7_8.md`; определения до счёта: `KRUG_7_opredeleniya.md`. Критерий — t годовых сумм окна (как Z03), 0,40 %; по бумагам отдельно, кроме T06.", "",
          "## Таблица вариантов (Шарп S1 / S2, мера, «вырожденный» при трёх исполнениях)", "", kt.chitaemaya(df), "", "## Лучший невырожденный (основное исполнение — закрытие d)", ""]
    L += ["Невырожденных вариантов при закрытии d нет.", ""] if nomer is None else _luchshij_blok(df, protiv, nomer, m_pr, vsego)
    L += ["## Медианы и вырожденные", "", "| исполнение | лучший невырожд. | мера, % | вырожд. из 9 | медиана меры 9, % | медиана Шарпа S1 / S2, 9 | медиана меры невырожд., % | медиана Шарпа S1 / S2, невырожд. |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {ISP_RUS[r.ispolnenie]} | {r.luchshij_nevyrozhdennyj} | {_chislo(r.mera_pct)} | {r.vyrozhdennyh} | {_chislo(r.mediana_mery_9_pct)} | "
          f"{_chislo(r.mediana_sharpe_S1_9, 2)} / {_chislo(r.mediana_sharpe_S2_9, 2)} | {_chislo(r.mediana_mery_nevyrozhd_pct)} | {_chislo(r.mediana_sharpe_S1_nevyrozhd, 2)} / {_chislo(r.mediana_sharpe_S2_nevyrozhd, 2)} |" for r in sv.itertuples()]
    L += ["", f"## Поправка на число попыток (DSR, N = {N_POPYTOK}) и интервал бутстрапа (закрытие d)", ""] + _dsr(dsr)
    L += _nichi(nichi) + _yakor(yakor) + ["## Сбылось ли ожидание карточки", ""] + _ozhidanie(df, nomer, m_pr) + [""]
    L += ["## Оговорки", "",
          "- Выбор варианта идёт по результату 2022–2025 (тот же период, на котором показывается): лучший из 27 завышен; правило выбора в диссертацию не идёт, пока не обосновано иначе, чем близостью к 2,00 (PRAVILA).",
          "- Ничья — по меньшему индексу (правило карточки; у T09 — по большему Шарпу окна, затем по индексу); где доля клеток с равными оценками велика (таблица выше), набор определяется порядком индексов сетки, а не критерием.",
          "- Прошлая лучшая мера (Z03) получена на тех же 2022–2025 и тоже завышена выбором из 186 попыток; сравнение «ниже / не ниже» — между отобранными числами, не оценка качества.", ""]
    return "\n".join(L)
