"""M6b: таблицы листа устойчивости (M7) показываются владельцу словами: названия столбцов и внутренние значения переводятся
по словарям ниже; хэш и зерно генератора в отчёт не идут (они остаются в файле). Столбец или значение, которых нет в словаре,
не прячутся: остаются как есть, а имя столбца уходит в PREDUPREZHDENIYA сборщика (stderr, код 0)."""
import m_otchet_slova as SL

STOLBCY = {
    "rol": "Какой вариант", "strategiya": "Стратегия", "krug": "Круг", "nomer": "№", "tip": "Строка", "stupen": "Слой",
    "parametr": "Параметр", "napravlenie": "Сдвиг", "period": "Период", "data_nachala": "С", "data_konca": "По", "dnej": "Дней",
    "god": "Год", "sessij": "Сессий", "metod": "Метод", "ispolnenie": "Исполнение", "pometka": "Пометка", "iz": "Из",
    "bez_bumagi": "Без бумаги", "bumag_v_portfele": "Бумаг в портфеле", "bumag_torgovalo": "Бумаг торговало",
    "sharpe_ew": "Шарп", "sharpe_ishodnyj": "Шарп исходный", "sharpe_mediana": "Шарп, медиана", "sharpe_min": "Шарп, минимум",
    "sharpe_max": "Шарп, максимум", "sharpe_p05": "Шарп, 5-й перцентиль", "sharpe_p95": "Шарп, 95-й перцентиль",
    "dohodnost_pct": "Доходность, %", "dohodnost_torgovaya_pct": "Доходность торговая, %", "ekspoziciya_pct": "Экспозиция, %",
    "sdelok_vhodov_v_god": "Сделок в год", "prosadka_pct": "Просадка, %", "dolya_pribylnyh_dnej_pct": "Доля прибыльных дней, %",
    "vhodov_vsego": "Входов всего", "vhodov": "Входов", "vhodov_v_godu": "Входов в году", "dnej_v_pozicii": "Дней в позиции",
    "mera_strategii": "Мера стратегии", "planka": "Планка", "dolya_zamenennyh": "Доля заменённых конфигураций",
    "chislo_sdvigov": "Сдвигов", "chislo_bez_zameny": "Сдвигов без замены", "dolya_sharpe_vyshe_nulya": "Доля сдвигов с Шарпом выше 0",
    "vyshe_nulya": "Выше нуля", "dolya_vyshe_nulya": "Доля повторов с Шарпом выше 0", "srednyaya_dlina_bloka": "Средняя длина блока, дней",
    "povtorov": "Повторов", "torgovala": "Торговала", "izmenil": "Изменил результат", "dohod_vsego_pct": "Доход всего, %",
    "dolya_dohoda_krupnejshej_sdelki": "Доля дохода от крупнейшей сделки", "krupnejshaya_sdelka": "Крупнейшая сделка",
    "sharpe_bez_krupnejshej_sdelki": "Шарп без крупнейшей сделки",
    "sharpe_bez_dvuh_krupnejshih": "Шарп без двух крупнейших сделок", "dolya_pribylnyh_sdelok": "Доля прибыльных сделок",
    "sdelok": "Сделок", "dohod_krupnejshej_pct": "Доход крупнейшей сделки, %",
    "torg_sharpe_min": "Шарп, минимум (только торговавшие)", "torg_sharpe_max": "Шарп, максимум (только торговавшие)",
    "torg_vyshe_nulya": "Выше нуля (только торговавшие)", "chislo_izmenivshih": "Сдвигов изменили результат",
    "chislo_neizmenivshih": "Сдвигов не изменили результат", "izm_sharpe_mediana": "Шарп, медиана (изменившие)",
    "izm_sharpe_min": "Шарп, минимум (изменившие)", "izm_sharpe_max": "Шарп, максимум (изменившие)",
    "izm_dolya_sharpe_vyshe_nulya": "Доля с Шарпом выше 0 (изменившие)",
    "dolya_vyshe_nulya_5_zeren": "Доля повторов с Шарпом выше 0, среднее по 5 зёрнам",
    # разведка соседей на 2018–2021 (`m_razvedka_sosedi.csv`, лист M9a)
    "opisanie": "Описание", "sosed": "Сосед", "sharpe": "Шарп", "dohodnost": "Доходность, %", "ekspoziciya": "Экспозиция, %",
    "sharpe_po_godam": "Шарп по годам 2018 / 2019 / 2020 / 2021", "sharpe_bez_luchshej_bumagi": "Шарп без лучшей бумаги",
    "luchshaya_bumaga": "Лучшая бумага", "sharpe_ew_2018_2021": "Шарп 2018–2021", "dohodnost_pct_2018_2021": "Доходность 2018–2021, %",
    "ekspoziciya_pct_2018_2021": "Экспозиция 2018–2021, %", "vhodov_vsego_2018_2021": "Входов 2018–2021",
    "variant": "Вариант (метка разведки)", "par_parametr_u_obeih": "Пар, где параметр есть у обеих конфигураций",
    "dolya_sovpadenij_sredi_nih": "Доля совпадений среди таких пар", "dolya_pri_sluchajnom_sredi_nih": "Доля при случайном выборе среди совпавших значений",
    "mediana_rasstoyaniya_shagov": "Медиана расстояния, шагов сетки", "rasstoyanie_shagov": "Расстояние, шагов сетки",
    "nomer_konfig_goda": "Номер лучшей конфигурации года", "nomer_konfig_proshlogo": "Номер конфигурации, выбранной по прошлому",
    "par": "Пар (год × бумага)", "sovpalo": "Совпало", "ticker": "Бумага", "uporyadochen": "Значения упорядочены",
    "vse_parametry_sovpali": "Совпали все параметры", "znachenie_goda": "Значение у лучшей конфигурации года",
    "znachenie_proshlogo": "Значение у выбранной по прошлому", "znachenij_v_setke": "Значений в сетке",
    "sharp_luchshej_goda": "Шарп лучшей конфигурации года", "sharp_vybrannoj_v_proshlom": "Шарп конфигурации, выбранной по прошлому",
    "sharpe_po_godam_2018_2021": "Шарп по годам 2018–2021 (через «/»)",
    "sharpe_bez_luchshej_bumagi_2018_2021": "Шарп 2018–2021 без лучшей бумаги",
    # совпадение значений параметров лучшей конфигурации года с лучшей прошлого окна (`m_sovpadenie_parametrov*.csv`, лист M10a)
    "komissiya": "Комиссия отбора", "dolya_sovpadenij": "Доля совпадений", "mediana_rasstoyaniya_v_shagah": "Медиана расстояния, шагов сетки",
    "dolya_pri_sluchajnom_vybore": "Доля совпадений при случайном выборе",
}
SKRYTYE = {"hash", "zerno"}
ZNACHENIYA = {
    "rol": {"luchshij_po_mere": "лучший по мере", "vybran_po_2018_2021": "выбран по 2018–2021"},
    "tip": {"baza": "сам вариант", "sdvig": "сдвиг на один шаг", "svodka": "свод", "bumaga": "без одной бумаги", "itog": "итог"},
    "stupen": {"sig": "сигнал", "rm": "выход", "ex": "слой исполнения"},
    "metod": {"stacionarnyj": "стационарный (блоками)", "prostoj": "по дням (простой)"},
    "napravlenie": {"+1": "+1 шаг сетки", "-1": "−1 шаг сетки"},
}
PARAMETRY = {
    "sig.filter_set": "набор фильтров", "sig.pivot_period": "период уровней", "sig.pivot_type": "тип уровней",
    "sig.dev_mult": "множитель отклонения", "sig.dir_bias": "уклон направления", "sig.vwap_window": "окно VWAP",
    "rm._rm_type": "вид выхода", "rm.breakeven": "перевод стопа в безубыток", "rm.breakeven_trigger": "порог безубытка",
    "rm.buffer": "буфер стопа", "rm.cooldown_bars": "пауза после выхода, дней", "rm.max_hold": "предельный срок удержания, дней",
    "rm.sl_dev": "стоп по отклонению", "rm.sl_mult": "стоп, множитель ATR", "rm.sl_target": "стоп по уровню",
    "rm.time_decay": "сжатие цели со временем", "rm.tp_mult": "цель, множитель ATR", "rm.tp_target": "цель по уровню",
    "ex.consec_entry": "дней подряд для входа", "ex.cooldown_bars": "пауза в слое исполнения, дней",
    "ex.min_hold": "минимальное удержание, дней", "ex.min_strength": "минимальная сила сигнала",
}


def zagolovok(imya):
    if imya in STOLBCY:
        return STOLBCY[imya]
    if imya not in SL.PREDUPREZHDENIYA:
        SL.PREDUPREZHDENIYA.append(f"`{imya}`")
    return imya


def znachenie(imya, x):
    if imya == "parametr":
        return PARAMETRY.get(x, x)
    return ZNACHENIYA.get(imya, {}).get(x, x)
