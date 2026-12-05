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
    "povtorov": "Повторов",
}
SKRYTYE = {"hash", "zerno"}
ZNACHENIYA = {
    "rol": {"luchshij_po_mere": "лучший по мере", "vybran_po_2018_2021": "выбран по 2018–2021"},
    "tip": {"baza": "сам вариант", "sdvig": "сдвиг на один шаг", "svodka": "свод", "bumaga": "без одной бумаги", "itog": "итог"},
    "stupen": {"sig": "сигнал", "rm": "выход", "ex": "слой исполнения"},
    "metod": {"stacionarnyj": "стационарный бутстрап"},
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
