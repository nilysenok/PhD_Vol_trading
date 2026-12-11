# Подготовка отдельного отчёта 122 — запуск запрещён до go

Прочитаны PROVERKA122.md и сохранённый proverka122_result.json.
Первичный критерий — original mean17; ожидаемая мера 0.75501465%,
S4 wr = 51.80588235294118%. Это ожидание из независимого акта,
а не результат подготовленного helper: он ещё не запускался.
Старый OTCHET40_42.md не переписывается.

После явного разрешения — один последовательный read-only процесс:

    PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/trend122_report/cache python3 /tmp/trend122_report/report122.py --pending-registry /tmp/trend42_run/docs/plany/trend/cel/reestr.csv > /tmp/trend122_report/run.log 2>&1

Входы: metadata 122 открытий, canonical и явный pending2529 реестры,
saved vorota/122/main/base/zach, точные уже открытые EXD-двойники
только при совпадении обоих stem; saved daily разработки той же точки;
прежняя ставка диссертации из сохранённых daily CSV и train RF.
Нет --vorota, read_bars, Bundle или симуляции; нет heldout.
Штатные rate APIs не подменяют формулу или исторический источник.

Используются existing APIs cel_celi17.load_pairs/best_pair/measure/level,
cel_itog_lib.load_pair/period_rows/port_series/dsr,
cel_itog3_calc.values_without, cel_itog3_dev.dev_point/expo_by_period,
cel_wrt.wr_pair, cel_metr.ticker_rows,
cel_svod.attempts_table/sign_rows. Чтение BD — только read_bd CSV;
генератор opening_rows/save_extra не вызывается.

До вычислений сверяются audit JSON SHA d5351ab8… и его имена,
pending SHA eb08972f…; pending обязан быть байтовым продолжением root.
Root теперь canonical2529: helper требует ровно этот снимок,
его exact byte-prefix с pending2529 означает идентичность файлов.
При иной истории — остановка, не автоматическая подмена ожиданий.
Проверяются 48 строк кругов41/42, попытки2529+80=2609,
122 номерных открытия+2 старых просмотра=124; полный N2733.
Два просмотра не реконструируются и не дописываются в дисперсию.
LegacyN122/2731 и дисперсия разных точек показываются рядом.
Знак разработки/отбора пересчитывается по фактическим metadata.

Отчёт: шесть метрик плюс календарный Шарп, четыре отставания,
мера/планка; годовые Шарп/доходность/экспозиция, без2023, разработка,
raw-base, точная saved-zach атрибуция; exact EXD либо явно отсутствует.
Все разрезы меры используют mean17, в том числе без2023.
2026 ограничен03.02; доходность короткого периода не годовая.

Для WPA122 заново проверяются даты/scale/P/C/Ct/E/M и
Gmain-Gbase==saved zach.G. Только при подтверждении подпись credit-only;
иначе выводятся конкретные отличия и предел составного контраста.
Доказательство112 не переносится. EXD не получает отдельной планки.

До/после проверяются SHA root scripts, docs, CSV, audit, rate sources,
helper и всех потреблённых saved main/base/zach/dev/EXD parquet.
Helper локально оборачивает pd.read_parquet: разрешены только
точно перечисленные saved-файлы и прежний train rate файл.
Для всех saved ворот фильтр Arrow date<2026-02-04 добавлен ДО
чтения; для saved dev — date<2021-12-31. Другие parquet запрещены.
Обёртка сохраняет path/filters/first/last/rows в bounded_reads JSON,
проверяет непустые даты и last<cutoff. Train rate сохраняет свой
штатный Arrow-фильтр до конца разработки, тоже с lastdate assert.
Выходы только /tmp/trend122_report/result.json и REPORT.md, лог.
Таблицы ≤60; новый root-документ потребует отдельного сигнала.
При исключении traceback сохранить, остановиться до объяснения;
не запускать повторы или новые модели автоматически.
