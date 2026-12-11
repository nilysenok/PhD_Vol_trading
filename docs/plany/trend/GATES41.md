# Гейты41 — объявлены 11.12.2026 01:35:44 MSK до счёта

G1 Карточка до счёта и три смысловые идеи.
CHECK: git commit карточки до первого счёта, сверка с журналом.
EXPECT: RSI/ускорение/внутридневное давление различны, нет новых
источников/ворот, неизвестные результаты 38 не использованы.
EVIDENCE: CLOSED: карточка2831ca9f4, amended dv-only6e87970ce до счёта;
RSI/ускорение/внутрисессионный спрос,12dv+12raw,CAP121.
Источник /tmp/trend41_run/STATUS.md,inputs.json,root git history.

G2 Синтетика и мутации.
CHECK: pytest tests/test_trend_cel41.py -q и журнал мутаций.
EXPECT:24 имени,3 графа degree2,все knownanswers и мутации обнаружены,
каждый фильтр меняет фазы/дни, а не только вес.
EVIDENCE: CLOSED (synthetic): python3 /tmp/trend41_tests/run_overlay.py;
собственный повтор /tmp/trend41_parent_synthetic.log:
41passed,1deselected,264warnings29.43s,exit0. Knownanswers,
мутации в /tmp/trend41_tests/mutation_final.log; deferred fullcopy
не выдаётся за проверенную интеграцию (G6). Дополнение после установки:
canonical41/42 вместе, включая оба fullcopy integration nodes:
82 passed,1902 warnings,353.27s,exit0; parent session3447,
/tmp/trend4142_parent_canonical.log. Это узкая группа, не весь pytest.

G3 Причинность и независимость.
CHECK: полный независимый симулятор кандидатов и future tampering.
EXPECT:17 бумаг,обе половины/next;до даты P/G/C/E/M exact;
индикаторы строго previousday,нет снятия ночной позиции.
EVIDENCE: OPEN:0кандидатов по независимому отрицательному аудиту;
полная barsim24 и future-tampering не проводились. Отдельно
/tmp/trend_negative_sharpe/parent.log exit0 подтвердил41C63q0:
Шарп full0.910,h1=0.569,h2=1.455 по saved и фактической trainRF;
это узкое дополнительное доказательство,не закрытие всей G3.

G4 Неизменность истории и запретных путей.
CHECK: prefix/хэши исходного реестра и старых parquet,git status,
новые 24 строки и отказ повторного append без записи.
EXPECT: старое идентично;нет heldout,данных после 2021,новых источников.
EVIDENCE: CLOSED (TMP): /tmp/proverka41_parent_result.json exit0:
prefix2481 SHA715ae7b2bc8f82b6a08549cad99db60224837ea41c0d9fbc3de30fb9bced4e08;
24append→2505 SHA dbac6214713f5db186b9c066fd76e53ed25774a58d9ca605ff6e0b570ebbfb52.
5savedcontrols неизменны,source383 и trainfingerprint exact;
Arrow read bounds≤30.12.2021. Первая fail-closed ошибка wrapper
на допустимой колонкеIMOEX begin описана STATUS; retry разрешён
после parent18guardgreen. История не переписывалась. Позднее ROOT41
установлен guarded writer2481→2505, затем ROOT42→2529;95 файлов
source/test/artifact/audit сверены в композиции42 поверх41,exit0.
Текущие ворота122 и prefix121 сохранены; CAP121 не переписан.
См. PROVERKA4142_INTEGRATION.md и proverki/installed4142_result.json.

G5 Исходный критерий отбора.
CHECK: независимая таблица orig17/calendarret,точный контрольS4x,
лаги/мера/K/допуск,У6/почтидубли и reserve.
EXPECT:0 расхождений;wr_tтолько рядом,непобеда поактивным;
не больше 1 кандидата наидею и 3 на круг.
EVIDENCE: CLOSED (negative selection): /tmp/trend41_review/PROVERKA41.md и
parent_result/log:0eligible dv,maxerror4.70587480094764e−9,
точный контроль51.882352941176464. Доли всех24 и исходные4lags/K
пересчитаны независимо; raw справочные по41.1,положительного допуска
нет. Доп.проверка SharpeC63q0 указана в G3.

G6 Полная интеграция.
CHECK: собственные --check и pytest tests/test_trend_*.py -q дирижёра.
EXPECT:OK,0failed,0errors;полное окончание после финальных правок,
тесты/существующая метрика не ослаблены и не заменены.
EVIDENCE: PARTIAL/OPEN: ROOT41/42 установлены; parent --check exit0,
122 открытия,OK (/tmp/trend4142_parent_check.log). Canonical41/42
включая оба fullcopy:82 passed,353.27s,exit0. Старый ROOT40 full14952
завершён1694 passed/4 skipped, но нового полного branch pytest после
установки41/42 ещё нет. Узкий прогон не закрывает literal full G6.

G7 Передача и отчёт.
CHECK: ZHURNAL/CIKLY/PEREDACHA,допуск и коммитдо каждого открытия,
независимый пересчёт после,таблицы≤60 знаков и накопительные числа.
EXPECT: обе меры и ограничения понятны,все 8 исходныхцелей для победы,
отступления и следующий шаг сохранены;никакого нового OOS обещания.
EVIDENCE: CLOSED (передача): сверены ZHURNAL/CIKLY/OTCHET40_42
и checkpoint PEREDACHA 11.12.2026 02:52 MSK. Сохранены TMP2505,
исходная мера 112 против legacy121, отсутствие победы и OOS,
2609 попыток с TMP42, 121+2 просмотра, DSR при N123/N2732,
знак 105/136; parent_final.log/result.json подтверждают числа.
Новые таблицы не шире 50 знаков. Открытий41 нет: пропуска и
повторы после них неприменимы. Transfer ready=false, G6 открыт.

G8 Frozen input bounds.
CHECK: сверить исторический cap121 (до122), снимок2457 production
и отдельно2481 /tmp40; разрешение root до рыночного счёта41.
EXPECT: новые результаты38/122 не участвуют; tmp40 не объявлен слитым;
входной снимок перед append явно зафиксирован; до сигнала рынка нет.
EVIDENCE: PARTIAL/pending: исторический frozenCAP41=121 подтверждён,
inputs.json фиксирует canonical2481 и TMP40=2481 byte-identical;
реальный run после отдельного сигнала,до него source/tests-only.
Начальный literal CHECK упоминает2457production; это более ранний
срез до ROOT40 integration,а фактический snapshot перед append41
уже2481. Факты сохранены без переписывания ожидания; полный literal
G8 до документальной сверки дирижёром не закрыт.
Дирижёр отдельно подтвердил pre-count сигнал41 с явным prefix2481
после интеграции40. Менялось место хранения уже посчитанных строк,
не сетка, данные или пороги. Это не новая предрегистрация задним числом.
