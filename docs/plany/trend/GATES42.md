# Гейты42 — объявлены 11.12.2026 02:02:21 MSK до счёта

G1 Три идеи и неизменные условия заранее.
CHECK: коммит карточки root до расчётов, сверка с историей до 41.
EXPECT: weekly structure / churn / retest различны; 12 dv + 12 raw,
17 тикеров; правило 41.1 dv-only сохранено. Нет новых источников
или просмотра новых ворот.
EVIDENCE: CLOSED: карточка/Л75/GATES42 commit5456a4350 до счёта42;
weekly structure/churn/retest,12dv+12raw,17тикеров,dv-only41.1.
/tmp/trend42_run/STATUS.md: запуск только после сигнала и frozen41.
Неоткрытые38/122 не участвовали.

G2 Синтетика, мутации и причинная недельная агрегация.
CHECK: pytest tests/test_trend_cel42.py -q и журнал мутаций.
EXPECT: все известные ответы; закрытые недели, пустая неделя,
warmup, фазовые счётчики и retest с правильным лагом; мутации найдены.
EVIDENCE: CLOSED (synthetic): собственный повтор дирижёра
/tmp/trend42_parent_synthetic.log:39passed,1deselected,
264warnings30.04s,exit0. Недельные/retest/churn knownanswers,
мутации /tmp/trend42_tests/final_mutations.log; deferred integration
сохранён как pendingG6,не отменён. После установки canonical41/42
включая оба fullcopy nodes:82 passed,1902 warnings,353.27s,exit0;
parent session3447,/tmp/trend4142_parent_canonical.log.

G3 Независимый симулятор и порча будущего.
CHECK: 17 тикеров, full/halves/next, полный симулятор кандидата
и future tampering.
EXPECT: прошлые P/G/C/E/M неизменны; retest не входит до reclaim;
нет переписанного ночного результата, сумма весов ≤1.
EVIDENCE: OPEN:0кандидатов,полный barsim24 и future-tampering не проводились.
Отрицательный аудит saved+metadata не заменяет G3. Отдельный parent
/tmp/trend_negative_sharpe/parent.log exit0 подтвердил42B60k2:
full1.046,h1=0.872,h2=1.346 по saved с фактической trainRF.

G4 Неизменность истории, схем и источников.
CHECK: byte prefix реестра, SHA старых parquet, 24 новых имени,
повторный append, git status запретных путей, Arrow-фильтры до чтения.
EXPECT: старое идентично; все 17 историй; нет heldout, новых источников
или данных после 2021.
EVIDENCE: CLOSED (TMP): parent42 result/log exit0;prefix2505 SHA
 dbac6214713f5db186b9c066fd76e53ed25774a58d9ca605ff6e0b570ebbfb52;
24append→2529 SHA eb08972f86fd68caab2544a6654b912c01d177b850f63e0911e4994628f73175.
6legacycontrolsclose/next exact,source394/trainfingerprint exact;
все24×17 saved покрыты Arrow2015-01-05≤date<2021-12-31;
новых источников/ворот/heldout нет. Позднее ROOT42 установлен guarded
writer2505→2529;95 файлов composition42 поверх41 сверены exit0,
ворота122/prefix121/layout сохранены. Исторический CAP121 не менялся.
PROVERKA4142_INTEGRATION.md и proverki/installed4142_result.json.

G5 Выбор dv по исходному критерию.
CHECK: независимая таблица orig17/calendar ret, контроль S4x,
лаги/мера/K; dv-only, У6/дубли/резерв, raw остаётся диагностикой.
EXPECT: 0 расхождений; строгие пороги не ослаблены; raw не кандидаты;
по одному dv на идею, максимум 3, без микропозиций ради mean17.
EVIDENCE: CLOSED (negative selection): /tmp/trend42_review/PROVERKA42.md,
/tmp/proverka42_parent_result.json/log exit0:0eligible dv,
maxerror4.5454555674950825e−9. Все24orig17/active/без<30,
точный контроль51.882352941176464,лаги/K и точные дубликаты сверены;
авторский named{} не использовался как доказательство. Raw не кандидаты.

G6 Полная интеграция.
CHECK: собственные --check и pytest tests/test_trend_*.py -q root
после финальных правок.
EXPECT: OK, 0 failed, 0 errors; дождались полного окончания;
тесты не ослаблялись.
EVIDENCE: PARTIAL/OPEN: ROOT41/42 установлены, parent CHECK exit0:
122 открытия,OK; /tmp/trend4142_parent_check.log. Canonical41/42
включая оба fullcopy:82 passed,353.27s,exit0. ROOT40 full14952 уже
завершён1694 passed/4 skipped; нового полного branch pytest после
установки41/42 ещё нет. G6 остаётся открыт до полного прогона.

G7 Передача, допуски и отчёт.
CHECK: допуск/пропуск коммитом до открытия, независимый повтор после;
ZHURNAL/CIKLY/PEREDACHA, счётчики/DSR/знак, обе меры, таблицы ≤60.
EXPECT: незакрытое названо; нет победы по active-only;
для формальной победы все 8 исходных целей, не объявлять OOS.
EVIDENCE: CLOSED (передача): сверены ZHURNAL/CIKLY/OTCHET40_42
и checkpoint PEREDACHA 11.12.2026 02:52 MSK; TMP2529 явно
не canonical. Счётчики 2609/121+2, DSR N123/N2732, знак105/136
совпадают с parent_final.log/result.json. Исходная мера 112,
legacy121, пределы аудитов, G14/G17/G73 и следующий шаг сохранены.
Таблицы не шире 50 знаков; новых открытий42 нет, пропуск/повтор
после открытия неприменимы. Transfer ready=false, G6 открыт.

G8 Frozen input и отсутствие результата42.
CHECK: cap42=121до122, snapshot canonical2481 против staged41=2505;
фиксация входного HEAD/SHA после интеграции до count42.
EXPECT: staged41 не объявлен каноническим; дизайн42 предшествовал
результату41; три идеи/12dv+12raw/dv-only strict не изменены;
до root сигнала и коммита рынка42 нет.
EVIDENCE: CLOSED (bounds): карточка5456a4350 предшествует запуску;
CAP42=121до122. /tmp/trend42_run/inputs.json фиксирует canonical2481
SHA715ae7b2… и staged41=2505 SHA dbac6214…; TMP41 не назван canonical.
Перед count42 отдельный сигнал,снимокsource394/контрольinput hashes;
/tmp/trend42_run/STATUS.md:24appendonce→2529,rootwrites0.
