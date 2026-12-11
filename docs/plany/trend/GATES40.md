# Проект гейтов 40

G1 Предрегистрация и три идеи.
CHECK: время коммита карточки раньше первого счёта; сверка журналов.
EXPECT: A/B/C независимые идеи, revisit назван; сетка 12 dv+12 raw;
неизвестные открытия 38 не использовались; orig17/calendarret сохранены.
EVIDENCE: CLOSED: карточка389ed7cb7 и уточнениеclock b9b06efe3 до счёта;
A/B/C(rank/SMA/gap),12dv+12raw; /tmp/trend40_run/STATUS.md,
inputs.json, frozenCAP121. Результатов38/122 при выборе не было.

G2 Синтетика и мутации.
CHECK: pytest tests/test_trend_cel40.py -q и журнал мутаций.
EXPECT: известные ответы A/B/C,все перечисленные мутации ловятся,
ни одно текущее H/L/C дня не входит в gap-фильтр,история полная.
EVIDENCE: CLOSED: собственный overlay40 —42passed,1deselected;
последние4 fixture-теста дирижёра passed16.55s. После всех правок
полный canonical `pytest tests/test_trend_*.py -q` завершён:
1694 passed,4 skipped,exit0,4378.94s; session14952,
/tmp/trend3840_full_pytest.log. Новые test40 включены в этот прогон.
Свидетельства мутаций: /tmp/trend40_tests/RESULT.md и FINAL_FIXTURE.md.

G3 Точный вход и отсутствие будущего.
CHECK: независимый симулятор 17 бумаг,full/обе половины/next,
внутридневная порча после t и проверка O_day timestamp.
EXPECT: состояние/веса/комиссии/дивиденды совпадают;нет утечки,
нет обнуления ночной позиции или ежедневной маски;веса≤1.
EVIDENCE: OPEN: независимый отрицательный отбор подтвердил0кандидатов;
полная торговая barsim24 и future-tampering не проводились.
PROVERKA40.md и /tmp/proverka40_parent_result.json (exit0)
не заменяют этот гейт причинности всех моделей.

G4 Append-only,полнота и запреты.
CHECK: byte prefix исходного reestr,старые parquet/hashes,gitstatus
запретныхпутей;24 новыхимени;ошибка повторного append.
EXPECT: старое идентично,24 входа×17 бумаг,обе половины покрыты;
нет новых источников/объёма/ворот/heldout/датпосле 2021.
EVIDENCE: CLOSED: независимый parent40 result: prefix2457 exact,
24append→2481; prefixSHA ccbe7dcf18c130435474af37f14e16a5ccbf468758bcd7c98d311a65dad25b77,
resultSHA715ae7b2bc8f82b6a08549cad99db60224837ea41c0d9fbc3de30fb9bced4e08.
Saved5legacycontrols SHA неизменны;365source hashes/41read-log
entries и Arrow-границы≤30.12.2021 проверены в PROVERKA40.md.
Повторный append защищён синтетикой; запретные git paths пусты.
Это не утверждение независимого пересчёта365вычислений.

G5 Выбор по исходному критерию.
CHECK: независимая таблица sidecar40,wr17 контрольS4x без округления,
calendarret,граф 2×2,Korig,У6/почтидубли и следующий кандидат.
EXPECT:0 расхождений;обе доли показаны;не больше 1 кандидата/идею;
победа только при 8 исходныхцелях,не по одному legacymera_k=0.
EVIDENCE: CLOSED: PROVERKA40.md; собственный повтор дирижёра exit0,
/tmp/proverka40_parent.log/result.json: eligible_dv0,
maxerror4.705881906374998e−9. Все12dv ниже точного контрольного
orig17=51.882352941176464; sidecar меры/K сверены. Raw не кандидаты,
overlap/резерв после пустого множества не запускаются.

G6 Интеграция без ослабления.
CHECK: python3 scripts/trend/cel.py --check;
python3 -m pytest tests/test_trend_*.py -q
EXPECT:OK;0failed/0errors,полного окончания дождались;
старые проверки/метрики/параметры не менялись.
EVIDENCE: CLOSED: ROOT40 --check дирижёра exit0,121 открытие,OK;
полный pytest session14952 завершён exit0:1694 passed,4 skipped,
4378.94s; /tmp/trend3840_full_pytest.log. После открытия122 CHECK
тоже exit0,122,OK (/tmp/trend122_check.log). Последующая test-only
bootstrap правка metadata3839 проверена отдельно:56passed1.67s;
торговый код ROOT40 не менялся. Интеграция41/42 остаётся отдельной.

G7 Передача, отчёт и открытие.
CHECK: допускающие отчёты и коммиты пропусков до открытий;
независимый пересчёт после, ZHURNAL/CIKLY/PEREDACHA,ширина≤60.
EXPECT: накопительные попытки/открытия/DSR/знак,две меры и ограничения,
отступления и следующий шаг сохранены;никаких объявлений независимой
проверки по периоду,который участвовал в выборе стратегии.
EVIDENCE: CLOSED (передача, не интеграция): сверены ZHURNAL/CIKLY,
OTCHET40_42.md и checkpoint PEREDACHA 11.12.2026 02:52 MSK.
Исходная мера 112 и legacy-мера 121 различены; 2609 попыток,
121+2 просмотра, DSR при N123/N2732, знак 105/136 и ограничения
сходятся с /tmp/trend4042_report/parent_final.log/result.json.
Таблицы новой передачи не шире 50 знаков. Новых открытий40 нет,
поэтому пропуск и пересчёт после открытия неприменимы; порядок
для будущего 38.C02 сохранён. Full pending и все G3/G6 открыты.
