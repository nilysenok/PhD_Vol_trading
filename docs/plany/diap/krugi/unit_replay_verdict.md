# Fixed replay18: независимый проверяющий

Передача: полный own исторический20-call пересчёт ещё не разрешён
и не запускался. Ни результаты unit replay, ни достижения целей
не заявляются. Pre-run GO после коммита frozen JSON/кода/уточнений
и отдельного разрешения parent; ворота/V этим не разрешаются.

Последний личный CHECK:
`python3 -m pytest tests/diap/test_unit_replay_adapter.py -q`
105passed in2.41s,exit0.
`python3 docs/plany/diap/krugi/unit_replay_reproduce.py --prepare`
PREPARE PASS:18distinct,35sourceSHA,historical_calls0;
descriptorSHA d9ba07f9f1fd4ac1979202d832289a0b559065c8d2e3e24ac80343d1c942b680.

Собственные входы проверки: OHLCV, фиксированные18ID/параметры,
unitfacts. Собственные18сигналов/позиций используют прежние
независимые C100/C101/C102 определения; новый C102 real-state loop
стартует плоским2015 при полном2014indicator context.
Для C100/101 маска сигнала применяется ДО execute. Раннийvirtual
carry не наследуется; новый2015сигнал начинает новую кампанию.

Синтетика покрывает все18author paths, будущую порчу для18,
unit-prefix/turnover/div-price/экономическийgap, отсутствие
doubleadjustment, partialfees/dividend/net/целую серию, frozen
кампанию и fresh2015, pre-execute маску, weighted childW5,
aggregate netting и causalcut; также START/error/interrupt/fsync,
сохранение прежнего успеха, outputguards/prepare/boundedloader.
Действительные мутации samebar/postmask/W5aggregate/doubleunit/fees
ловятся; подмены frozenID/параметров/source/controls/goals отвергаются.
Два synthetic end-to-end сравнивают сохраняемые author/own артефакты
и ловят фактическую порчу позы. Mocked main подтверждает ровно
20START/20SUCCESS,10строк на стратегию,18distinct+2контроля.

Обнаруженные pre-run проблемы: неточные humanlabels исправлены
автором без изменения формул; отсутствие exactcontrol validation
закрыто accepted_controls+controls_sha256. GoalCSVSHA/values,
actionfacts и acceptedRAW metadataSHA фиксируются до истории.
Свои ранние ошибки fixture ожиданий/схемы mock-журнала исправлены
по исходному контракту; производственных расчётов при них не было.

Граница независимости СОГЛАСОВАНА parent до истории:
shared bounded STANDARD loader/unitadapter/P и frozen legacyE
component signals/positions двух контролей. Полная независимость
legacyE не заявляется. Их causalcut, денежная книга/комиссии,
взвешенные childtrades/W5 и reconciliation реализованы отдельно.
Основной netfees — aggregate; W5 S5 — childtrades с долями.
Взаимозачёт комиссий сверяется явным тождеством, не замалчивается.

Own runner сохраняет20отдельныхattempt_id/START/outcomes и
артефакты; read-only авторский ответ открывается после собственных
вычислений. Сравниваются все bar timestamps/poz, C100/101сигналы,
C102ledger/campaign cap/entry, дни/серии, controlcomponent paths,
6метрик/7лет/R1/R2/W5/мера/отставания и rightmarks.
Selected input hashes должны совпасть; исходники/source closure
и own market повторно проверяются после вычислений.

Parent повторяет оба CHECK. После разрешения:
`python3 docs/plany/diap/krugi/unit_replay_reproduce.py --run --out data/run/diap_unit_replay_author_01`
Позже, только по отдельному разрешению и свободному слоту:
`python3 docs/plany/diap/krugi/unit_replay_independent.py --author data/run/diap_unit_replay_author_01/result.json --out data/run/diap_unit_replay_independent_01`
Оба каталога должны быть новыми. История не скрывается под --check.

Гейты закрыты3из4; G4 ожидает разрешённой истории. Старые
JSON/OOS/39открытий/движок/C103 не менялись проверяющим.
