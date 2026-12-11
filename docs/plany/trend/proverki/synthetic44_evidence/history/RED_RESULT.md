# Unit44.1: четыре поведенческих RED подтверждены

Проверка старого source выполнена до новой unit-реализации. Команда:

```sh
UNIT44_SOURCE=/tmp/test44/frozen11 python3 -m pytest \
  /tmp/test44/test_trend_cel44_unit_behavior.py \
  -q --basetemp=/tmp/test44_red_unit_tmp
```

Session3141, terminal exit1, четыре failed за1,76s — ожидаемый RED.
Collection/import/fixture ошибок нет, новый UNIT-модуль не импортировался.
ROOT43 full53691 работал отдельно; одновременно был только один наш CPU.

Известные ответы и реальные причины:

- scores44 сохранил IRAO в ранге с finite score0,75 при mixed-unit
  level-window. Требовалось исключение до percentile composition.
- phase_result сохранил `[True,True,True]` вместо `[True,False,False]`
  при frozenF до границы и post-unit close. Не сработал phase latch.
- positions25 не поднял ValueError при подтверждённой selected holding
  до границы. Precondition реальной pre-gap позиции прошёл. Вызова M
  не было: это отсутствие обязательного отказа ДО денежных расчётов.
- diagnostics передал removed-позицию с удержанным cross-unit leg
  в M.bar_series. Spy остановил его assertion, а не вычислил ложный PnL.

Источники теста — синтетические OHLC17 и zero-rate, с явно поданным
нефильтрованным сигналом IRAO. Ранги/WPA/abs/allocator денежного случая
не подменялись. Рыночные loaders, новые данные44 и heldout не читались.
Научных44 попыток/моделей0; это отдельный execution receipt тестировщика.

SHA256:

- test: `587842794f14fd1358179fa005302f284be39010da5e430d66651d94156a9150`.
- fixture: `7e1b3a54479fe6742bdaa649243963f31b958afdbfaa82f9032c8f277724c092`.
- log: `58d9b588cebd59975710a4bd590ef86b47bf8c09ac806d2a6bacaa9b97a56f97`.
- old source manifest: `873b8e7bc1f1b355fb65e4a744dd4ce491e27dc616bb6707322c2f2ccc2242fa`.
- old patch: `3a14b0e1588af0d1e5b7e76a59e8387f7d1b0fd4c876cdaa4ab676f5dd19baa9`.

frozen11 — byte-exact копия этих старых11 модулей, cmp11exit0 до RED.
Исходники44/ROOT/старые tests не исправлялись тестировщиком. Автору
переданы точные четыре причины; условие root для начала unit-code
выполнено. GREEN ещё НЕ разрешён: нужен новый freeze и отдельный GO.
Original fullcopy44 не меняется и остаётся deferred до интеграции.
