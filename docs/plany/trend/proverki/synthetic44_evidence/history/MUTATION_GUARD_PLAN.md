# Protocol-only postload mutation checks, до исполнения

Root отдельный GO, source NaT freeze04eb7e84. Только in-memory синтетика,
без loader, реальной модели44 и ROOT правок. Existing guards не monkeypatch.

1. Создать actual development_ledger44 от known_bundle и fixedreportRF;
   изменить один known used idx. Direct assert_inputs должен ValueError.
2. То же изменение после ledger construction, до run_krug44:
   настоящий before-reference guard должен остановить раньше fake producer;
   started/completed отсутствуют, попыток0.
3. Изменить known used idx внутри fake reference producer:
   настоящий before-descriptor guard должен остановить ДО started/fullpoint;
   только reference вызван, попыток0.
4. Изменить known used idx внутри fake fullpoint producer. Подставить только
   финансовые продукты и их summarizers/diagnostics для достижения настоящего
   after-model guard. Guard должен ValueError до completed/следующей точки;
   ровно один started/fullpoint, завершений0. Денежных моделей не считается.

run_krug44 возвращает таблицу лишь после всей сетки. Во всех STOP test return
не получен и caller append не вызван; никакие CSV append writers не подменять.
Ledger JSONL append-only prefix сохранён; stopped-beforestarted не объявляет
ещё не начатые точки попытками. Metadata mutation не денежный UnitPricingError,
поэтому blocked_unit не выдумывается: сохраняется незавершённый started receipt.
Такой протокольный fake-producer test не заменяет scientific barsim/fullcopy.
