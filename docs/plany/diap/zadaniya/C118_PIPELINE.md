# C118. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c118_independent_*.py, tests/diap/test_c118_pipeline.py, свои GATES
и review. Автор пишет остальные новые c118_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c118_pipeline и c118_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,offset=0),
callbacks, score_result как C116. offset строго Python int −1/0/1,
это число шагов по 0,5 к центральному m. metadata вместо k содержит
offset. Названия C118:S5-1…S6-3, C118:CTRL-S5/S6.
Свои C110 prepare, контроли, заявки и финансы как C116,
две раздельные реализации точной арифметики. Никакого обучения.

- positions, ledger, source_native/common/calendar как C116.
  На ошибке c118_partial с доступными таблицами. Сохранить префикс
  при позднем повреждении как в C116, включая открытия < T ошибки.
- crossings одна строка на каждое пересечение верхней или нижней
  границы своей бумагой в окне и на сетке §2 (включая отказы).
  Колонки в порядке ticker bar direction level typical weight ready
  volume_ok qualified. direction ±1 int, level тип float X, typical
  p, weight v, ready bool source_ready и A20/Q0 положительны,
  volume_ok bool конечный Vbar20 и v≥m×Vbar20 при v>0
  (независимо от ready). qualified=ready and volume_ok.
- evening одна строка на каждую наблюдаемую STANDARD дату своей
  бумаги к 17:50 (включая прогрев). При ошибке решения T<badclose
  либо T≤badopen. Колонки ticker day end_bar reason stats admitted.
  day Timestamp midnight. end_bar индекс 17:40 (−1 если нет).
  Приоритет reason missing (нет бара), zero (v0), none (нет
  qualified), затем accepted/rejected. stats пустая строка для
  missing/zero/none. Иначе канонический JSON без пробелов,
  ключи по алфавиту. Ключ bars список raw int индексов qualified
  по времени. Ключи A,B,F строки str(Fraction(...)) точных сумм.
  Ключ z список float.hex(z_j) по bars. Больше ключей нет.
  admitted bool только при accepted.
- events точно как C116 для admitted (включая прогрев),
  bar и signal_start по 17:40, signal_time=T, Q0 даты решения,
  L_star=X последнего события. source_id вида
  C118|S5|AFLT|2015-03-02T17:50:00|C118:S5-1|0 (offset).
- decisions и orders строго C116, selected bool после concat,
  условия занятости на close бара события до open в тот же момент.
  Все целочисленные поля сохранять int, без concat с пустыми рядами.

c118_independent_fixtures.markets(cash=False) по API C116. Все шесть
центров должны войти и выйти, отдельно пустой сценарий. Нужны BOTH
по 8 вызовов /14 книг, 238 массивов, допуск 2e−12 по деньгам и
точные сигналы. Маркеры C118_BOTH_POSITIVE_PASS и C118_BOTH_CASH_PASS
по разу. Синтетика §5 FINAL, отрицательные повреждения после
переупаковки, проверка чтения без стратегии, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c118_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
