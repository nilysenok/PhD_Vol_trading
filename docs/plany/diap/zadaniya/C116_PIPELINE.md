# C116. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c116_independent_*.py, tests/diap/test_c116_pipeline.py, свои GATES
и review. Автор пишет остальные новые c116_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c116_pipeline и c116_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,k=4),
callbacks, score_result как C114. k строго Python int 3,4,5.
metadata как C114, вместо h поле k. Названия C116:S5-1…S6-3,
C116:CTRL-S5/S6. Свои C110 prepare, контроли и финансы как C114,
две раздельные реализации точной арифметики и отложенного входа.
Никакого обучения. Оба пути начинают расчёт только внутри START.

- positions, ledger, source_native/common/calendar как C114.
  Ledger обязательные ticker bar timestamp old_x x delta_x fee
  price source_id reason cap как C114 (entry/cap). На ошибке
  c116_partial с доступными таблицами. Сохранить префикс при позднем
  повреждении как в C114, включая известные открытия < T ошибки.
- votes одна строка на каждое собственное cross_S5/S6 в окне
  и на сетке §2 (включая отказы и прогрев). Колонки в порядке
  ticker bar complete ready floor peers slower faster n a b hit first.
  complete bool положительная полная k+1, ready bool source_ready
  и A20/Q0 положительны, floor bool конечный Vbar20 и v≥Vbar20
  (независимо от ready). peers маска J, slower маска r_j<r_i
  (0 при неполной своей), faster маска r_j>1 (не зависит от своей).
  Во всех масках без i, младший бит AFLT, алфавит как C114.
  n,a,b попкаунты масок, включая отказы. hit итог до квоты,
  first после. Исходные индексы всех доступных рядов однозначны
  по (ticker,bar) в positions и временам s−10d с d=0..k.
- events точно как C114 для first (включая прогрев),
  source_id вида C116|S5|AFLT|2015-03-02T11:10:00|C116:S5-1|4.
- decisions как C114, одна source на first, selected строго bool
  после concat, reason selected/occupied_or_closed_day/warmup.
  Условие занятости на close бара события до open в тот же момент.
- orders для каждой selected ровно одна строка
  ticker source_id bar status open_bar. bar события, status один
  из filled/div/expired/pending. open_bar индекс первого подходящего
  открытия при filled или div, иначе −1. Если открытие отсутствует,
  expired при наблюдении времени ≥19:00, иначе pending. Граница
  наблюдения при отсутствии ошибки — max(vremya всех 17)+10 минут,
  при ошибке T самой ошибки. Не заглядывать вперёд при решении.
  Все целочисленные поля сохранять int, без concat с пустыми рядами.

c116_independent_fixtures.markets(cash=False) по API C114. Все шесть
центров должны войти и выйти, отдельно пустой сценарий. Нужны BOTH
по 8 вызовов /14 книг, 238 массивов, допуск 2e−12 по деньгам и
точные сигналы. Маркеры C116_BOTH_POSITIVE_PASS и C116_BOTH_CASH_PASS
по разу. Синтетика §5 FINAL, отрицательные повреждения после
переупаковки, проверка чтения без стратегии, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c116_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
