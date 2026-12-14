# C123. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c123_independent_*.py, tests/diap/test_c123_pipeline.py, свои GATES
и review. Автор пишет остальные новые c123_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c123_pipeline и c123_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,offset=0),
callbacks, score_result как C116. offset строго Python int −1/0/1,
это число шагов по 0,5 к центральному m. metadata вместо k содержит
offset. Названия C123:S5-1…S6-3, C123:CTRL-S5/S6.
Свои C110 prepare, контроли, заявки и финансы как C116,
две раздельные реализации точной арифметики. Никакого обучения.

- positions, ledger, source_native/common/calendar как C116.
  На ошибке c123_partial с доступными таблицами. Сохранить префикс
  при позднем повреждении как в C116, включая открытия < T ошибки.
- crossings одна строка на каждое положительное пересечение
  верхней границы в окне и на сетке §2, включая отказы и повторы.
  В порядке ticker bar level weight ready qualified chosen.
  bar исходный индекс int, level float L на e, weight float v,
  ready bool source_ready и A20/Q0 положительны, qualified это
  ready и v>0. chosen только первый qualified за дату.
- evening одна строка на каждую наблюдаемую STANDARD дату своей
  бумаги к 17:50 (включая прогрев). При ошибке решения T<badclose
  либо T≤badopen. Колонки ticker day end_bar reason stats admitted.
  day Timestamp midnight. end_bar индекс 17:40 (−1 если нет).
  Приоритет reason missing (нет бара), zero (v0), none (нет
  qualified), затем short при нехватке объёма с любой стороны,
  иначе accepted/rejected. stats пустая строка только для
  missing/zero/none. Иначе канонический JSON без пробелов,
  ключи по алфавиту. Ключ e номер выбранного raw бара int,
  Q точная масса. P,F два списка в порядке набора. Один элемент
  [bar,price,w], bar raw int, price строка float.hex(p), w точная
  использованная часть v. Оба блока до исчерпания или наполнения,
  включая неполные при short. Если полны оба блока, добавить
  ключи aP,bP,dP,aF,bF,dF,A,B с точными значениями из §3 все 8.
  При short эти ключи отсутствуют. Все точные значения и Q,w
  строки str(Fraction(...)). Других ключей нет.
  admitted bool только при accepted.
- events точно как C116 для admitted (включая прогрев),
  bar и signal_start по 17:40, signal_time=T, Q0 даты решения,
  L_star=L первого выбранного события. source_id вида
  C123|S5|AFLT|2015-03-02T17:50:00|C123:S5-1|0 (offset).
- decisions и orders строго C116, selected bool после concat,
  условия занятости на close бара события до open в тот же момент.
  Все целочисленные поля сохранять int, без concat с пустыми рядами.

c123_independent_fixtures.markets(cash=False) по API C116. Все шесть
центров должны войти и выйти, отдельно пустой сценарий. Нужны BOTH
по 8 вызовов /14 книг, 238 массивов, допуск 2e−12 по деньгам и
точные сигналы. Маркеры C123_BOTH_POSITIVE_PASS и C123_BOTH_CASH_PASS
по разу. Синтетика §4 FINAL, отрицательные повреждения после
переупаковки, проверка чтения без стратегии, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c123_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
