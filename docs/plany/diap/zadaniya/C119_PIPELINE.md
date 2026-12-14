# C119. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c119_independent_*.py, tests/diap/test_c119_pipeline.py, свои GATES
и review. Автор пишет остальные новые c119_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c119_pipeline и c119_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,offset=0),
callbacks, score_result как C116. offset строго Python int −1/0/1,
это индекс соседа по возрастанию порога. metadata содержит
offset. Названия C119:S5-1…S6-3, C119:CTRL-S5/S6.
Свои C110 prepare, контроли, заявки и финансы как C116,
две раздельные реализации точной арифметики. Никакого обучения.

- positions, ledger, source_native/common/calendar как C116.
  На ошибке c119_partial с доступными таблицами. Сохранить префикс
  при позднем повреждении как в C116, включая открытия < T ошибки.
- Без crossings. Только evening, events и обычные решения/заявки.
- evening как C118, ticker day end_bar reason stats admitted,
  на каждую STANDARD дату с тем же горизонтом ошибки. Приоритет
  missing (нет 10:50 либо 17:40), zero (один из этих v=0),
  cold (нет готовности в двух точках), incomplete (только Б,
  нет своего positive-v 12:50), затем support (только Б n<8),
  broken (только В разрыв до завершения пары), rejected (нет
  условия механизма), guard (нет семейного уровня на 17:40
  или условия C≥L у В), accepted. admitted bool при accepted.
  end_bar индекс 17:40 либо −1. stats пустая строка только
  missing/zero/cold/incomplete. Иначе JSON sort_keys=True,
  без пробелов. Все индексы абсолютные raw int своей бумаги.
  A: R и G списки индексов восстановлений и срывов по времени,
  first первый индекс выполнения обоих условий или −1.
  Б: J список тикеров по алфавиту, a и b количества строго
  меньших отношений на 12:50 и 17:40, mid индекс своего 12:50.
  В: L строка float.hex уровня, pairs список завершённых
  эпизодов до двух, каждый [start,end,low,volume,tau], где
  start/end индексы, low строка float.hex(min close), volume
  str(Fraction), tau число 10-минутных интервалов (end-time
  минус start-time, делённое на 10 минут). При разрыве
  сохранять завершённые и не продолжать. Никаких иных ключей.
  До первой пары пропуск любого слота от 11:00 ломает В.
- events точно как C116 для admitted (включая прогрев),
  bar и signal_start по 17:40, signal_time=T, Q0 даты решения,
  L_star=семейный уровень 17:40. source_id вида
  C119|S5|AFLT|2015-03-02T17:50:00|C119:S5-1|0 (offset).
- decisions и orders строго C116, selected bool после concat,
  условия занятости на close бара события до open в тот же момент.
  Все целочисленные поля сохранять int, без concat с пустыми рядами.

c119_independent_fixtures.markets(cash=False) по API C116. Все шесть
центров должны войти и выйти, отдельно пустой сценарий. Нужны BOTH
по 8 вызовов /14 книг, 238 массивов, допуск 2e−12 по деньгам и
точные сигналы. Маркеры C119_BOTH_POSITIVE_PASS и C119_BOTH_CASH_PASS
по разу. Синтетика §4 FINAL, отрицательные повреждения после
переупаковки, проверка чтения без стратегии, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c119_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
