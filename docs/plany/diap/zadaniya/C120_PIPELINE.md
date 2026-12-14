# C120. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c120_independent_*.py, tests/diap/test_c120_pipeline.py, свои GATES
и review. Автор пишет остальные новые c120_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c120_pipeline и c120_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,offset=0),
callbacks, score_result как C116. offset строго Python int −1/0/1,
это индекс соседа по возрастанию порога. metadata содержит
offset. Названия C120:S5-1…S6-3, C120:CTRL-S5/S6.
Свои C110 prepare, контроли, заявки и финансы как C116,
две раздельные реализации точной арифметики. Никакого обучения.

- positions, ledger, source_native/common/calendar как C116.
  На ошибке c120_partial с доступными таблицами. Сохранить префикс
  при позднем повреждении как в C116, включая открытия < T ошибки.
- Без crossings. Только evening, events и обычные решения/заявки.
- evening как C118, ticker day end_bar reason stats admitted,
  на каждую STANDARD дату с тем же горизонтом ошибки. Приоритет
  missing (нет 10:50 либо 17:40), zero (один из этих v=0),
  cold (нет готовности в двух точках), incomplete (только А,
  отсутствует 17:20 или 17:30 с v>0), support (не хватает
  отобранных баров для механизма), rejected (механизм не выполнен),
  guard (семейное условие не выполнено), accepted.
  admitted bool при accepted. end_bar индекс 17:40 либо −1.
  stats пустая строка только missing/zero/cold/incomplete.
  Иначе JSON sort_keys=True без пробелов. Все индексы абсолютные
  raw int. Точные объёмы как str(Fraction(...)).
  А: bars список индексов top-k в порядке убывания объёма с
  разрешением равенств по времени (при support все имеющиеся),
  H строка float.hex уровня, при пустом списке H пустая строка.
  Б: bar индекс опорного бара либо −1. U,D,T точные строки
  объёмов, при bar=−1 все три "0".
  В: bars по порядку трёх частей, −1 если часть пуста.
  volumes три точных строки в том же порядке, "0" если нет.
  Никаких иных ключей. Пороги по offset=−1,0,1 у А k=2,3,4,
  у Б q=3/12,4/12,5/12, у В q=3/4,4/4,5/4.
- events точно как C116 для admitted (включая прогрев),
  bar и signal_start по 17:40, signal_time=T, Q0 даты решения,
  L_star=семейный уровень 17:40. source_id вида
  C120|S5|AFLT|2015-03-02T17:50:00|C120:S5-1|0 (offset).
- decisions и orders строго C116, selected bool после concat,
  условия занятости на close бара события до open в тот же момент.
  Все целочисленные поля сохранять int, без concat с пустыми рядами.

c120_independent_fixtures.markets(cash=False) по API C116. Все шесть
центров должны войти и выйти, отдельно пустой сценарий. Нужны BOTH
по 8 вызовов /14 книг, 238 массивов, допуск 2e−12 по деньгам и
точные сигналы. Маркеры C120_BOTH_POSITIVE_PASS и C120_BOTH_CASH_PASS
по разу. Синтетика §4 FINAL, отрицательные повреждения после
переупаковки, проверка чтения без стратегии, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c120_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
