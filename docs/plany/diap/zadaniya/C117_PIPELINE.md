# C117. Реализация на сгенерированных рядах

Сначала сверить FINAL и подтвердить API. Проверяющий пишет
c117_independent_*.py, tests/diap/test_c117_pipeline.py, свои GATES
и review. Автор пишет остальные новые c117_*.py, stage/saved/proof,
свои GATES. Никаких реальных данных, R/V и изменений старых модулей.

c117_pipeline и c117_independent_pipeline экспортируют SourceCache,
central_result(market,name,*,cache=None,years=None,q=(0,1)),
callbacks, score_result как C114. q строго пара Python int,
одна из (0,1),(-1,10),(1,10). metadata как C114, вместо h поле q
в виде списка. Названия C117:S5-1…S6-3, C117:CTRL-S5/S6.
Свои C110 prepare и generate, свои B0 и финансы как C114,
две раздельные реализации точной арифметики. Никакого обучения.

Связанные таблицы каждой первичной книги
- positions, ledger, source_native/common/calendar, decisions,
  cancellations и прочие денежные таблицы как C114. На ошибке
  c117_partial с доступными таблицами. Сохранить префикс при позднем
  повреждении как в C114. Механика допуска доступна только при T.
- sources как C110 EVENT_COLUMNS с исходными B0 ID, в том числе
  x0..3, b0..3 и reason ready/window/NO_FEATURE. Общий формат
  публикации при собственных вычислениях каждой роли. Сохранить
  каждый ПЕРВЫЙ квалифицированный пробой, включая время вне окна.
- evening со столбцами ticker source_id bar end_bar reason stats
  admitted по одному ряду на каждый sources, тот же B0 ID и bar.
  Если нет допуска C110, reason совпадает с исходным, end_bar=-1.
  Иначе если нет точного финального бара, reason missing, end_bar=-1.
  При v0 reason zero, менее 2 цен для H1 или 3 для H2/H3 short. В этих двух случаях end_bar
  индекс 17:40. Во всех отказах выше stats пустая строка и admitted
  False. При наличии полной выборки reason accepted или rejected,
  admitted булево, end_bar индекс 17:40, stats — канонический JSON
  без пробелов, ключи по алфавиту. Ключ bars содержит список int
  индексов в raw по времени от e до 17:40 включительно для v>0.
  Ключи M,S — строки str(Fraction(...)) для знаменателя и числителя,
  prices — список строк float.hex(p_j), weights — строк float.hex(v_j).
  При M=0 и достаточном числе точек reason empty, stats ПОЛНЫЙ,
  admitted False. Короткий ряд short оставляет stats пустым.
  Общая схема ключей M,S,bars,prices,weights. Проверяющий делает
  независимую прямую сумму по парам и тройкам точными целыми
  (допустима нормировка к общему знаменателю, без float-умножений).
  Один закэшированный подсчёт на источник возможен только после START.
- events точно как C114 для всех admitted (включая прогрев),
  bar и signal_start по 17:40, signal_time=T, исходные L_star,Q0.
  source_id вида C117|S5|AFLT|2015-03-02T17:50:00|C117:S5-1|0/1.
  Далее решения и отмены как C114, без замены источника.

Сгенерированные c117_independent_fixtures.markets(cash=False)
по API C114. Все шесть центров должны реально входить и выходить,
также отдельный пустой сценарий. Нужны BOTH по 8 вызовов /14 книг,
238 массивов, допуск 2e−12 по деньгам и точные научные следы.
Маркеры C117_BOTH_POSITIVE_PASS и C117_BOTH_CASH_PASS по разу.
Синтетика §5 FINAL, отрицательные повреждения после переупаковки,
проверка чтения без финансового прогона, START/PARTIAL_TRACE/ERROR.
Два полных CHECK через c117_proof.py, свой каталог на роль.
Никакой истории до commit и отдельного решения.
