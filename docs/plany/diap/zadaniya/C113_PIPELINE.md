# C113. Первая волна. До отдельного решения только синтетика

Только после квалификации чистых моделей, GATES до кода, не менять
предыдущие модули. Автор владеет общим хранением, reader, своим
pipeline. Независимая роль владеет новыми c113_independent*.py,
tests/diap/test_c113_pipeline.py, GATES и вердиктом. Перед кодом
согласовать API. Общие ETL, ставки, подготовка рынка, I/P/ST,
контрольный E, инфраструктура сохранения и проверки раскрываются.
Независимые источник, teacher, отбор, модель, исполнение, книга и
метрики. Личный повтор root и сверка SHA до разрешения истории.

## API

c113_pipeline.py и c113_independent_pipeline.py предоставляют
callbacks(full,standard,original,descriptors) -> словарь замыканий,
score_result(result,strategy) в формате C112. Порядок запуска
C113:CTRL-S5, C113:CTRL-S6 и C113:S5-1…S6-3. Контроли как C112.
central_result(market,name,*,cache=None,years=None), SourceCache()
для общего кэша своей роли, years по умолчанию годы календаря >=2015.
Политики используют свой C112 SourceCache с нативным C110 и
c110_execution.simulate или c110_independent_execution.simulate
с B0-S5/B0-S6 и admission_ready AND predicted_pass. Сохранить
исходные events до маски, прогноз всех допустимых возможностей,
итоговый intent, исполненные входы/выходы в ledger, полные позиции.
Три независимых книги, одинаковые cutoff. Запрос модели до первого
решения, всегда январь даже для позднего первого сигнала, июль только
при чистом январском COLD. ERROR терминален. Никаких формальных
подстановок, подмены холодного режима, сокращения 1000 или ранних
реальных вызовов. Ни один кэш не заполняется до START владельца.

В начале каждого среза support(rawbasket,strategy,cutoff) своего
листа. Только для новых selected собственного teacher на своём
T/entry/exit. Допустима эквивалентная обработка без повторного
prepare, если полная сверка подтверждает идентичность. Для z
сравнивать именно с первым source ID этой бумаги и этого бара.
c = (v4,d05,h,f), h от signal_start, не от закрытия. Y целое
из ticks. Уровень в X4 и Vbar20 вычисляются именно на BG баре.
Порядок срезов и целые снимки как C113_MODELS, lam100 shift=False.
Публикация JSON snapshot через json.dumps(sort_keys=True,separators
без пробелов, allow_nan=False). Допустим кэш score по cutoff,c,m.

## Обязательные таблицы primary

MONEY как C112, events исходные C112, ledger минимум ticker,
bar,timestamp,old_x,x,delta_x,fee,price,source_id,reason,cap.
source_native,source_common,source_calendar как C112 для C110
verify_source. metadata input_arrays,input_bar_inventory,
source_digest,policy_years,policy_id,fit_requests,trained_snapshots,
teacher_requests (число уникальных фактически посчитанных меток
общего снимка, не суммировать повторно), owner (первый центр).
Общий context_tables и rate_evidence своих старых ролей разрешены.
Сохранение голов и целых до любого pandas concat без потерь.
Каждая следующая таблица имеет колонки в указанном порядке.
Все временные значения ниже ISO строки Timestamp.isoformat().
Прочие ключи натуральных целых и флагов строгие int и bool.
Каждая таблица имеет объявленные поля также при 0 строк.

- snapshots: cutoff, payload (канонический JSON строки snapshot).
- background: id (ticker|startISO),ticker,start,entry,exit,end,
  c (4 бита строкой),z,Y,W,A (Y,W,A целые строки),
  x0,x1,x2,x3. Только union selected, без повторных строк.
- bg_days: id,day (ISO полночь),net,eksp,rf_cost,excess.
  Каждый полный финансовый день учтён, обе комиссии в net.
- predictions: ticker,source_id,bar,at (ISO signal_time),c,
  cutoff,mean,ratio,admitted,intent. По всем native events.
  Для warmup/неadmission поля c,cutoff,mean,ratio пустые строки,
  admitted и intent False. Если COLD есть c и cutoff, mean/ratio
  пустые. Для VALID дроби строго str(Fraction). intent учитывает
  занятость/exitday до входа. Привязка entry/cap по source_id.
- metadata.support_counts список словарей counts в порядке cutoff.

## Синтетическая волна

Jan и cold-only July, ERROR, sparse и allcash, weekend, v0, gap,
fee/DPS/rate, complete rows/future masking, occupied/exitday, models
и журнал. На первом этапе живые синтетические данные для каждой
роли с минимум 1000 уникальными доступными BG и входами всех 6.
Положительная выборка строится под механику (включая ночной рост
с положительными датами), без подмены source, исполнений и учителя.
Фикстуры checker в c113_independent_fixtures.py. Оба расчёта
по 8/14 сохранить до сравнения. Проверить 238 массивов позиций,
денежные значения abs<=2e-12, снимки/состояния/решения точно,
повреждение таблиц и привязок. Отдельный собственный тест reader.
Только синтетические данные. Решение о реальных ценах отдельно.
