# C131. API первой волны S6

К [проекту](../kartochki/C131.md) SHA256
1187c50ccf2af30578b0e75dcabe012f715e8938c85488e4102f0b35955f71b3.
Версии аналогов [контракта](revision_time_contract.md) 431eb9c3f750,
[решения](revision_time_resolution.md) 777083c6cecc,
[измерения](revision_time_stats.md) 8f8cdb8a00ef. Только договор.
Сериализация и выходы анализа отдельны.

## 1. Вызов в обеих ролях

c131_pipeline и c131_independent_pipeline экспортируют SourceCache(),
callbacks(full,standard,original,descriptors), central_result(market,name,
*,cache=None,years=None,offset=0), score_result(result,strategy).
Внешний драйвер получает descriptors через c110_stage.control_descriptors()
после разрешения, обе записи обязательны, в CTRL передаётся только
descriptors['S6']. На синтетике готовый словарь инъецируется.
callbacks возвращает упорядоченный словарь полных ID C131:{p}-S6
в порядке CTRL REF118 BASE LEFT RIGHT OLD DAY T, значения — функции
без аргументов. До их START нет подготовки признаков. Один кэш
чистых входов роли на серию. central_result только семь non-CTRL,
market=full, годы None выводятся из календаря начиная с 2015,
явные годы точно в том же порядке, уникальные int, в полной волне
2015…2021. offset только int 0, bool запрещён. Стратегия всегда S6.

result['views'][view] содержит market, tables, metadata. У CTRL
прежний result роли §3–4 контракта, включая верхние metadata
при наличии, четыре прежних view. У остальных только primary,
metadata ровно policy_id, offset, policy_years, input_arrays,
input_bar_inventory, source_digest, rate_view_id, rate_view_proof,
rate_evidence_schema по c128_pipeline и feature_version='C131:T-S6:1'.
score_result(result,'S6')
возвращает {view:metrics} с c128_stage.SCORES. Внешний stage
добавляет primary_screen только T. Вход analyse(saved_views)
строго {полный ID:{view:{tables,metadata,metrics}}} для своей роли
из всех проверенных сохранённых книг. tables={имя:DataFrame},
без market. Никаких дополнительных callback.

## 2. Таблицы

Логические схемы. В скобках ключ, затем остальные поля. Для
наследуемых таблиц сохранять оригинальный порядок колонок роли.
Индексы bar собственные raw от нуля данного view, до сортировки
событий. Даты и время datetime64[ns] без зоны, дата в полночь,
номера и маски int64, флаги bool, новые денежные поля float64,
категории строки. Сохранить схемы при нуле строк. Ключи уникальны.

```text
positions(ticker bar) vremya den open high low close volume div zapret_div i_setki i_dnya position
dni(ticker den) net eksp vhody oborot komissiya
rate(date) rate
source_calendar(date)
c105_rate_{base,adjusted}_{nominal,calendar}(date) nominal_rate
trades(trade_id) ticker vhod vyhod storona ves cena_vhoda cena_vyhoda barov rezultat prichina
best5_ranking = trades + rank removed
best5_selected = best5_ranking + deduction_day
best5_reduced_days = схема dni
```

Эти таблицы у всех. У CTRL сохранять прежние типы, позиции
и публичные дополнительные поля каждой роли по c112_book.control_result
и c109_independent_controls.control_result без потери auxiliary.
Сверять по фактическим ключам. У независимой CTRL календарь
дополнен cal и annual_rate, сверить с интервалами и rate.
У CTRL ledger(ticker bar) timestamp old_x x delta_x fee reason,
пустая events автора с unavailable_public_E_API, проверки с
ticker signal_time. Внутренние события E недоступны.

У семи primary дополнительно ровно следующие таблицы. Колонки
source_native в порядке ticker и c110_saved_source.NATIVE.
Формы crossings, evening, events, decisions, orders, ledger как
C118 и C116. Физический порядок колонок для них как в исходных
константах, сортировка по ticker,bar, дополнительно direction
у crossings, у evening по ticker,day. DAY оставляет crossings
и evening пустыми, REF118 пустую day_hours.

```text
source_native(ticker bar) vremya den decision_time R3 A14 Vbar20 previous_day_close Wstd zone previous_zone cross_S5 cross_S6 source_ready
source_common(ticker den) A20 Q0 A20_defined Q0_defined
crossings(ticker bar direction) level typical weight ready volume_ok qualified
evening(ticker day) end_bar reason stats admitted
events(ticker source_id) strategy bar signal_start signal_time signal_date admission_ready Q0 L_star reason
decisions(ticker source_id) bar decision_time action selected reason
orders(ticker source_id) bar status open_bar
ledger(ticker bar) timestamp old_x x delta_x fee price source_id reason cap
day_hours(ticker at) bar d1 d2 d3 d4 m_mask b_mask ready discount anchor reason
flags(ticker source_id) route g free occupied sold spent active
edges(ticker source_id) own_status legacy_status exit_status
```

## 3. Точная семантика

day_hours по всем тикерам на каждом буднем часу 11…16 в пределах
[min raw start группы,max raw start группы + 10 минут], с прогревом
и датами без баров, до первого τ включительно в каждой дате.
at время решения. d1…d4 как в §2 ответа, NaT при недостаче,
разрыв в днях из даты at минус dj. bar=−1 при отсутствии точного
[t−10,t). Индексы битов с младшего 1L 1T 1R 2L 2T 2R 3T 4T,
L/T/R означают t−1,t,t+1. Все биты M и b считать независимо
от готовности, при M=0 бит b=0 означает отсутствие наблюдения.
Первый reason по порядку missing, zero, cold, nonpositive, ready
для отсутствия бара, v0, прогрева индикаторов, неположительности
A14/Vbar20/A20/Q0 и готовности. Повреждение определённого уровня
ERROR. ready истинно только в последнем случае. discount=ready
и C≤Wstd−0,6·A14. anchor=discount и m_mask=255.

На каждый τ, включая отказ и прогрев, одна events с source_id
`C131|S6|{ticker}|{at.isoformat()}|DAY`, signal_start=at−10 минут,
signal_time=at, signal_date дата at, admission_ready=true,
L_star нижняя граница скидки, reason=day. Вечерние events только
принятые сырые сигналы C118 без изменения ID и полей.
На событие одна decisions и одна flags. route DAY или NIGHT.
g дневной фильтр §2 предложения, ночью true. До open occupied
позиция, sold продажа сегодня, spent принятая заявка сегодня,
active действующая заявка. free отрицание объединения этих флагов.
action=source. Первый reason warmup, filter при ¬g,
occupied_or_closed_day при occupied или sold, spent при spent
или active, selected иначе. selected=true только в последнем
случае. Никаких заявок до 2015. У flags и edges порядок событий.

На selected по одной orders и edges. bar индекс сигнала,
open_bar индекс первого допустимого открытия при filled или div,
иначе −1. own_status и legacy_status из filled/div/expired/pending
по §4 контракта. orders.status у REF118 legacy_status, у других
own_status. ledger только исполненные entry и cap, cap срок
по §3 ответа. exit_status=none без покупки, filled при продаже,
иначе pending при собственном крае ≥cap, mark до срока, включая
REF118. Восстановить из сохранённых данных задержку входа от
начала окна и от signal_time, log(open входа/close бара сигнала),
задержку продажи от cap, длительность между исполнениями. При
отсутствии соответствующих исполнений NA, отдельно цензура.

## 4. Отказ

При исключении non-CTRL повторно выбросить его с c131_partial
словарём готовых таблиц. Для ранней ошибки допустим пустой словарь.
При повреждении OHLCV обязательно сохранить девять таблиц
от crossings до edges включительно, пустые с полной схемой.
Атрибут исключения c131_partial_ticker — тикер
первого повреждения. c131_damage=(timestamp,phase,ticker,bar),
phase=0 ошибка закрытия, 1 открытия, минимум лексикографически.
При phase=1 включить закрытия, решения и истечения в timestamp,
при phase=0 только строго ранее. В обоих случаях исполнения
строго ранее. Не выводить недоступные будущие статусы, правую
границу обеих меток для partial взять timestamp при phase=1,
timestamp−1 нс при phase=0. До проверки partial сохранить имя, attempt_id, run_id,
provenance_sha256, ошибку и SHA. Проверить идентичность START,
терминала и ключей, маски, хронологию, связи приказов и исполнений,
отсутствие событий за границей. Partial не участвует в оценке.
На успехе сравнить все обязательные строки, индексы, статусы,
флаги, целые и NA точно, деньги по допуску контракта.
