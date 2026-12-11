# Frozen PRECOUNT43A — data-only, до реального запуска

Статус: подготовка. Никаких реальных данных этим пакетом ещё не прочитано;
нужны независимый review и отдельный GO родителя. Это не торговый smoke,
не 24 попытки, не reference-grid и не открытие ворот.

Пререгистрация cbfd17598, card SHA
564e2eea59aee8266c121a52a558249520540b61ad1ef47a00a22805077d07eb.
Source43 implementation.patch SHA
e98021cbf672bf2154f6309dfcbf9dbd6b1c37adf4eff505407061fd0d2c9739.
Исторический CAP43=121; текущие ROOT2529/gate122 сохраняются побайтно.

## Один будущий запуск

precount43.py без --go только печатает PLAN ONLY, без импортов cel/numpy/pandas.
--go требует точный SHA MANIFEST.json; result/ создаётся exclusively и запрещает
повтор. Один процесс, никаких subprocess/моделей/генераторов. Предварительная
и заключительная проверки SHA всех frozen source, registry, gate, карточки,
harness и плана; любой дрейф — BLOCKED. ROOT не получает никаких записей.
Audit hook разрешает записи только в изолированный result/; bytecode выключен.
Результат и traceback сохраняются в result/result.json, ошибка не подавляется.

## Чтения и provenance

Только три штатных parquet: HOURLY, RATE_MACRO, IMOEX. pd.read_parquet wrapper
проверяет каждую DNF-ветвь ДО вызова Arrow: date/datetime/begin <2021-12-31
или <=2021-12-30. После чтения проверяется фактическая граница и отсутствие
NaT. Unbounded OR, неизвестный путь или иной parquet — отказ. Schema читается
как metadata перед table; никаких unbounded head/table. Полные физические
parquet не хэшируются: в них есть запрещённое будущее. В JSON идут путь,
размер, schema SHA и hash только материализованного bounded dataframe.
Не читаются daily-файл, gate-стратегии, heldout, kr_diss или результаты моделей.

Дивидендный CSV штатно потоково режется по record_date <=30.12.2021 ДО
парсинга суммы/прочих полей будущей строки. Независимый такой же срез
сверяет все accepted/quarantined flags, gross, UNIT_FIX и готовый старый svod.
CSV с отсутствующей датой/суммой/неfinite/пустой свод — отказ, не D0.
Отсутствующее принятое событие означает D0 только по прежнему допущению
источника, а не вновь доказанную полноту событий. Пропущенная котировка
никогда не означает D0 или валидный reference-интервал.

Единственное заранее объявленное исключение к периоду — НЕ ценовой
metadata anchor corporate_actions.csv: VTBR/2024-07-15/provider_adjusted,
5000:1. Это существующая UNIT_FIX, не новая будущая цена/выплата. Прочие
будущие строки не сохраняются; train corporate metadata идёт в отчёт для
ручного принятия provenance. Если это исключение не принято родителем,
GO не выдаётся: фиктивного unit-proof не будет.

## Наличие OHLC и денежная книга

Фиксированы ровно17 прежних тикеров. Проверяются duplicate H1 timestamps,
фактические finite/positive OHLC и low<=open,close<=high. Старый D3 строит
тот же рынок из H1; D-close сверяется с последним H1 только реально
наблюдённого дня. Presence строится из H1 days, не из заполненной дневной
матрицы. Таблица17 показывает фактические/пропущенные дни. Любой missing
тикер блокирует data gate; неполный общий день делает оба прилегающих
интервала неизвестными. Не сжимаем календарь, не делаем mean16/ffill quotes.

Прежние read_svod → events_by_ticker → with_dividends(False) сохраняются.
Независимая сверка gross_source×old_unit один раз; у VTBR до anchor ×5000,
затем ×0.87 один раз. REF.validate_cash_book проверяет старые даты gap и
полный netcash массив в D/H1/H4, неизменность OHLC и PLAUS старой книги.
Одновременные выплаты суммируются старым np.add.at. Нет нового split-adjust,
налога, размеров позиции или повторного D. Не проверяем равенство разных
конвенций реинвестирования. Не вызываем reference_arrays/build_reference,
excess_flags, grid/run/select/wides/positions/metr/Sharpe/доходность/дневнойTR.

## Ставка и итог

Источник A — исходный effective-key-rate RATE_MACRO/value/100 из D.read_rate,
как прежний сигнал ставки. Это не kr_diss прежнего отчётного gate Sharpe.
Сверяется исходный asof schedule с календарным продолжением до30.12.2021,
включая выходные. Никакого восстановления изменений из торговых дней,
future backfill или отсутствующего prior rate. Формула Sharpe не затронута.

Успех механических сверок: mechanical_checks_passed=true, но статус
BLOCKED_PENDING_PARENT_UNIT_PROVENANCE_REVIEW, trading_authorized=false,
models_executed=0,new_attempts=0. Это не новая внешняя сертификация полноты
поставщика или всех корпоративных действий. Родитель принимает provenance,
train corporate metadata и безопасный старый договор отдельно; при любой
необъяснённой единице/денежном несоответствии — BLOCKED до решения.
Нет автоматического перехода к торговому smoke или сетке43.

Даже при exact cash/rate сверках каждый перечисленный train corporate action
остаётся pending до явного принятия родителем старого provider-unit evidence.
Внутренняя согласованность не повышает неподтверждённую единицу до PASS.

## Provenance pin без чтения будущих сумм

Полный checksum CSV/dividend/corporate не берём: это хэширование будущих
строк целиком. Вместо него — отдельные bounded source-book/corporate SHA
(только train rows и разрешённый один VTBR anchor) в JSON. Для обоих CSV и
трёх parquet stat(size,mtime_ns,ctime_ns,inode,device) фиксируется до любых
загрузок и сверяется после всех сверок; parquet также проверяется вокруг
каждого чтения. Изменение — fail mixed-provenance, не PASS. Это ограничение
не является полной криптографической сертификацией физического источника.
Старое текстовое свидетельство div_vtbr_popravka.md включено в frozen SHA
целиком: это существующий документ о старом договоре, не рыночный ряд.
