# Хранение с круга 552: план без изменения рядов

15.12.2026. Только инженерная опись и план; код чтения/записи
не менялся. Прогнозные значения, потери и метрики не читались
и не пересчитывались. Старые файлы не удалялись и не менялись.
Граница перехода — 552+, не текущие 549–551. Свободное место
6,6 ГиБ взято из поручения, повторная проверка диска не делалась.

## Решение

Без изменения читателей допустим только новый lossless codec/
encoding при прежних 27 файлах и compact-v1. Вариант немедленно
совместим, но его выигрыш пока не измерен. ZSTD уже включён:
повторно «включить сжатие» недостаточно.

Для существенной экономии рекомендован отдельный compact-v2
с девятью контейнерами и двумя независимыми декодерами.
По размерам существующих сжатых колонок ориентир около
23.03 МиБ вместо 62,41 МиБ, до накладных расходов.
Это условная оценка, не измеренный результат нового кодека.
Она требует адаптации перечисленных ниже читателей. Выдавать
её за вариант без изменений чтения нельзя.

## Что занимает место

Прочитаны только footer/schema/stat файлов круга 546:
27 канонических Parquet, общий размер 62.411666 МиБ.
Наблюдения не материализовались. Все column chunks — ZSTD.
Физические типы: double, string, timestamp[ns], int64.
JSON, CSV, логи и временные файлы в этот размер не входят.
```text
Колонки                        Сжатые МиБ
rv, H152_P22, f_harj               20.437
x1, x2, x3                        20.455
b1, b2, b3                        6.687
B                                 6.888
три итоговых прогноза              6.812
ticker, date, tp, state             0.946
```

Цифры — сумма compressed_size из footer, не атрибуция потерь.
В нынешнем шаблоне X записывается одинаковым в трёх правилах,
а активный b равен одному общему вектору с нулями в остальных
координатах. Это видно в g005/независимых mixture/forecasts,
но для 552 каждая дедупликация обязана проверяться побитно.
Новые правила могут иметь разные X, b или маски: тогда хранить
отдельно, не объявлять их общими по названию.

## Вариант без изменения чтения

Сохранить compact-v1, имена 27 Parquet и 27 JSON, все типы,
порядок строк/колонок и KEEP. Меняется только writer-конфигурация:
проверить ZSTD уровня 9/15 и BYTE_STREAM_SPLIT для double.
Установленная PyArrow 21.0.0 поддерживает эти параметры.
Dictionary имеет приоритет над BYTE_STREAM_SPLIT: для выбранных
float-колонок его нужно отключить, а ticker/state и нулевые
колонки проверить отдельно. Не отключать статистики date/tp.

Ни float32, ни округление, ни усечение timestamp, ни пересчёт
B из прогноза и обратно не являются обещанной lossless-экономией.
Знак нуля, все float64-биты, null/NaN-маски и pandas-типы
должны сохраниться. Сжатие JSON/CSV или zip всей папки не
сокращает рабочий Parquet API и требует распаковки/нового reader.

Прогнозировать процент улучшения ZSTD/BSS по footer нельзя.
До перехода выбрать режим на фиксированной синтетике и измерить
байты/время/пик памяти; затем первый новый круг проверить точным
round-trip. Это инженерный выбор, без просмотра QLIKE и p.
Если объём не уменьшился, не приписывать ему вымышленную экономию.

## Почему v1 не позволяет просто выкинуть дубли

Оба compact519 требуют физический KEEP:
`ticker,date,tp,rv,state,H152_P22,f_harj,B` и текущий Hn_Pk.
Остальные anchor-колонки наследуются только из фиксированной
H152_P22 той же пары period,h. X и новые b в anchor не находятся.
Манифест v1 имеет точный набор полей, version=1, без маршрутов;
нельзя добавить ссылку на общий файл и сохранить старый декодер.

У v1 нельзя выбросить rv/f_harj/H152 из payload: это нарушает
KEEP и прямое column projection в DEEP/D0/бенчмарках.
Нельзя объединить три формулы и оставить всё как есть:
в бенчмарке требуется ровно одна колонка Hn*, B имеет разные
значения по правилам, а sparse b отличается по координатам.
Hardlink/alias одного bundle под тремя именами это не исправляет.

## Предлагаемая схема v2 с 552

* Девять физических контейнеров (period,h), только внутри круга.
  Anchor остаётся неизменной H152 той же пары. Межкруговых цепочек
  нет; full, T2019 и extended физически не подменяют друг друга.
* Контейнер содержит исходные ticker/date/tp в исходном порядке,
  побитно общие новые колонки один раз, а остальные с явными
  именами formula/column. Хранить каждый B и каждый прогноз.
  Общий b допустим только как точный alias/copy, не новая формула.
* 27 логических адресов Hn_Pk_period_hh сохраняются в манифесте.
  Декодер возвращает прежний полный DataFrame: имена, порядок,
  dtype, значения, маски. Старый v1 для n<=551 не изменяется.
* Отдельные production/independent реализации по одной письменной
  спецификации. Маршрут контейнера и anchor вычисляется из
  (n,period,h), не из произвольного пути JSON. При сбое v2 нет
  молчаливого отката на v1. Проверять version, SHA, schema,
  ключи, порядок, row count и закрытую границу 03.02.2026.
* Строгий logical hash исходной полной таблицы/колонок сохраняется
  до сокращения. Alias проверяет байты и null-маску обеих сторон.
  Точная независимая реконструкция остаётся обязательной.
  Проверка восстановленного H152 против того же anchor сама
  по себе не независима: нужны доверенный SHA базы и сравнение
  исходной полной колонки до сокращения с отдельной проверкой.
* API read(n,k,period,h,columns,filters) получает полный результат
  либо нужную проекцию, с теми же предикатами date/tp. Срез без
  2022 — фильтр full. Нельзя вычислять недостающие float через
  log/exp/деление ради экономии: это не побитовая реконструкция.

Оценка 23.03 МиБ использует одну копию X и b, все три B/H,
одну копию ключей и наследование неизменных контрольных колонок.
Это примерно 63% меньше текущих Parquet. Ожидать 23–30 МиБ
можно лишь при подтверждённой общности; безопасный fallback
сохраняет отдельные колонки и будет больше. Кодек/metadata нового
контейнера, дополнительные признаки 552 и журналы не учтены.
Промежуточный v2 с 27 физическими KEEP+H/B и девятью общими X/b
сохранил бы большинство raw readers, но дал бы лишь около
44 МиБ/круг и всё равно потребовал новый decoder/CHANNELS.

## Прямые читатели, обязательные поля

Пути ниже относительно `models_v2/gl3v/gibrid` (M),
`docs/plany/gibrid/proverka` (P), `g006/checks` (C).
Это все общие точки будущего pipeline, найденные в указанной
области. Исторические fixed-round readers отдельно учтены
полным статическим индексом ниже, но не массово переписываются.

* M/compact519.py: unpack/read/write/validate — весь schema,
  KEEP, anchor и SHA. P/compact519.py: независимый version=1,
  bounded_frame, исходные date/tp и физический row count.
* M/g005_outputs.py: run --check — полный p, точное чтение;
  M/round_batch.py: glob/guard/тест формата и незавершённый круг.
* M/deep_round.py:forecast и P/deep_round_audit.py:forecast —
  ticker,date,tp,rv,state,H152_P22,Hn; у независимого ещё f_harj.
* M/g006_dm.py и C/d0/audit.py:verify_inputs/main —
  ticker,date,tp,rv,f_harj,Hn; D0 требует filters по date/tp.
* M/krug36_38_bench.py и P/krug36_38_bench_audit.py — glob
  Hn*_full_hh.parquet, ровно один Hn*, ключи,rv,Hn.
* M/krug330_332.py и M/krug321_323.py — CHANNELS, x1..3,
  b1..3 у P22 (первый — три h, второй — h22). Собственные
  CHANNELS новых проверяющих получают те же поля декодером.
* M/review_t19.py — raw Parquet по REZ, не glob; ключи,rv,
  Hn и D для optional div_share. В нынешнем raw compact-v1 D
  может отсутствовать: поле div_share тогда молча не выводится.
  Это причина требовать полную логическую схему, не пересчёт
  старых review в рамках этой записки. P/review_audit.py уже
  направляет n>=519 в decoder.
* M/krug45_50_comparison.py уже вызывает compact519 при
  n>=519; нужны полная baseline и ключи/rv/Hn. Это не raw-safe
  возможность выкинуть inherited, а настоящий decoder-потребитель.
* P/krugi153_155.py:saved_frame/audit — decoder при n>=519;
  нужны все наследуемые baseline,baseline_reference,M,D,L,
  state,w,C и extra_columns. Не ограничиваться KEEP.
* P/krugi150_152.py:rmse_comparison/benchmark_tables —
  прямые Hn для произвольного n: ключи,rv,Hn; три закрытые
  компоненты/losses читаются отдельно, их формат не меняется.
* P/krugi159_161.py:retained_baseline — прямой Hn для n,
  нужны ticker,date,tp,rv,H152_P22. Anchor читается отдельно.
* M/paket_g005.py:build — прямые текущие Hn и полная таблица
  для вкладов/стратегий. Его store_table и P/paket_g005_*_audit.py
  читают также самостоятельные экспорты пакета; их не превращать
  в ссылки. Старые фиксированные пакеты остаются как есть.
* P/krug519.py и последующие krug5xx/krug54x/новые аудиторы:
  собственные saved читаются compact519; template 552 обязан
  использовать новый dispatcher, а не физический pd.read_parquet.
* g006/reserve/run_r1.py:panel и reserve/r9/run.py:load —
  raw T2019 h22 из roster: ticker,date,tp,rv,Hn, у опоры state.
  Текущие фиксированные 1053 процедуры и их файлы не менять.
  Если новая карточка расширит roster на 552+, loader обязан
  читать через version-dispatcher. R2–R7 читают ранние собственные
  кэши/компоненты; их физические экспорты не переводить в ссылки.
* Тесты test_compact519.py, test_compact519_audit.py,
  test_path519.py и их новый v2-набор проверяют и повреждают
  payload напрямую. Сохранить проверки v1, добавить v2 отдельно.

У CLI бенчмарка/сравнения сейчас range(...,552), т.е. 552 ещё
не разрешён. Продление choices — отдельная обычная правка
нового круга, не свидетельство совместимости формата.
При bundle необходимо заменить glob discovery и проверку
существования логического адреса. Простая подмена decoder
без этих точек недостаточна. Глобальный monkeypatch pandas
не нужен и скроет несовместимость.

## Приёмка и резерв

До реальных расчётов 552 зафиксировать техническую карточку,
формат и неизменность оценочного протокола. На синтетике
проверить оба независимых decoder, все периоды/горизонты,
column projection, masks, signed zero, NaN, константы,
неодинаковые X/b/ready и все отказы при повреждениях.
Затем новые writer/--check, бенчмарки, RMSE, DEEP, D0,
CHANNELS, review и пакет должны пройти теми же порогами.
Не пересохранять 519–551, не удалять старые ряды и не создавать
временный полный архив всей истории. Публиковать один готовый
контейнер атомарно, manifest/complete последними; пик места
оценивать с текущим набором, логами и независимой проверкой.

6,6 ГиБ / 62,4 МиБ = около 108 кругов только Parquet без резерва;
при 23–30 МиБ — около 225–293. Это арифметика ёмкости, не
обещание: CSV/D0/коэффициенты/логи и временные файлы занимают
место отдельно. При резерве 1 ГиБ эти числа соответственно
около 92 и 191–249. Реальный бюджет проверить перед внедрением.

## Полный статический индекс операторов чтения

Снимок HEAD `0ea80ed3d`. Просмотрены Python-файлы пяти корней
ниже, без запуска модулей. AST ищет прямые pd.read_parquet,
pq.read_table/ParquetFile/read_metadata, ds.dataset.
Файлов с этими операторами 446, различных строк вызовов 987.
Ошибок разбора 0. Одноимённые пользовательские
memory.dataset/mod.dataset не считаются Parquet I/O.

Дополнительно выполнен поиск ссылок gl3v_gibrid,
gl3v/gibrid, gl3v.gibrid и динамических krug_…parquet
по Python собственной копии, исключая .claude, data,
gl4/chapter4/holdout. Он добавил reserve и offers/opis_offers.py;
последний импортирует HTML disclosure helpers, не читает Parquet.
Иных внешних кандидатов этим поиском не найдено. Это проверенный
статический охват, не доказательство отсутствия динамических
маршрутов, построенных без этих строк.

В индекс включены fixed-round readers, raw-входы, пакеты
и синтетика. Не каждый из них способен открыть 552: общие
future-reader точки выделены выше. Исторический код не меняется.
Операторы с несколькими вызовами на одной строке показаны
одной позицией; путь ниже относителен соответствующему корню.

### models_v2/gl3v/gibrid (160 файлов)

```text
calendar72.py:41 ; carry506.py:43 ; channels315.py:20 ; chtenie.py:32
compact519.py:31 ; coverage273.py:30 ; deep_round.py:55 ; div_dop.py:90,147
div_polnyj_tabl.py:28 ; envelope180.py:32 ; flow530.py:20 ; g005_outputs.py:69
g006_dm.py:67 ; krug1.py:69,187,212 ; krug108_110.py:38,59 ; krug10_g10.py:120
krug111_113.py:45 ; krug117_119.py:19 ; krug11_g11.py:95,108 ; krug120_122.py:29,55
krug12_g12.py:29,124,137 ; krug132_134.py:18 ; krug135_137.py:27,39 ; krug138_140.py:32
krug13_g13.py:125 ; krug141_143.py:35,58 ; krug14_g14.py:130,142 ; krug150_152.py:18,24
krug156_158.py:28 ; krug159_161.py:13 ; krug15_g15.py:118 ; krug165_167.py:17
krug16_a.py:136 ; krug16_b.py:159 ; krug17_a.py:129,145 ; krug17_ab_tabl.py:47
krug17_v.py:78,83,99 ; krug183_185.py:30 ; krug186_188.py:26 ; krug18_a.py:102,123
krug18_bvg.py:124,136 ; krug192_194.py:39 ; krug19_ab.py:87,206 ; krug19_v.py:130,142
krug204_206.py:41 ; krug207_209.py:44 ; krug20_a.py:85,97 ; krug20_bvg.py:120
krug21.py:160 ; krug22.py:162,174 ; krug23.py:24,32,63 ; krug24.py:28,29
krug24_otchet.py:77 ; krug25.py:122 ; krug25_core.py:63 ; krug27.py:27
krug270_272.py:28 ; krug273_275.py:35 ; krug27_vybor.py:25 ; krug28.py:142,149
krug285_287.py:29 ; krug28_core.py:19 ; krug2_kalibr.py:34,234 ; krug2_pul.py:27,131
krug2_sved.py:38,55,110,128,257 ; krug30.py:102 ; krug309_311.py:19 ; krug31.py:102
krug32.py:108 ; krug321_323.py:62 ; krug324_326.py:81 ; krug327_329.py:80
krug33.py:106 ; krug330_332.py:68 ; krug336_338.py:79 ; krug34.py:106
krug342_344.py:32 ; krug35.py:106 ; krug351_353.py:35 ; krug354_356.py:52
krug36.py:40 ; krug363_365.py:53 ; krug36_38_bench.py:17 ; krug36_38_extended.py:22,70
krug36_core.py:27 ; krug37.py:40 ; krug38.py:43 ; krug38_diagnostic.py:21
krug396_398.py:35 ; krug39_41.py:31 ; krug39_41_core.py:30 ; krug3_e.py:31,37,215
krug3_g3.py:81,132,185 ; krug405_407.py:40 ; krug408_410.py:52 ; krug411_413.py:62
krug423_425.py:46 ; krug42_44.py:31 ; krug438_440.py:52 ; krug444_446.py:45
krug45_47.py:31 ; krug45_50_comparison.py:14,15,24 ; krug465_467.py:67,80 ; krug48_50.py:31
krug495_497.py:53 ; krug4_g4.py:93,94,100,101,131,132,152,165,216,218 ; krug4_y2026.py:50,51 ; krug501.py:45,78
krug504_506.py:28 ; krug519_521.py:38 ; krug51_53.py:32 ; krug54_core.py:32
krug55_56.py:32 ; krug57.py:32 ; krug5_g5.py:104,132,145,146,167,226 ; krug60_62.py:50
krug60_pool.py:30 ; krug63_65.py:32 ; krug63_65_controls.py:21 ; krug66_68.py:21,110
krug6_g6.py:69,79,80,100,114,154 ; krug7_g7.py:28,142,156 ; krug87_89.py:30 ; krug8_g8.py:109,122
krug90_92.py:21 ; krug93_95.py:22 ; krug99_101.py:19 ; krug9_g9.py:96,109
liquidity505.py:43 ; obem.py:32,115 ; paket.py:107,157,187,204,275 ; paket_dannye.py:83,96
paket_first.py:23 ; paket_g005.py:33,93 ; paket_h37.py:36 ; paket_h37_assets.py:17,26
paket_h37_core.py:26 ; paket_k28.py:128 ; paket_prilozhenie.py:83 ; paket_sravn.py:28
paket_sravn_k18.py:37 ; paket_sravn_k19.py:28 ; paket_sravn_k21.py:32 ; paket_vklad.py:38
parts522.py:23 ; personal_audit230.py:32 ; precision378.py:12 ; precision499.py:44
precision529a.py:56,62 ; rasshir7.py:56,82,95,127 ; rasshir_proverka.py:16 ; rasshir_ryady.py:31
rasshir_sbor.py:52,59 ; razbor_dannye.py:44 ; review_t19.py:61 ; rvi470.py:14
sbor_sverki.py:44 ; sector_inventory.py:25 ; state66.py:22 ; sverka_x032.py:123
```

### docs/plany/gibrid/proverka (213 файлов)

```text
audit_personal_230.py:28 ; background390.py:15 ; canonical453_audit.py:15,22 ; check529a.py:27,28
compact519.py:48,49 ; correction498_500.py:11 ; coverage273_281.py:36 ; deep_round_audit.py:65,73
jump_input315.py:26,36 ; krug25_metriki.py:38,40 ; krug25_sostav.py:47 ; krug26.py:28,33
krug27.py:18,130,146 ; krug28.py:44,48 ; krug29.py:18,161,177 ; krug30.py:82
krug31.py:92 ; krug32.py:90,97 ; krug36.py:24,68 ; krug36_38_bench_audit.py:28,32,35
krug36_38_extended_audit.py:19,37,48 ; krug37.py:22,42 ; krug378_precision.py:45,48 ; krug38.py:22,63
krug421_decimal_audit.py:110 ; krug421_precision.py:36 ; krug501.py:46,50 ; krug502.py:101
krug503.py:46,54,82 ; krug504.py:58 ; krug505.py:71,82 ; krug506.py:54,65
krug507.py:44,53 ; krug508.py:55,65 ; krug509.py:44,51 ; krug510.py:53,61
krug511.py:61,69 ; krug512.py:112,128 ; krug513.py:110,206 ; krug514.py:194
krug516.py:118,195 ; krug518.py:282 ; krug519.py:73,75,242,253 ; krug524.py:42
krug54.py:24,26,41,93 ; krug57.py:18,42 ; krugi102_104.py:75 ; krugi105_107.py:80
krugi108_110.py:76,89,135,170,179,183,185 ; krugi111_113.py:51,113 ; krugi114_116.py:91,125,134,138,140 ; krugi117_119.py:35,85
krugi120_122.py:45,95,132,166,175,179,181 ; krugi123_128.py:41 ; krugi123_128_core.py:24 ; krugi129_131.py:171,207,216,220,222
krugi132_134.py:32,37,71,79,103,137,146,150,152 ; krugi135_137.py:35,50,85,93,117,151,160,164,166 ; krugi138_140.py:74,82,106,140,149,153,155 ; krugi141_143.py:36,79
krugi144_146.py:68,76,100,134,143,147,149 ; krugi147_149.py:144,152,176,210,219,223,225 ; krugi150_152.py:69,103,111,135,169,178,182,184 ; krugi153_155.py:24
krugi156_158.py:61,100,108,132,166,175,179,181 ; krugi159_161.py:76,78 ; krugi162_164.py:95,122,130,154,188,197,201,203 ; krugi165_167.py:83,91,115,149,158,162,164
krugi168_170.py:89 ; krugi174_176.py:68,99,107,131,165,174,178,180 ; krugi177_179.py:54,82,90,114,148,157,161,163 ; krugi180_182.py:86
krugi183_185.py:42,50,85,93,117,151,160,164,166 ; krugi186_188.py:40 ; krugi189_191.py:54,81,89,113,147,156,160,162 ; krugi192_194.py:44,70,101,109,133,167,176,180,182
krugi201_203.py:61,87,95,119,153,162,166,168 ; krugi204_206.py:39,72,80,104,138,147,151,153 ; krugi207_209.py:39,71,79,103,137,146,150,152 ; krugi213_215.py:46,74,101,102,117,125,149,183,192,196,198
krugi216_218.py:16 ; krugi219_221.py:81,89,113,147,156,160,162 ; krugi225_227.py:48,58,90,98,122,156,165,169,171 ; krugi231_233.py:66,74,98,132,141,145,147
krugi237_239.py:61,69,93,127,136,140,142 ; krugi243_245.py:56,81,89,113,147,156,160,162 ; krugi249_251.py:90,98,122,156,165,169,171 ; krugi255_257.py:51
krugi261_263.py:79,87,111,145,154,158,160 ; krugi264_266.py:51,59,83,119,128,132,134 ; krugi267_269.py:37 ; krugi270_272.py:18,23,71
krugi273_275.py:92,100,124,158,167,171,173 ; krugi279_281.py:133,141,165,199,208,212,214 ; krugi285_287.py:111,153,168,176,200,234,243,247,249 ; krugi291_293.py:169,177,201,235,244,248,250
krugi294_296.py:166,174,198,232,241,245,247 ; krugi300_302.py:51 ; krugi309_311.py:45 ; krugi312_314.py:44
krugi315_317.py:15,78 ; krugi318_320.py:98 ; krugi321_323.py:15,82,88 ; krugi324_326.py:15,72,81
krugi327_329.py:83 ; krugi330_332.py:57 ; krugi333_335.py:60 ; krugi336_338.py:15,78,116
krugi339_341.py:67 ; krugi33_35.py:71 ; krugi342_344.py:67,84 ; krugi345_347.py:15,54,63
krugi345_347_early.py:72 ; krugi348_350.py:48,64 ; krugi351_353.py:65,82 ; krugi354_356.py:15,78,94,103
krugi357_359.py:76,95 ; krugi360_362.py:58 ; krugi363_365.py:89,106 ; krugi366_368.py:65
krugi369_371.py:15,116,120,148 ; krugi372_374.py:80 ; krugi375_377.py:67,88 ; krugi378_380.py:52,62
krugi378_380_initial.py:56 ; krugi381_383.py:15,85,94 ; krugi384_386.py:55,64 ; krugi387_389.py:15,100,117
krugi390_392.py:33,44,54 ; krugi393_395.py:15,97,129,138 ; krugi396_398.py:64,83 ; krugi399_401.py:75
krugi39_41.py:26,63,84 ; krugi402_404.py:62 ; krugi405_407.py:70,89 ; krugi408_410.py:68
krugi411_413.py:47,68,89 ; krugi414_416.py:56,77 ; krugi417_419.py:56,77 ; krugi420_422.py:64,75,96
krugi420_422_initial.py:64,75,96 ; krugi423_425.py:85,86 ; krugi426_428.py:64,91,92 ; krugi429_431.py:96
krugi42_44.py:75 ; krugi432_434.py:74 ; krugi435_437.py:94 ; krugi438_440.py:55,73
krugi438_440_decimal.py:34 ; krugi438_440_direct_initial.py:54,72 ; krugi438_440_r439_audit.py:25 ; krugi441_443.py:61,82
krugi444_446.py:78,80 ; krugi447_449.py:66 ; krugi450_452.py:72 ; krugi453_455.py:55,73
krugi453_455_r453.py:73 ; krugi456_458.py:69 ; krugi459_461.py:62,88,90 ; krugi45_47.py:23,26,92
krugi462_464.py:62 ; krugi465_467.py:53,61 ; krugi468_470.py:85,87 ; krugi471_473.py:64,80
krugi474_476.py:70,86,88 ; krugi477_479.py:76 ; krugi480_482.py:46 ; krugi483_485.py:48
krugi486_488.py:47 ; krugi489_491.py:58,59 ; krugi48_50.py:63 ; krugi492_494.py:66,87,89
krugi495_497.py:46,61 ; krugi498_500.py:110,116 ; krugi498_500_initial_float.py:72,78 ; krugi498_500_rounded_F.py:98,104
krugi51_53.py:21,106 ; krugi55_56.py:94,127 ; krugi60_62.py:95,106 ; krugi63_65.py:118,156
krugi66_71.py:21,171 ; krugi72_74.py:22,103 ; krugi75_77.py:162,201,210,214,216 ; krugi81_83.py:74
krugi84_86.py:74 ; krugi87_89.py:90 ; krugi90_92.py:19 ; krugi93_95.py:69
krugi96_98.py:80 ; krugi99_101.py:24,83 ; offer_row_counts336_338.py:8,13 ; paket_g005_dm_audit.py:60,83,84
paket_g005_dvca_audit.py:58,82,83 ; paket_g005_first_audit.py:59,82,83 ; paket_g005_personal_audit.py:60,83,84 ; paket_g21.py:74,78,112
paket_g28.py:82,85,86,91,98,142,155,198,229,230,300,304 ; paket_h37_audit.py:15,51,83,134,135,139,140,142,143 ; precision378_control.py:21,26 ; precision453_455.py:11
precision453_decimal.py:20,28,99,101 ; precision498_500.py:19,47 ; prose506.py:11 ; prose509.py:9
review180_envelope.py:49,64 ; review_audit.py:26 ; reviziya390.py:14,19 ; rvi470_audit.py:30
rvi_g005.py:50,54,59,105 ; sector_audit.py:35 ; summary150_191.py:36 ; trace499.py:5,6
trace499_decimal_model.py:20
```

### docs/plany/gibrid/g006/checks (27 файлов)

```text
a522/audit.py:30,31 ; d0/audit.py:55,59,75 ; early516/metadata.py:20 ; k515/check.py:134
k517/check.py:88 ; p000/inputs.py:17 ; r1/geometry.py:42,50 ; r1/geometry_initial.py:42,50
r2/admission.py:20,32 ; r2/audit_val.py:16,34 ; r3/admission.py:16,19 ; r3/audit_val.py:48,54,73
r3/metadata.py:12,13,14 ; r4/admission.py:14,16 ; r4/audit_val.py:42,48,69 ; r4/metadata.py:12,13,14
r5/admission.py:14,16 ; r5/audit_val.py:70,75,99,101 ; r5/metadata.py:12,13,14 ; r5/precision80.py:10
r6/admission.py:14,16 ; r6/audit_val.py:57,81 ; r6/metadata.py:12,13,14 ; r7/admission.py:14,16
r7/compare_model.py:15 ; r7/metadata.py:12 ; t0/audit.py:27,34
```

### tests/gl3v_gibrid (37 файлов)

```text
test_compact519.py:31,76 ; test_compact519_audit.py:53,62,92,100,108,153 ; test_krug12_g12.py:81 ; test_krug14_g14.py:36
test_krug15_s.py:136 ; test_krug16_a_real.py:35 ; test_krug16_b_real.py:42 ; test_krug17_v_obem.py:133,156
test_krug17_v_tabl.py:83 ; test_krug18_a_real.py:21 ; test_krug18_bvg_cepochka.py:30 ; test_krug19_v_real.py:25
test_krug20_a_tabl.py:55,58,59 ; test_krug20_bvg_tabl.py:45,50,57,59,61 ; test_krug21_sborka.py:30 ; test_krug21_tabl.py:44,46,53,58,66,68,70
test_krug22_sborka_pusto.py:28 ; test_krug22_tabl.py:26,36 ; test_krug2_sved.py:36 ; test_krug30_audit.py:52
test_krug3_e.py:235 ; test_krug3_g3.py:191,197,204,213 ; test_krug4_g4.py:141,159,170,181,220 ; test_krug5_g5.py:179,218
test_krug6_g6.py:97,168,175 ; test_paket_g7p.py:171 ; test_paket_k18_real.py:24 ; test_paket_k19_real.py:26
test_paket_k21_real.py:22 ; test_paket_k21_real_g21.py:64 ; test_paket_s.py:24 ; test_paket_sravn_k18.py:145
test_paket_sravn_k19.py:161 ; test_paket_sravn_k21.py:201 ; test_paket_vesa.py:155 ; test_paket_z17.py:142
test_rasshir_ryady.py:77,78
```

### docs/plany/gibrid/g006/reserve (9 файлов)

```text
precision_r5.py:42 ; r7/run.py:66,99 ; r9/run.py:72 ; run_r1.py:44
run_r2.py:56,66 ; run_r3.py:27,30,54 ; run_r4.py:23 ; run_r5.py:23
run_r6.py:28
```
