# Own-L_J: прямой dev replay воспроизведён

17.12.2026. **54/54 dev ключа, 216 выбранных матриц и 308 040 прогнозных
значений прошли независимую проверку.** Собственная цепочка raw S01 →
B/XP → T0 → L_J работает без LightGBM, K14, H152 или cached forecasts
как модельных входов. Ни новых метрик, ни final/OOS раскрытий не было.

## Что доказано

Primary после root seal baa94dd92 заново построил прогнозы только из
audited raw dev endpoints2016/2018 и pure kernels. Сохранил fitted
state parameters/path, β, centers/scales, query masks, собственные
teacher denominators и sourceblock. Oracle отсутствует в primary
numeric dependency graph. Весь первый replay прошёл без перезапуска.

Повтор `--check` независимо от записи воспроизвёл **побайтно** все 54 NPZ
и итоговый manifest, не меняя файлы. Синтетика заранее проверила gate
до source import, физические prefixes, отдельные h anchors2/3/5,
IRAO defect, strict maturity и deterministic serialization.

Независимый reviewer использовал отдельный filtered parquet reader,
свои B и личные session targets, маски, применение β и teacher-bank
joins/denominator SHA/sourceblock. Дополнительно реализовал собственные
variogram/NNLS pooling, scalar state filter/quadrature и XP forecast
без state592/revisions596. После собственной выдачи сравнил выбранные
матрицы с прежним signed dev oracle: **216/216 матриц совпали побайтно
по SHA float64, максимальные абсолютное/относительное отклонения0**.
Для остальных численных проверок допуск обеих шкал <=1e-11;
самостоятельная реализация state XP — дополнительное свидетельство,
а не переименование общих pure kernels в независимый код.

[Независимый результат](../review_own_lj_dev/DEV_EQUALITY.json).
У checker был технический STOP преобразования scalar datetime перед
полным прогоном; он сохранён в
[STOP_CHECKER0.txt](../review_own_lj_dev/STOP_CHECKER0.txt). Исправление
затронуло только checker. Primary код/данные не менялись и не повторяли
подбор. Первичная статическая подпись и её scope сохранены отдельно.

## Что это меняет в пути к цели

У native Y/L_J есть воспроизводимая собственная абсолютная опора;
отсутствие ранней LightGBM/1053 OOF не является фундаментальным
блокером этой ветви. Для final не нужно искусственно переносить
выученное Y/L_J отношение на H152. H152 остаётся benchmark.

Этот replay **не улучшил модель и не подтвердил цели Г-006**: прогнозы
прежние, новые QLIKE/RMSE/MAE/DM не считались. Квалифицированного нового
source-кандидата этот инженерный результат не создаёт. Ранний6/6,
production source admission и отдельный sealed final runner остаются
обязательными. Нельзя заменить квалификацию обещанием воспроизводимости.

Следующий технический шаг — отдельный production API по уже фиксированному
annualJanY расписанию с явной mature-validation adaptation. Дев-guard
не расширять. Weekly NFCI2020+ имеет отдельный source admission; текущий
dev replay не читает этот источник и не снимает его блокеры. Итоговые
full/test2019/OOS остаются закрытыми до своего законного гейта.

## Артефакты и воспроизведение

[data/manifest.json](data/manifest.json) содержит hashes всех файлов
и выбранных forecast matrices, code/auth commit и scope. Manifest SHA:
`1b28e0452a861dd16bad52575d685d957fb7e79abc40c0a98b1b7446cb912099`.
54 NPZ занимают 159296443 байт; исходные raw данные не копировались.
[PRIMARY_CHECK.json](PRIMARY_CHECK.json) — итог primary и readonly CHECK.

```sh
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --self-test
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --check
python3 -W error -m docs.plany.gibrid.review_own_lj_dev.verify
```

Последние две команды читают только разрешённый dev и требуют той же
sealed READ_AUTH. `--run` повторно не запускать: существующие outputs
преднамеренно защищены от перезаписи. PASS относится к технической
идентичности; ни одна команда здесь не оценивает новые final метрики.
