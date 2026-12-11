# Canonical delta штатного open/refresh/check123

Open: ожидаемые старые CSV, которые штатный API обновляет:

- docs/plany/trend/cel/vorota.csv: ровно новая пара123.
- cel/vorota_dop.csv: новый dd/wr-дополнительный ряд123; функция
  backfill_dop физически пересериализует CSV. Старые значения и
  исходный byte prefix надо проверить, а не предполагать сохранёнными.
- cel/vorota_k.csv: три календарных периода только для новой пары.
- cel/vorota_bd.csv: три строки точных raw-base для новой пары.

Шесть новых saved parquet только в cel/vorota/123/:

- <S3h+dv>.parquet и <S4B20+dv>.parquet;
- <S3h>.parquet и <S4B20>.parquet без +dv (exact BD bases);
- <S3h+dv>.zach.parquet и <S4B20+dv>.zach.parquet.

Все полные имена — PASS_DRAFT.json. Никаких EXD файлов в этом open.
Директория123 до открытия должна отсутствовать, частичный каталог — STOP.
Регистр2553, source/tests/card, все прежние dev/gate saved artifacts
и старые prefix CSV защищены preopen SHA. Никакого дозаписывания
старых иных вариантов/переоценки других ворот вручную не разрешено.

Refresh --svod: только docs/plany/trend/CEL_SVOD.md из saved данных.
Refresh --itog3: CEL_ITOG3.md и, только при новом ключе просмотра,
append-once cel/ustoj_prosmotry.csv с Л35; старые строки не меняются.
Его штатный D.read_rate('razrabotka') читает bounded историческую ставку;
это отдельный train-rate read, не новые2022 бары и не стратегия.
Это не новый market trial. Старые CEL_ITOG.md/CEL_ITOG2.md и их caches
не должны обновляться. source-only caller не содержит IT3 calc JSON writer.

--check: ожидается read-only по canonical файлам. Оно проверяет старые
cache/series и metadata, но не генерирует CEL_SVOD/ITOG3 само. Любая
неожиданная canonical запись требует расследования; bytecode/cache
вынесены в TMP environment flags, не игнорировать новые source diff.

cel_celi17 --write: только docs/plany/trend/CEL_CELI17.md.
cel_celi17 --check: read-only. Дальнейший independent123 JSON/протокол,
append-proof, передача/журнал и отдельный report123 — новые evidence
по отдельному решению, не скрытая часть refresh.

Проверка delta после open: старый vorota122 prefix exact +1row;
123 имена/номер совпали; reestr SHA7b2d335a… unchanged; все старые
saved SHA unchanged; таблицы не шире60; новые CSV period/name связи
согласованы. Если backfill затронул старые строки/headers — STOP до причины.
Отдельный post-open independent и полный required pytest нужны по правилам;
preopen full53691 не объявлять post-open тестом.
Freeze сохраняет actual old CSV bytes/SHA в exclusive TMP old_csv/.
postopen_proof.py требует old header/rows exact и byte-prefix raw/k/bd.
DOP byte rewrite при exact семантике — явный REWRITE_REQUIRES_REVIEW,
exit3 и STOP до причины; несовпадение old values/header — FAIL, exit1.
Доказательство не называется scientific failure по одному форматированию,
но и не молча принимает физическую перезапись как append-only.
Inventory JSON/parquet сверяется для всего CEL: старые protected paths
плюс только шесть новых123. Любой иной новый JSON/parquet, в том числе
в vorota/124/, даёт FAIL; один контроль каталога123 недостаточен.
