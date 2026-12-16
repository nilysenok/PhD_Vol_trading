# Предконтроль узкого раннего источникового допуска NFCI/ANFCI

До появления admission. Проверяющий entrypoint:
`python3 -m docs.plany.gibrid.source_nfci_pit_review.early520_audit`.
Дальнейшая повторная проверка публичного checkout — та же команда с --check.

Фиксированная область: NFCI и ANFCI, 260 пятниц с 03.01.2014 по
21.12.2018, 520 уникальных single-series ответов, origin не позже
29.12.2018. Более поздние источниковые состояния 2019 не участвуют.
Raw freeze и cookiefree public_early520 не меняют старый public153.

Независимые гейты до подписи:

1. Exact calendar set без дыр и дубликатов, public-safe metadata,
   linkage SHA256 и связь с локальным raw SHA256. Локально доказать,
   что удалены только соответствующие cookie headers; их значения
   не показывать и не включать в публикацию.
2. Каждый CSV: hash/размер, exact official URL/vintage/окно/clock,
   даты без дублей, конечные положительные/отрицательные/нулевые
   значения; настоящий provider NA отдельно от отсутствующего download.
3. Пересмотры общих observation дат соседних Friday vintages сохранить
   отдельно; никакого backfill ранних состояний поздней версией.
4. Условная clock: ALFRED civil-day semantics, конец D не позже
   D+1 12UTC, earliest Moscow origin D+2. Строгий локальный date gate.
   Это не измеренная задержка ingestion.
5. Production typed API по всем 520 первым допустимым origin сверить
   с независимым reference; никакого 2019 leak или открытия predictor.
6. Реальные S01 origin до 29.12.2018: читать только date, проверить
   completeness требуемой Friday и typed known/age. Никаких Y/r/fit/loss.

Только после всех PASS создаётся early520_admission.json со схемой,
согласованной с архитектурой: passed/source_model_admission=true,
predictor_admission=false, scope DEV2016_2018_SOURCE_ONLY, точные
границы, responses=520, hashes public manifest/original/LINKAGE.
Это допускает источник как input отдельного зарегистрированного
DEV-опыта 837, а не утверждает его прогнозную пригодность. Partial153
не превращается в модельный допуск и не переименовывается в полный.

Разрешены только последние значения NFCI/ANFCI выбранной Friday
версии и явно определённые observation/vintage age; показатели имеют
единицы signed standardized index, а не проценты волатильности или RV.
Текущая официальная Chicago Fed metadata объясняет назначение ANFCI
как поправку на экономические условия; её сегодняшние число индикаторов,
веса и часы не переносятся автоматически на каждый исторический vintage.
Именно архивные числа и их собственные даты определяют ранний вход.
