# PROVERKA45 — независимый допуск разработки

ВЕРДИКТ: ADMIT DEVELOPMENT ONLY, два кандидата.
Это не разрешение ворот и не достижение целей на2022–03.02.2026.

Своим симулятором повторены два выбранных кандидата: G45A tail42q50
и G45C tail63q75+overlap10q75. P/G/Gnext/C/E/scale совпали в пределах
1e-11; фактические максимумы и веса приведены в ARCHIVE_PROOF.json.
Проверены mean17/calendar, halves/next, original floor51.882352941176464,
графыK, независимые очереди/резервы/none, У6 historicalcap123 при current124,
24строки sidecar, 24started/24completed, отсутствие плеча и причинность.
24 saved агрегата сверены; независимо симулированы только выбранные два.

Child/parent result.json byte-exact. Исторический PINS фиксирует ROOT44
до осознанной установки45: его нельзя повторно выдавать за currentROOT.
Архив содержит exact старые bytes там, где они сохранились; таблица
pin_recovery показывает происхождение и любые отсутствующие bytes.
Derived daily development parquet закреплены ссылками SHA, без копий.
Исходные OHLC/индекс/ставки/heldout payloads не копируются и не читаются
при подготовке архива. Старый cash/corporate-unit контракт принят условно;
внешняя полнота событий этим допуском не сертифицирована.

Comparator исправлен после реального RED6failed12passed: явный finiteguard
до разности, без подменыNaN/данных. Before snapshot и тесты41 сохранены.
Новые ROOTcanonical116/CHECK/fulltests в этот вердикт не включены:
их фактического результата при подготовке отчёта агент не получал.
Runtime source45 и научные checker sources после numeric не редактировались.
