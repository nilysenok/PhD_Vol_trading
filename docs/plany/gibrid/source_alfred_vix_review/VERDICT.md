# Ограниченный offline verdict ALFRED VIX/VXV

PASS_NINE_VERIFIED_SNAPSHOTS_ONLY для девяти конкретных source snapshots, без source-model и predictor
admission. Полный daily архив, units/methodology continuity и полезность
для прогноза этим пилотом не доказаны. Новых сетевых запросов не было.

## Независимо воспроизведено

Ровно 12 различных запланированных series/date attempts, 3237 байт тел:
9 verified, 2 incomplete orphan, 1 quarantined current-header fallback.
Verified: VIX 16/18 апреля 2014, VXV 18 апреля 2014, оба ряда 3/4/5 января
2018. Проверены SHA256, exact single-series vintage header, requested/final
host/path/query, 21-дневное окно, dates/duplicates, finite positive values.
NA остаётся NA. Все пять adjacent overlap comparisons не имеют numeric
или missingness изменений. В шести версиях 2018 latest observation равен
vintage, age на D+2 равен 2; 14 известных строк и 2 holiday NA в каждой.

Pre-first VXV 16 апреля не парсится численно: header указывает current
version. Статус NO_VERIFIED_ASOF, а не provider NA и не ранняя доступность.
Оба orphan имеют проверенные opaque hashes и не входят в verified, даже
при подходящем header одного из них. Mutation fixtures подтверждают отказ
при неверной версии до numeric parsing. Проверены public allowlist и
отсутствие Set-Cookie/Set-Cookie2 в перечисленных public JSON; raw headers
не нужны для воспроизводимого публичного CHECK и не публикуются.

## Clock и происхождение методологии

Условная ALFRED historical civil-day semantics наследуется из отдельного
source_nfci_pit_review/VERDICT.md («Первичные официальные документы»).
Это не новая независимая offline верификация официального сайта.
При принятой semantics конец D не позже D+1 12:00 UTC; для обоих окон
Europe/Moscow с историческими +4/+3 эта граница имеет дату строго ранее
origin D+2. CHECK проверяет именно локальную дату, а не только часы.
Нынешний HTTP receipt не является historical clock. Ошибочная метка
receipt первого writer честно исключена из такого доказательства.

METHOD.md даёт официальные ALFRED/Cboe/SEC ссылки, но их полные тела,
source hashes в пакете не сохранены. METHOD_EVIDENCE.md сохраняет короткие
excerpts из ранее прочитанных web outputs с URL и обозначенным ограничением;
это усиливает trace, но не заменяет независимую offline аутентификацию.
Поэтому offline review не удостоверяет отдельно смену label Percent→Index
17 апреля, oldest release dates или полную историческую формулу индексов.
В проверенных 14 общих VIX observation 16→18 апреля значения одинаковы;
это узкая эмпирическая проверка, не общая гарантия units/масштаба во времени.
Units/methodology continuity остаются конкретным открытым source пунктом.

## Следующий допустимый этап

Пилот можно сохранить как проверенный bounded source artifact. Для новой
collection нужен отдельный ограниченный план: точный календарь/пары, byte
budget, отсутствие retries, persistent worker results, exact header gate
до числового разбора и до следующей pair. Текущий v2 делает header gate
внутри пары; final URL проверен offline, но для расширения его проверку
нужно включить в runtime STOP gate. Pre-first status и orphan state
сохраняются отдельно; их нельзя заменять daily carry/нулём.

Никакой российской Y/forecast информации, fit, score или admission нет.
No-revision результат двух коротких окон не переносится на весь архив.
Соотношения/наклоны VXV/VIX не создавались. Подпись не расширяет прежние
NFCI/VVIX scopes и не разрешает модельную загрузку этого источника.

CHECK: `python3 -W error docs/plany/gibrid/source_alfred_vix_review/check.py --check`
