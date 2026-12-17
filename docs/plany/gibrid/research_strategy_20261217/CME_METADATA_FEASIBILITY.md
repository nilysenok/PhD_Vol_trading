# CME ES2014–2018: bounded metadata feasibility — NO-GO при текущем доступе

**Практическое решение: сейчас не открывать model/source-value этап ES.** Не найден existing доступный локальный original-contract архив; официальный полный маршрут — account/license/order/entitled API. Публичный непрерывный DEV2014–2018 download без этих действий не установлен. Это **CURRENT_ACCESS_UNAVAILABLE**, не математическая невозможность, не утверждение отсутствия коммерческого архива и не просьба купить данные. Платный/зарегистрированный доступ не создавался и не использовался.

## Что реально проверено

1. Filename-only `rg --files -uuu` по пяти data roots: `gl3v_xgb/moex_discovery/data`, `gl3v_xgb/data`, `gl3v_gibrid/data`, `gl3v_lgbm/data`, `gl3v_harj/data`. Names matched ES[HMUZ]+expiry/ES-prefix/CME/Globex/DataMine/E-mini patterns: **0 совпадений**. Existing metadata/reports filename/code search также не выявил подписанного ES original-contract source. Это ограниченный инвентарь известных рабочих копий, не глобальный поиск всех disks/личных подписок. Содержимое raw files/price arrays не читалось, credentials/env/keychain не исследовались.
2. В доступном tools catalog нет CME/DataMine/Globex connector. Это не доказательство отсутствия внешней лицензии у владельца, а отсутствие callable канала в данной сессии.
3. [Официальная DataMine page](https://www.cmegroup.com/datamine.html) прямо описывает account→license→order/access workflow. [Официальная API документация](https://www.cmegroup.com/datamine/datamine-api.html) требует authentication и entitled API ID для всех запросов; headers-only option не делает download/list public. API не вызывался.
4. [Официальный Market Depth каталог](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457091894/Market+Depth) указывает CME quotes с 2005, trades с 2006, FIX с 2009 — требуемые годы не исключены по exchange/format эпохе. Это не exact ES daily coverage proof. В публичной таблице samples есть ES outright2013-07-15 и ES **spread**2020-03-12, а не бесплатный ES outright2014–2018 corpus. Sample links/payload не открывались; spread не подставляется вместо underlying outright.
5. [Официальный DataMine Support](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457319709/CME+DataMine+Support) упоминает ограниченные free FTP data/samples, но это не обещание нужного исторического потока. Тот же документ описывает purchase/login/API-ID процесс. Публичный полный ES2014–2018 путь с ним не установлен; текст «есть free data» не принят за admission нужного корпуса.

## Один дополнительный metadata probe и сохранённый отказ

Каталог даёт product availability workbook:
`https://www.cmegroup.com/files/download/market-depth-by-product.xlsx`.
Содержимое ожидается **только product/date availability**, не quotes. Web tool click вернул Internal Error/unsupported. Один отдельный metadata-only urllib GET с no-redirect opener, timeout25s и body cap1,000,000 bytes завершился `timeout: The read operation timed out`; workbook не разобран, ES-specific start/end не получены. Никаких повторов, account/login, terms acceptance или sample downloads. Отказ не интерпретируется как отсутствие ES в каталоге; необязательный exact product boundary остаётся UNKNOWN.

## Go/no-go таблица

| Задача | Решение сейчас | Основание |
|---|---|---|
| Metadata/docs/format semantics | GO, выполнено в пределах этого аудита | Primary public documentation доступна |
| Existing local original-contract DEV replay | NO-GO | Квалифицированного файла/manifest/access не найдено |
| Public no-account полный ES2014–2018 download | NO-GO текущего маршрута | Нужный public corpus не установлен; samples не покрывают задачу |
| Commercial/уже лицензированный archive у иного владельца | POSSIBLE, здесь UNKNOWN | Provider предлагает historical service; нашей лицензии/точных файлов не предъявлено |
| Source-value pilot/feature/model fit | NO-GO | Нет допустимого конкретного historical corpus и contract/clock signature |
| Физическая/статистическая невозможность ES-прогноза | Не утверждается | Access failure не есть theorem об информации/полезности |

Триггер возобновления конкретный: уже существующий licensed local/export manifest с ES outright contract IDs, bounded2014–2018 records, unit/timezone/version/correction semantics и правом использования, либо подтверждённый public full archive. Тогда можно регистрировать bounded parser/source pilot. Не создаём пустую архитектуру или ещё один auth framework до появления источника. Не запрашиваем новые account/purchase/terms/contact действия и не заменяем ES тайком на Yahoo continuous, CFD, EOD index или другой рынок.

## Decision clock не меняется ради появления эффекта

Предложение источника **не расширяет поздний decision cutoff** и не переносит origin/target на другую ночь. Ночная полоса заканчивается уже разрешённым временем; поздние сообщения не используются. Уже известная утром ES новость может к общему позднему времени поглотиться текущими H152 RV/J/RVI inputs. Поэтому источник даже при будущем доступе должен показать incremental content относительно admissible same-origin baseline; преимущество перед stale own09 action само по себе этого не доказывает. Не объявляется ни положительный budget, ни новая market timing возможность от отсутствия доступа.

Request log: один official-primary search batch; open4 CME documentation/landing pages; find/open support/Market Depth sections; click product-availability workbook (tool failure); один capped/no-redirect workbook GET (timeout). Search мог вернуть сторонние snippets; они не используются для admission. Ни одного data/API/auth/sample/quote request, аккаунта, платёжного/лицензионного действия, market value decode, closed/raw/Y/θ/metric read или модели. Existing model pipeline и H152/DEV labels не менялись.
