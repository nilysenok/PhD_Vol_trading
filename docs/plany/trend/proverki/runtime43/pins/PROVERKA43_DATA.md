# Pre-count43 A: old-contract принят root только для одного smoke

Моделей43=0, новых попыток0. Это архив двух РАЗРЕШЁННЫХ parent
data-only запусков, не торговый допуск, не TR/backtest и не новый
повтор рынка при оформлении. ROOT41/42+OTCHET122 уже commit `ff2943b62`.
Код43 остаётся /tmp. Статусы исходных JSON не переписаны.

## Фактические запуски

1. Parent pre-count по MANIFEST `e4032fa1…` и harness `95d756db…`,
   ровно один раз, exit0. Механические проверки прошли: старый cash
   book/налог/единицы/даты и календарная effective-rate согласованы,
   D-close совпадает с последним observed H1.17 бумаг,1882 полных
   quote-дня,29 неизвестных adjacent интервалов. Input stat и frozen
   code SHA до/после exact. Полного TR/reference/моделей не считали.
2. По отдельному решению parent один bounded IRAO/SBER probe,
   MANIFEST `2ee9de4f…`, exit0. Единственный Arrow read:
   2014-12-01<=datetime<2015-02-01, ticker in IRAO/SBER,576 строк.
   SBER используется только как timestamp/presence-контроль календаря.
   Return/TR/стратегии не вычислялись, нормализация не применялась.

IRAO raw H1 действительно сохраняет разные единицы вокруг разрыва:
последний до события18.12.2014 18:00 close0,0071;
первый после20.01.2015 10:00 close0,79. Между ними18 отсутствующих
общих сессий; adjacent interval для20.01 неизвестен.
`valid_cross_split_intervals=[]`, `no_cross_split_known_interval=true`.

НЕЛЬЗЯ писать, что IRAO H1 уже умножен×100 из-за metadata status=applied.
Эта общая запись сама не доказывает обработку конкретного H1-потока.
Моё раннее заключение `UNIT_CONTRACT_PEER_REVIEW_HISTORICAL.md`
ошибочно трактовало status=applied как достаточное свидетельство.
Оно сохранено byte-exact для истории, но это утверждение отменено
фактическим probe и НЕ является текущим основанием допуска.

## Почему missing interval не создаёт фиктивный TR

Согласованный ДО счёта договор A требует оба endpoints каждого
соседнего ОБЩЕГО календарного интервала для всех17. После пропущенных
сессий нельзя сшить18.12→20.01 как один известный дневной интервал.
Такая граница unknown, не0 и не доходность×100. Любое W63/126 окно,
содержащее unknown interval, отвергается целиком; даты не сжимаются,
бумага не исключается, среднее не превращается в mean16.
Поэтому observed unit jump не входит в известные интервалы нового
ориентира. Это доказанная локальная защита конкретной границы,
а не доказательство корректности всех цен/корпоративных событий.

Историческое состояние после двух data-only запусков: units acceptance
PENDING ROOT. Исходный pre-count JSON
`BLOCKED_PENDING_PARENT_UNIT_PROVENANCE_REVIEW`, IRAO JSON
`DATA_ONLY_OBSERVATION_PENDING_PARENT_REVIEW` сохранены исторически.
Возможное принятие root должно отдельно сослаться на unknown-window
защиту, а не утверждать применённую H1-коррекцию. Автоматического
smoke/торговли/новой amendment исходные результаты не разрешали.

## Отдельное решение root после data-only review, до моделей43

Root явно принял ограниченный old-contract для ОДНОГО one-paper smoke
с GLOBAL17 reference после проверки frozen runner. IRAO H1 НЕ исправлен
×100; известный jump через18 missing global days исключён прежними
all17 endpoints/valid и полным последовательным W-window, а не новой
нормализацией. VTBR old cash×5000 и net×0,87 single, rate exact и
immutable source приняты по предыдущему pre-count.

Независимый `IRAO_VERDICT.md` и `irao_verdict.json` подтверждают
локальное исключение опасного интервала, но не H1×100-коррекцию,
не полноту corporate metadata и не новую внешнюю сертификацию.
Их exact-copy в архиве. SHA отчёта
`ac8241949224e7c7913c9acfb2d36ce9df1f9ae1adae6bf3898f29c008c19262`.

Исходный BLOCKED JSON сохранён byte-exact, решение записано здесь
отдельным позднейшим актом. Архив коммитит root ДО smoke. Полный17
прогон, controls и count43 ЕЩЁ НЕ GO. Автоматического перехода от
одной smoke-модели к полному счёту нет; на момент акта моделей43=0.

VTBR остаётся старым явно принятым provider-adjusted anchor:
cash DPS до события×5000 один раз, налог×0,87 один раз. Старое
`cel/div_vtbr_popravka.md` — provenance, не новая внешняя проверка.
Дневной TR и H1 reinvestment convention различны; их доходности
не обязаны быть численно равны. Новая нормализация или источник
не добавлялись; отсутствующая принятая строка D означает0 только
в прежнем допущении неполного корпоративного календаря.

## Пределы доказательства

Pre-count market/rate/index читаются при Arrow bound<2021-12-31;
дивидендный book ограничен record<=30.12.2021. Корпоративная metadata
только bounded train плюс отдельно разрешённый старый non-price
VTBR2024-07-15 anchor. Новых2022+ bars/heldout не читалось.
REVIEW/POST_READ сохраняют собственную scope note о случайно
увиденной будущей non-price строке при прежнем текстовом поиске;
она не используется в договоре или числовом расчёте.

Before/after source stat доказывает отсутствие наблюдённого изменения
в этом запуске, не полный content-SHA всего будущего parquet. Сохранены
SHA ОГРАНИЧЕННЫХ прочитанных frames/schema, bounded dividend book,
metadata и frozen code; они не сертификат будущих/непрочитанных строк.
Ни внутренняя cash-consistency, ни этот локальный probe не доказывают
полноту корпоративного календаря или поставщицких корректировок.

## Архив byte-exact

Все14 файлов в `proverki/precount43/` скопированы tools.apply_patch
из /tmp, проверены `cmp`: каждый exit0. Ничего не переформатировано.
Длинные JSON — данные доказательства, не code. Два harness146/78 строк,
не изменялись ради line-limit. Пути /tmp внутри исторических manifest
сохранены: архив — свидетельство, не новая команда запуска из ROOT.

Основные SHA256:

- MANIFEST.json: `e4032fa1ae7f828f22974085ba3b3116d6fee01c85ed47e29f272ef80424afa2`.
- precount43.py: `95d756dba45249aacaa7ac8c3ba98823b582277d337722fccda39aa611fa38ad`.
- result.json: `a506c35114ead4aa07c8bc9a20d9ce8e35ad3f9fa77f288709816b281a13913d`.
- IRAO_MANIFEST.json: `2ee9de4f99a1028e366194b5d1d464a490b54d51146cb24d7106b1e54379dd11`.
- irao_inspect_units.py: `3f118c8ad3c78c201a83b46a3009e95d18ab1f1b968803a465c8b7e092021891`.
- irao_result.json: `67b02967debdcbf49adc6e147a122620088ec2a8689e7de754f7bf4865d76151`.

Планы PLAN43_PRECOUNT/IRAO_PLAN, независимые REVIEW/POST_READ,
RAW_REFERENCE_REVIEW и историческое peer-заключение лежат рядом.
При оформлении не запускались рынки/модели/pytest и не менялись
source/data/gates. Коммит выполнит root отдельно.
