# Superseding all-civil source coverage — только план, HTTP0

Новый provider запрашивает каждый календарный origin. Исторический
18-batch plan для native1152 dates сохраняется неизменным как история;
его нельзя объявлять полным civil bank. RecoveryV2/старые ledgers не менять.
Это расширение source availability, не новых teachers/score dates/model HP.

## Точный grid и подмножество старой сетки

Origins: каждый calendar day09.06.2014..31.12.2018 inclusive —1667.
D=origin−2 calendar days:07.06.2014..29.12.2018. Обе серии VIXCLS,VXVCLS:
3334 keys, на1030 больше native2304;515 дополнительных origins. Новые
ORIGINS/KEYS/BATCHES/manifest строятся date-only, без S01/model/quote bodies.
Старые1152origins/2304keys проверяются как ТОЧНОЕ подмножество с теми же
D/origin и logical windows[D−21,D], исходный DENSE_REQUESTS SHA закреплён.

Каждая серия:13chunks128 + последнийchunk3 =14batches. Две серии дают
26 полных128 и2 последних3, всего28carriers. Batch dates chronological,
не пересекаются; obs_start=min(D)−21days,obs_end=max(D). Первое observation
начало17.05.2014 унаследовано от прежнего запроса, последнее29.12.2018.
Не использовать forthcoming raw PRESENT/calendar mask для выбора requests:
недокачанный weekend-vintage — NO_COLLECTION/STOP, не provider NA.

## Новый явный budget, не заимствование V2

Два workers, один на series/session, без третьего worker/повторов.
2 fresh GET forms +28 POST +≤28 same-origin302 artifact GET =≤58HTTP.
Public form lin/FULLsnapshot2/csvZIP, точные entered vintage dates через
пробел, default selection очищен. VXV lin label=Index, VIX=Levels по
проверенным forms; credentials/unknown hidden drift → STOP до POST.

Form body500000B; ZIP512000B;302body16384B;30s/request.
Global accepted body caps=2*500000+28*(512000+16384)=15794752B;
hard cap с58 rejection sentinels=15794810B. Reservations до requests:
2*500001 +28*528386 =тот же hard cap. Все failed/partial bytes учитываются;
unknown orphan сохраняет полный возможный cap, не даёт нового credit.
Prior probes/VIX-VXVpilots/recoveryV2 остаются отдельными бюджетами.

ZIP<=8members, STORED/DEFLATED,5MBunzip/carrier,140MBaccepted aggregate;
no extraction на filesystem, CRC/path/canonical duplicates/NUL/symlink/
encryption bounds. Каждый из28 payload/window/vintage lists зафиксирован
заранее, включая последний3. При oversize/HTML/extra/current column STOP,
не автоматическое дробление128 и не перенос на запасной endpoint.
Никаких JS/auth/UA spoof/off-origin/save/publish/retry. Максимум один
artifact redirect на POST; настоящие intents/results/partials сохраняются.

## Реальная provenance, не fake single network responses

Сохраняются настоящие ZIP carriers/README/member/column hashes, HTTP
attempt/receipt UTC, actual header order и carrier window. Первая metadata
фаза не декодирует numeric rows. Каждый key — DERIVED_BULK_SNAPSHOT с
carrierSHA/memberSHA/column/logicalwindow/parser-version/DERIVED digest.
Не создавать NETWORK single CSV, fake byteSHA/receipts или переписывать
old results. Исторический D задаётся ALFRED contract, не нынешним receipt.

## Конечный source API: LAST_FINITE21_V1, column-local

Старый raw-grid parity VIX получил FALSE из-за extra missing row. Исходный
результат сохраняется; это не равенство полных таблиц и не прежний latest-
row API. Новый finite-information certificate — ОТДЕЛЬНЫЙ проверяемый claim.
Он должен быть принят явно для каждой серии до нового network code/rootgo.

Новая версия provider отдаёт только last finite quote/known, выбранные из
СОБСТВЕННОГО snapshot column и window[D−21,D], observation date и ages.
Future cells после D обязаны быть missing до ANY Decimal conversion.
Никаких переносов из другого vintage/column или отсутствующего carrier.
Zero/negative finite остаются конечными SOURCE values; positivity для log
features — отдельный model gate. Отсутствие finite в полной column/window
означает FINITE_UNKNOWN, отсутствующий exactD carrier — NO_COLLECTION/STOP.

Age возвращать двумя явно названными полями:
age_at_origin_days=origin−observation_date;
age_at_vintage_days=D−observation_date. Они различаются ровно на2; D-age
из certificate НЕ выдаётся за origin-age. Calendar days, не session count.

Raw union date grid, rowcount, later columns, latest-row NA/presence и
carrier-created dates остаются AUDIT-ONLY, не learner inputs. В том числе
NA row, добавленная unionaxis поздней колонкой, не меняет known/value/age.
Readonly API не инициирует HTTP, не генерирует source-provider NA для
недокачанного дня. Common pair формируется только из того же D и явных
finite observation dates/ages; не из двух независимо последних downloadedD.

Finite certificate/root decision не доказывают historical first receipt
или полезность predictor; D+2 civil-day assumption сохраняется. Сам
полный raw bank остаётся источником forensic audit, а не скрытого mask.

## Последовательность допуска и границы learner

До network: VIX metadata/strictfalse+отдельный finite certificate,
VXV metadata+finite certificate, новый parameterized civil runner/58caps,
synthetic lastchunk3/allcivil-source-status/futuremask guards, независимый
review/frozen code/grid/rootgo. Старый18-batch runner с hardcoded counts
НЕ запустить на новом grid. В этом этапе готов только PLAN/date builder.

После download: exact3334keys/28carriers/metadata completeness, independent
column-local finite reconstruction, overlaps/revisions/units/API audit.
V2 останавливается только после реально проверенного альтернативного bank;
этот документ не останавливает его и не переносит его бюджет.

Civil source requests не добавляют обучения по weekend ABSENT: primary
learner принимает только прежние PRESENT teachers и исходный evalmask.
Новых scored Y/dates/labels/full/final/OOS/DM тут нет. Source-model и
predictor admission=false до отдельных полных проверок. Никаких840 HP
или выбора модели по этим metadata. HYBRID_COMPATIBILITY_PENDING остаётся.

CHECK: python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil_plan.build_plan --check
