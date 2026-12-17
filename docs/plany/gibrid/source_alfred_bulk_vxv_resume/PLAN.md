# VXV: продолжение после GET-only units-label STOP, без нового GET

Status code-only. Network запрещён до committed review/rootfreeze и
отдельного --resume-post-root-authorized. Старый driver не вызывается.
Original false STOP, GET200282102B, HTML SHA, cookie jar и files неизменны.

1. До сети проверить old STOP/GET hashes из label input_bindings,
   request_count1/толькоGET/bytes282102 и corrected Index form contract.
   Payload прежний lin/FULLsnapshot2/csvZIP, seriesVXVCLS, vintages
   2014-06-07/2018-01-03, observation2014-05-17..2018-01-03.
2. Новый resume rawdir копирует ТОЛЬКО прежний anonymous MozillaCookieJar
   и загружает его; oldfiles не пишутся, cookie names/values не выводятся.
   Missing/unreadable/expired nonempty context → typed STOP, не свежий GET.
   Валидный пустой jar допускается как тот же пустой anonymous context.
3. Первая новая HTTP операция — единственный POST на тот же document URL,
   затем максимум один same-origin302→GET artifact. Никаких auth/UA/JS/
   off-origin/save/publish/retry/freshformGET или иных submits.
4. Old GET является REFERENCE_OLD_GET_NOT_REISSUED, не новым response.
   Его282102B/1request входят в прежний aggregate≤1028387B/≤3requests;
   максимум2 новых requests. Accepted ZIP512000B/30216384B и sentinels
   прежние, фактические partial/failures учитываются. Не новый бюджет.
5. Durable INTENT/result/raw partials/no-overwrite. Cookie/opaque headers/
   artifact query values ignored local_raw. Metadata result только новый
   resume_metadata.json; old failed download_metadata никогда не переписывать.
6. ZIP/README/2exactcolumns/header gates прежние, rows/values не читать.
   Numeric0, source/model admission=false. Offline parity отдельным grant.

Pure: python3 -W error -m docs.plany.gibrid.source_alfred_bulk_vxv_resume.synthetic
Синтетика POST-first, oldGETbudget, default cookie context copy, missing
context/noGET,302-only,off-origin/encoded-save STOP. Actual submits0.
