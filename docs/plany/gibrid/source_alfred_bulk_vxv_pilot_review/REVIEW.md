# VXV bulk pilot — independent preparation seal

PASS для фиксации metadata-only downloader, не разрешение HTTP или numeric.
Architecture подтвердил exact scope: VXVCLS, vintages2014-06-07/2018-01-03,
request window2014-05-17..2018-01-03; old solo references только их прежние
21-day окна, дваbody SHA иmetadata SHA. Старые VIX/STOP/V2 не менялись.

FreshGET формы обязан подтвердить фактический same-URL POST и полный whitelist
из восьми UI names. Требуются lin/Levels, mode2/All Observations, csv/Zipped
CSV; selected-vintage multiselect очищен отсутствием поля в payload, две даты
переданы через form[entered_vintage_dates]. Hidden/duplicate/unknown fields,
иной mode или action останавливают ДО POST. Это UI namespace, не API.
Подписанная реальная VIX form/ZIP schema — свидетельство общей схемы;
новый VXV freshGET всё равно обязателен, отдельный actualPOST пока не доказан.

Одна anonymous session: GET+POST+опционально единственный302→sameoriginGET,
не более3HTTP; нет автоматических redirect/retry/auth/JS/UA override.
External/http/userinfo/fragment/loop/actionlikepath/query и повторный redirect
останавливаются. Freshsession cookies/headers/raw bodies остаются ignored
local_raw; публичные metadata не содержат opaque path/query values.
One-attempt guard сохраняет прежнийSTOP/partial, rootflag+committed exact
review/code обязательны до Transport. Fakegit проверяет7изменений файлов,
3изменения review и отказ безflag до transport; настоящая сеть заблокирована
socket.connect на всём preparation replay.

Caps:500000form,512000ZIP,16384POST302, aggregate1028387BODY bytes включая
sentinels, <=8members и5000000uncompressed. Проверяются real bounded reads,
partial/Content-Length/EOF/closure, CRC, encrypted/symlink/unsafe paths,
duplicate/unsupported members. Headers не включаются в BODY byte count.
Ровно README+dataCSV, exactдвеVXV vintage columns и README pair; никакого
current/extra/wrongseries fallback. Декодируются README и одна header line;
искусственные invalidUTF8/non-numeric строки после header остаются opaque.

Подписи двух старых CSV и metadata проверены по bytes/header без numeric rows.
Header/schema успех не подтверждает cells-after-vintage/window/NA/revisions
или историческую публикацию: отдельный offline numeric grant обязателен.
source/model/predictor/final admission остаются false.

Независимые fixtures адаптированы из прежней проверенной VIX подготовки к
отдельным VXV модулям, дополнены wrong-seriesVIX case. Fakeopener не выполняет
HTTP. `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_vxv_pilot_review.check`
и тот же с --check — PASS, HTTP0/numeric0. Primary synthetic тоже PASS.

Точные замороженные primary SHA256:

- PLAN.md: `b4e9f4a13e6ff7512d0c78564383432e0d07c5b31e2d11bb119aea9896cd079e`
- contract.py: `6b7c555225cea6476e210dd1095d289ee46f440169f73252fc9c9226f4a5ded7`
- transport.py: `7185ed27334473f507efc73f9cdd121e3f01b5843a5888a17b9c4631077f448f`
- driver.py: `f9554359e868f15dc1eb7527f1ba18cca77e7f0a5e83b63fcd270e66861f8795`
- synthetic.py: `4c49b48df55515665d53213e40a7913e0f02e21d567a3e9c9cdfb5947347e06a`
- reference_bindings.json: `9f2d4ba6fd9eeb5f2fc7af2406d2351fbea346c7b2d61cdc9d987986903cc891`
