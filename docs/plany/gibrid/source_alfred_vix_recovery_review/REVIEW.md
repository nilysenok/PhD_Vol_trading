# Recovery V2: независимый engineering review

PASS подготовки для code digest
1ff301ff26bd3f7d48fb39f6658b36aa4bbf45db8d1c73973e13bbf2834467de.
HTTP не разрешён этим review; требуется отдельный root grant после commit.
Original URLError cause=UNKNOWN: сохранённый V1 result не содержит reason.
Успешные DNS/TLS сейчас не восстанавливают причину прежнего отказа.
Самостоятельно DNS/TLS/HTTP повторно не вызывались.

## Неизменная исходная история

Независимо проверены372 result/intent/body identities, opaque SHA и public
cookie exclusion без разбора quote values.371ACCEPTED включают2 verified
pilot reuse;1REJECTED — VXVCLS_2015-03-02. NETWORK attempts370. Orphans/tmp0.
Точный unattempted set1932 keys; разрешаемый новый scope1933requests:
один явно связанный retry прежнего failed key плюс1932 never-attempted.
Старый rejected/первый log не изменяется и не заменяется успешным ответом.

При полном будущем сборе получится2304 unique verified keys и2305 logical
attempt records, включая2reuse и1oldfailure. Network attempts2303 — это
первоначальные2302 плюс один отдельно разрешённый retry, не auto retry.
Новые failures не дают права на attempt3 или повтор текущего incomplete.

## Обязательный contract до будущего grant

Отдельный append-only ledger принимает371 byte-exact accepted seed с
linkage на original result/intent/body SHA. Старый reject сохраняется
только как prior failure, не маскируется seed success. Failed key до
разрешённого retry отсутствует в новом output; provenance attempt2
ссылается на original failed-result SHA и отдельный root grant.

Общий2MB body budget: seed responses считаются один раз, old rejected
observed bytes также считаются, затем все новые successful/failed bytes.
Original0-byte failure не освобождает от general nonzero-failure test.
Old/live orphan нельзя повторять; corrupted/incomplete seed или незавершённый
новый intent означает STOP. Любой overwrite запрещён.

Новый transport не меняет signed exact URL/header/clock/date/numeric gates.
Он сохраняет ограниченный sanitized reason trace и закрывает resources.
Raw cookies остаются локальными; exception trace не публикует headers.
Grant должен связать oldledger seal/failure SHA, exact recoveryplan,
code/review SHA и sealed commit. Ни код, ни independent preparation PASS
сами не открывают HTTP. Source-model/predictor/final gates остаются false.

Исходный источник/методика и numeric models не меняются. Текущий review
касается только восстановления bounded source collection, без новых
model/Y/forecast/quality reads и без утверждения причины прежнего отказа.

## Найденные до запуска gaps закрыты

1. Добавление нового intent/body/tmp в старый ledger теперь обнаруживается
   exact live file-set equality, а не только hashes прежних имён. Независимые
   addition/removal fixtures проходят без изменения реальных old files.
2. Retry result требует attempt2/previous-failure SHA и immutable resolution
   outcome. Hard stop между result и outcome не разрешает незаметный resume;
   missing/corrupt outcome вызывает STOP без повторного HTTP. Fresh attempt
   обязан иметь attempt1 и previous=None; original reject остаётся неизменным.
3. Sanitized reason удаляет весь Cookie/Set-Cookie header до конца строки,
   включая несколько значений через semicolon, до удаления control chars.
   Тип/errno/ограниченный detail сохраняются. HTTP200 и HTTPError resources
   закрываются, partial read bytes сохраняются прежним signed bounded_read.

## Независимая итоговая проверка

Все реальные old artifacts только хешировались/проецировалась публичная
metadata, численные quote values не парсились независимым checker.
Pure seed/durability/budget fixtures используют только artificial quotes.
Проверены31 sealed code/plan/review path mutation,16 grant mutations,
один metadata-only positive grant fixture (не настоящий grant),3 mocked
transport cases, seed never-repeat, old reject immutable, attempt2 linkage,
непустой inherited reject budget, STOP до запроса при нехватке reserve,
no-orphan-repeat и sanitized reason. Socket connect заблокирован, HTTP0.

Root grant связывает original/recovery plan SHA, oldseal/failure SHA,
controlled retry key,1933/2303 limits, code/review digest и ancestor commit
с byte-exact git bindings обоих поколений code и plans. Старый V1 grant
не открывает V2. Same-key retries кроме одного prescribed attempt2 нет.

CHECK: `python3 -W error -m docs.plany.gibrid.source_alfred_vix_recovery_review.check --check`
validation.json содержит recovery_preparation_passed=true,
network_collection_authorized=false, source_model_admission=false,
predictor_admission=false. Численные модели и их gates не менялись.
