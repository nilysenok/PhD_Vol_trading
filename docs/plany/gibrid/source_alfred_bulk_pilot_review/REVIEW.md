# Public bulk pilot: independent static/pure preparation PASS

Реальных HTTP/POST/download в этой проверке0. Numeric observation values
не парсились. Успешная anonymous POST доставка ещё не проверена; допуска
source/model/predictor нет. Validation разрешает подготовку, а не сеть.

## Форма, режим и явный выбор snapshots

Независимо проверено сохранённое тело официальной формы347459bytes/SHA:
одна POST download form с action того же URL,8 ожидаемых form[...] полей,
без hidden/APIkey/token fields. Текущий код принимает этот реальный HTML,
а не только синтетический пример. Search/newsletter формы не отправляются.
Fresh GET должен снова пройти тот же schema/method/action/option-label gate.

Payload задаёт только VIXCLS, lin, observation2014-05-17..2018-01-03,
entered_vintage_dates='2014-06-07 2018-01-03', file_type2=All Observations,
file_formatcsv=Zipped CSV и пустой submit. Это UI поля и подтверждённые
labels, не перенесённые API file_type/output_type conventions.
Multiselect явно cleared: отсутствующее successful control при нулевом
selection не переносит GET defaults; synthetic с CURRENT selected не
добавляет его в POST. Server поведение дополнительно проверяется exact2
vintage columns и README до какого-либо numeric parse. Unknown/unnamed
hidden или duplicate fields, mode-label drift вызывают STOP до POST.

Одна fresh anonymous cookie jar не загружает пользовательский профиль.
Auth/APIkeys/UA override/JS, newsletter/savegraph/publish и extra POST
не используются. Максимум GETform+POST+один same-origin302 GET artifact.
303/другие redirects, loop, userinfo/fragment/external origin, encoded
save/publish action paths/query вызывают STOP. Actual response.geturl
должен совпадать с requested URL; автоматические redirects отключены.

## Byte/ZIP scope и разделение фаз

Accepted caps: HTML500000, ZIP512000, POST302body16384bytes. Aggregate
наблюдённых BODYbytes1028387 включает3 возможных sentinel+1; failed/partial
bytes входят в тот же счётчик. No read(0) false EOF: exhausted aggregate
STOP до принятия обрезанного valid ZIP prefix. Headers не выдаются за
измеренные transport bytes. Это отдельный pilot budget, не расширение
или заимствование RecoveryV2 cap2MB. Prior probes остаются отдельной историей.

ZIP<=8members и declared/actually-read total<=5000000. Все names/normalized
paths/compression/encryption/symlink/duplicates валидируются до чтения
members; только STORED/DEFLATED. Bounded member streams проверяют EOF/CRC;
members не извлекаются на filesystem. Нужны ровно README и data CSV,
плюс допустимые directory entries в общем member cap.

Первая фаза декодирует только README metadata и bounded header bytes,
не CSV rows. Header должен содержать ровно observation-date и две exact
VIXCLS vintage columns; current/extra/wrong series/date и неоднозначный
README STOP. Synthetic invalid UTF8/ненумерические markers ПОСЛЕ header
остаются opaque и не требуют numeric parser. Непредусмотренный формат
означает STOP с сохранением ZIP, а не новый export или автоматический retry.

Отдельный будущий offline numeric grant нужен для Decimal/NA/date-window
parity и проверки, что nonmissing observations не позже vintage каждой
колонки. В широкой таблице даты после раннего vintage сами по себе
возможны, но не известные раннему vintage значения. Оба старых single-CSV
reference SHA/metadata/windows и их headers проверены без numeric rows;
поздняя широкая таблица не backfill ранней информационной истории.

## Redaction, повтор и guard

Cookie values/полные headers/redirect URL query values и opaque path
сохраняются только в ignored local_raw. Public log содержит marker/hash
artifact path, query field NAMES и hashes, а не token/cookie values.
Независимые synthetic secret markers в public log отсутствуют.
Прямой POST возвращённый ZIP либо302 artifact оба проверяются одинаково.
Обычный/ошибочный response закрывается, partial body сохраняется.

Main без --download-root-authorized останавливается ДО Transport. Сеть
требует отдельного root запуска после commit: HEAD bytes всех6 primary
files и review должны совпасть, primary SHA в review совпадают, references
проверяются по opaque SHA. Положительная fake-git fixture — metadata-only,
она не создаёт настоящий root grant и не делает request. Повторный запуск
при любом local intent/body/metadata output запрещён; hard interruption
не разрешает повтор неизвестного attempt.

## Итоговая независимая проверка

Saved real-form proof; explicit payload/default clearing; duplicate/hidden/
label guards; invalid current/extra headers; bounded/unsafe ZIPs; directZIP
и302flow; no secondredirect/auth/externalwrites;6 fake transport cases
(closure/partial/finalURL/sentinel/budget/tokenredaction);7 sealed-path и3
review mutations; no-root-flag-before-transport — PASS под -W error.
Primary synthetic suite также выполнена с socket.connect запретом: network0.

CHECK: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_pilot_review.check --check`
validation.json содержит exact primary_sha256 для PLAN.md,contract.py,
transport.py,driver.py,synthetic.py,reference_bindings.json.
До root commit/отдельного запуска HTTP остаётся запрещённым. Ни успешная
подготовка, ни будущая metadata доставка не дают source/model admission,
не меняют V2 ledger/budget, frozen839, H152 или final/OOS gates.
