# FINITE_STATE_EQUIVALENCE: научная предкритика и pure preparation PASS

Actual numeric reads/model/Y/HTTP0. Первый strict full-grid result остаётся
FALSE с прежним SHA; он не переклассифицирован. Новая подпись разрешает
подготовить отдельный finite-only certificate, не actual запуск или
source-model/predictor admission. Нужен отдельный root freeze/grant.

## Почему такая область сравнения допустима

Официальное описание ALFRED All Observations в BULK_DOC_NOTE и полученный
README задают общую observation-date axis и vintage columns. Само наличие
даты в широкой таблице не удостоверяет существование отдельной provider
row в каждом раннем vintage. Пустая cell может быть carrier padding;
из неё нельзя восстановить hidden provider-row existence либо публикацию
explicit NA. Поэтому literal raw grid/NA trace и finite information —
разные объекты. Равенство первого по-прежнему опровергнуто; второй можно
проверить отдельно, не выдавая его за полноту исходных snapshots.

Для выбранного D и ТОГО ЖЕ полного окна [D−21,D] определить M_D как map
observation_date→точный Decimal всех немissing numeric entries. Никакого
пересечения двух carrier grids: любое finite extra/missing date либо
value mismatch отвергает certificate, даже если latest value не изменился.
Malformed/NaN/Inf не исчезают из map молча, а вызывают STOP. Ноль/negative
остаются finite и сравниваются точно; требование positivity для log model
должно быть отдельным gate, не превращением таких значений в NA.

Один разрешённый caller view P_D(M_D): LAST_FINITE21_V1, last-known-finite
внутри fixed21-day lookback, его СОБСТВЕННАЯ observation_date, value,
known/status, vintage и age_at_vintage_days=D−observation_date. Если M_D
пуст, NO_FINITE_IN_WINDOW с value/date=None; отсутствие collection —
typed STOP, не этот empty state. Lookup не расширяется за D−21 в поиске
удобной finite quote. Окно inclusive, исходный cosd=D−21 не меняется.

Это information-discarding projection, не заполнение отсутствующей row:
новая observation на D не создаётся, older date не переносится на сегодня.
При origin s возраст вычисляется отдельно как(s−D)+age_at_vintage_days;
нельзя незаметно использовать D-age как прежний s-age. Vintage clock
остаётся прежним условным ALFRED civil-day D+2, не first-publication time.

## Строгое causal ограничение

P_D зависит только от выбранной colD, finite entries с obs≤D/window.
Удаление/перестановка/изменение поздней vintage column и добавление
NA-only union rows, даже obs≤D, не меняют НИ ОДНО поле P_D. Сам selected
column nonmissing future cell вызывает STOP ДО Decimal. Counts/last-row
age/latest-rowNA/raw missingness/размер carrier table не входят в P_D.

Outer acquisition completeness/identity проверяется отдельно: missing
requested column, unverified SHA, неполное receipt или wrong schema —
STOP source acquisition, никогда source-known=false для модели. Тест
projection на удалённой late column относится к математическому P_D для
полной SELECTED colD, а не разрешает игнорировать нарушенный batch contract.
Global protocol completion не превращается в индивидуальный predictor.

Raw ABSENT_ROW и CELL_MISSING_TOKEN сохраняются разными audit statuses;
последний НЕ называется доказанной historical provider-NA publication.
Trace и reference rowcounts запрещены в known gate, active/support counts,
модельных c/features, selectors и masks. Их можно читать только при audit.
Следующий consumer должен получать узкий P_D, а не certificate dict целиком.

## Почему это не ослабление Г006

Г006 требует доступного информационного множества, явной истории источника,
сохранения целей/периодов и запрета future information. Извлечение старой
известной finite quote с её реальным age не меняет российскую Y_h,
не добавляет будущего значения и не исключает неудачные target rows.
Source representation пересмотрена после обнаружения форматного различия,
до actual Decimal comparison и model fit; это надо честно сохранить в истории.
Номинальные p/quality/общая полезность options information отсюда не следуют.

Это НОВЫЙ API. Старый V2 MetadataArchive.state, где latest-rowNA может
давать known=false, не backward equivalent. Нельзя тихо заменить его
P_D и перенести прежний admission/forecast counts. Новая source card,
проверенный adapter и прежние модельные gates обязательны. Для paired
VIX/VXV нужны совпадающие observation dates в одной admitted vintage;
два independently-last-finite разных дней не превращаются в синхронную пару.

Exact M_D equality на двух pilot windows достаточно для P_D equality
там, но не для всего daily архива, иных vintages или VXV. Потеря raw NA
информации сознательна; её возможная экономическая полезность не доказана
и не сохраняется этим certificate. Нельзя называть результат полным
равенством informational sigma-fields/исходных real-time provider feeds.

## Независимая pure/guard сверка

Artificial fixtures подтверждают независимую literal P_D реализацию,
изменение/удаление/reorder late columns и160 дополнительных NA union rows,
перестановку row order, fixed boundary D−21 и future0→STOP до Decimal.
Тот же artificial NA-vs-absence случай остаётся strictFALSE, finite
certificatePASS с разным trace. Earlier finite change/extra/missing point
отвергаются, даже если последнее значение совпадает. Это не latest-only
или favorable-subset comparison. Carrier fields в7-field API отсутствуют.

19 sealed paths и14 grant/ancestor mutations, no-grant-before-bodies,
no-overwrite-before-bodies — PASS. Root grant связан с own+strict dependency
code/PLAN/schema/reviews/manifest и ORIGINAL strictFALSE, включая его
Decimalcalls0. Original strict SHA проверен неизменным до/после tests.
Positive fake-git fixture metadata-only; actual runner не вызывался.

CHECK: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_finite_review.check --check`
Py_compile PASS. validation.json: preparation_only=true,
actual_numeric_admission=false, source_model_admission=false,
predictor_admission=false. Code digest/исходный strict SHA зафиксированы.
До отдельного root grant actual finite comparison не разрешён.
