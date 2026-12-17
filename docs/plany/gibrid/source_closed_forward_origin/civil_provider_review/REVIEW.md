# Civil morning provider — независимая предкритика

Условно пригоден как инженерный проект. Численного/source/final admission нет;
HYBRID_COMPATIBILITY_PENDING остаётся. Прочитаны BLUEPRINT.md/pure.py и
pair591.query/labels/training только как исходный код, без рыночных значений.

## UNKNOWN достаточно: ABSENT доказывать не нужно

Можно вообще не реализовывать ABSENT_FINAL в минимальном teacher API.
Начальное состояние каждого (d,i) — UNKNOWN. Только положительный receipt
bar_date=d переводит его в PRESENT с immutable receipt ID/known_at.
Teacher eligibility = PRESENT с known_at<cut AND прежняя maturity/quality/
path/source маска AND реально сохранённая собственная выдача. UNKNOWN имеет
нулевой вес и не вызывает target lookup/счётчиков; это не утверждение, что
торгов не было. Receipt может позднее сделать его PRESENT только для будущих
cut, без изменения уже закрытых banks/выдач. Устаревший fit не пересчитывается.

Так civil-only даты без origin bar не создают ни одной обучающей строки.
Следовательно, дополнительным выдачам не нужен отрицательный session oracle.
Из Blueprint можно убрать обязательность final status для каждого дня и
п. (b) о final origin-bar status, заменив положительным receipt контрактом.
ABSENT_FINAL допустим как необязательная диагностика только при отдельном
источниковом доказательстве, без роли в learner.

Нельзя путать это с гарантией полноты: для DEV equivalence каждый прежний
допущенный teacher обязан получить тот же PRESENT до того же cut, и все
использованные session/target prefixes должны быть полны по отдельному
контракту. Если старый teacher остаётся UNKNOWN, bank уже иной: parity STOP,
а не допустимое исключение. На исходном benchmark UNKNOWN/STOP прогноз
также не удаляется из оценки. Никакой final completeness этим не доказано.

## Причинная эквивалентность и horizon

Индукция по receipts и fitcuts корректна при совпадении разрешённых pre-origin
prefixes, старого расписания и отсутствии request-driven side effects.
pair591.query использует searchsorted слева и raw bar<s, не требует строки
в s. pair591.labels использует RV[index(s)+h] только при наличии personal
строки s. Это точечная RV h-й следующей personal session, не сумма/среднее
RV за h дней. Для PRESENT-origin civil определение target строго после d
совпадает с прежним h. Для отсутствующего personal origin новый target
можно хранить как delivery metadata, но не подставлять в старую training/
scoring маску: прежний labels в такой ячейке даёт NaN/NaT.

Weekend выдача допустима, но не вызывает XP transition, обновление fitted
коэффициента, нормировок, счётчика D/n, source/nuisance обучения, teacher
bank, selector или calibration. State обновляется по новым receipts ровно
один раз независимо от query; перед fitcut обрабатываются те же разрешённые
receipts, даже если на нём нет утреннего request. Временные/query covariates
могут меняться; на старом origin обязаны совпасть с прежним кодом.
Branch warmup/validation/outer и crossquarter maturity правила не меняются.

Нужен собственный append-only issue ledger: teacher denominator/его hash
сохраняются в момент фактической выдачи, никогда не восстанавливаются новым
snapshot на fitcut. pure.bank сейчас вычисляет snapshot заново; это полезная
синтетическая модель, но ещё не реализация immutability. Одинаковое значение
новой версии bar не является duplicate того же hash: strict provider должен
STOP и на такой version change, если bar уже потреблён. pure.consume пока
сравнивает лишь value и этот случай не покрывает.

## Минимальный исполнимый контракт следующей карты

1. Requests: фиксированные civil mornings×17×3, timezone-aware09:00 Moscow,
   branch-isolated; ни original benchmark, ни текущий/future bar не выбирают
   requests. Benchmark membership загружается только в evaluation adapter.
2. Receipt: bar_date/ticker/value/version/hash/available_from; одинаковый
   ID/hash — no-op. Revision потреблённого bar или out-of-order вставка до
   последнего consumed personal bar — typed global STOP до следующей выдачи/
   fit. Strict available_from<issue/cut, детерминированные ties. Historical
   canonical final CSV сам по себе не доказывает delivery clock/completeness.
3. Native view: sorted unique personal bars с bar_date<origin, разрешённые
   receipts; отдельная positive PRESENT map. UNKNOWN не ABSENT. Нельзя
   молча считать пропуск source bar отсутствием session и сдвигать h.
4. Issue ledger: immutable key(branch,d,i,h), feature/state/source/parameter
   hashes, denominator либо typed STOP; повтор с иными байтами — STOP.
   Extra requests не попадают в parameter/sample/state update APIs.
5. Teacher materializer: сначала positive PRESENT и own issued denominator,
   затем прежние maturity и quality, фактические target receipts/полнота
   session clock; все bank keys/weights/cuts и target dates подписываются.
   Никаких replacement/counterfactual teacher forecasts на прошлом cut.
6. DEV metadata/issue replay до любых новых quality: native versus civil на
   всех54 прежних ключах, exact feature/state/source/teacher-key/denominator/
   parameter/forecast сравнение, включая частичные имена и cut boundaries.
   Для extra requests отдельно доказать нулевой вклад в каждый fit. До этого
   нет утверждения causal DEV parity и нет production learner допуска.

## Lagged closed predictor остаётся отдельным каналом

C_h(u) допустим лишь при доказанном actual available_from<issue(d), включая
feature/fit/HP/version clocks. u<d само по себе этого не гарантирует.
Сохраняются original origin, h, target-rule и provenance; target date до
receipt UNKNOWN и не передаётся feature API. Нельзя выбирать u по realised
native target или использовать error/future Y. Его старый target нельзя
назвать Y_h(d). Все controls обязаны получать один и тот же known stream,
mask и значения. Любое влияние на F fit/selector требует новой квалификации;
bounded head proof сам по себе не снимает composition/source admission.

Проверки: primary pure.py под -W error PASS; независимый check.py здесь PASS:
UNKNOWN/positive-only bank equivalence, pending targets, immutable issue ID,
no-op exactduplicate, same-value newversion STOP и late insertion STOP.
Это искусственные records, не actual delivery/DEV/historical completeness.
