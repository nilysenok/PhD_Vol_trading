# Независимый план tests44 — oracle сначала, source44 ещё не читался

Регистрация: CARD44 commit6004b9ae1; baseC02 WPA504p50, fixedS3h.
Admissionfloor остаётся51.882352941176464%, новый C02 dev52.570588…
только сравнительный контроль.12dv12raw,3 самостоятельные идеи,
strict dv-only/full/halves/ret, никаких новых исходных метрик.
Тестовая синтетика из заранее заданных массивов, без parquet/сети.

## Собственный oracle — независимые математические контракты

A. Медленный rank-oracle на таблице известных закрытий: прямой
порядковый rank HH126 и log-return L63/126, прежнее смешение рангов
после отдельного чтения СТАРОГО договора ch (не source44). Именной
контракт rm отделён от a63. Контрпример: две бумаги одинаково abs63
положительны, но ранги63/126 меняются местами; третья отрицательна
по63, положительна126 и ДОЛЖНА остаться недопущенной при rm126.
Для127close проверяется первая допустимость;126 недостаточно.
Отбор4/5 должен включить новую бумагу/дни, не только ослабить веса.
Аллокация известными состояниями: один/два/пять сигналов, половинный m,
пустые места, cap50%, сумма<=1, никакой tiny-anchor позиции.

B. Scalar oracle проходит исходные фазы независимо от seat, state
{F,H,armed,first_arm_index,latched}; prices толькоH4close. Известная
лента: F100→103→102→101.5→110 приA2/Q50 закрывает на101.5,
возврат110 НЕ открывает до исходногоb0. ПриA4 arm на103 нет, ряд
отличается. ВеткаQ75 закрывает уже102. Равенство порогу входит.
Ряд с huge high при flat close не armed/не закрыт. m не меняет F.
Разрыв seat/drop/readd внутрифазы не reset; новыйb1послеb0 reset.
Исполнение: решение послеclose, следующийбарp; выход не вырезает
предшествующийgap/D/cost. Float comparisons по заранее объявленному
числовому допуску, не подгонять границы под implementation.

C. Scalar sorting oracle на отрицательных log-return; total=sumloss,
top3 по сортировке, без обрезки денежных P&L. Ленты с одинаковой
суммой loss и одинаковыми gain:6равныхloss даютJ=.5,3loss даютJ=1;
12равныхloss J=.25. При no loss J0. Точные .5/.75 включаются.
W63/126 requiresW+1 own-close, предыдущие даты<signalday;
future/currentday huge loss не меняет прошлый допуск. Short-history
отказ; NaN/0/negative prices ошибка, не clamp/skip. Wholephase
reject сохраняется после улучшения статистики доb0.

## Метаморфные и мутационные требования

Менять по ОДНОЙ ошибке в отдельной временной копии/new monkeypatch,
исходный ROOT не мутировать. Каждый мутант обязан нарушить заранее
тот же assertion known answer; тест не должен просто узнавать имямутации.

A: rm→abs126, всегдаrank63,rank-currentday,tie-reverse,историяW,
толькоNмасштаб бездобавлениябумаги,cap/leverage,ослабленныйmin20/WPA.
B: максимумhigh, Factualseat, runningF, reentrylatched, resetonseat,
выходдоclose/удалениеgap,армсброшенприоткате. Условие armnext может
быть поведенчески избыточно приQ<1 иHclose: на новомпике retrace нет;
не выдумывать различимый numerical mutant, отдельно проверить APIstate
или доказать эту эквивалентность и сохранить контракт temporal order.
C: top1/top4,totalabsreturns,sumgains,trimloss изP&L,windowW-1,
currentday,meanactive,ежедневнаямаска,неполноеокно/flatNaN.
Общие: filtered WPA self-feedback против прежнего shadow, rawвыбран
при betterK,dvдопуск поactive вместо17,floorC02 вместостарогоS4x,
Sharpehalf<.92,capturefraction belowfloor, ret<14.8,nextadmitted,
Kбезсебя/диагонали,У6/почтидубльиnextreserve/exhausted.

## Сквозные synthetic и integration

Собственные17 OHLC историй, цельныеH1/H4/day,дваполупериода при
достаточной длине. Никаких live loaders. Проверить все24inputs
дескриптор→feature/phase→WPA→monthrank→S50→close/next→orig17sidecar.
Own bar execution oracle отдельно от авторскихbar_series на малой
known tape: rawloggain+netDholder,комиссия.0005*delta,entries,meanP/M.
Не называть эту синтетику полной независимой рыночной проверкой.

Append: изолированный tempкопия/миниреестр,append24,старыйprefixbytes,
колонки/номера/порядок,repeat-refusal,точныйsidecarorig17/calendar,
rawнеуспеха,controlнеattempt. Fullcopy fixture по существующему
integrationAPI после его чтения, все writes толькоtemp; fingerprint
ROOTbefore/after. Типичная потенциально дорогая интеграция отдельным
testfile, но не исключается из окончательного полного новогонабора.

## API согласование и пределы

После фиксации этого плана спросить kodir о публичных signatures/
возвращаемых shapes grid44/features44/positions44/selection44/append44.
Потребуются чистые функции или adapter только в tests; нельзя
потребовать production переписать логику под oracle. При расхождении
карточка/knownanswer приоритет, дефект пересылается автору, сам source
не чиню. Оркестратор root разрешает отдельный1syntheticпроцесс только
после готовности source и GO, учитывая второйслот аудита43.
Без runtime сейчас. Итог gates пока0/8, передачаподготовки, не ready.
