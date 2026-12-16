# Независимая приёмка подготовки dense collector

PASS подготовки для code digest
68349f51b3bbda14574de74fdde13ba12b7fd2bd37e4078e04f201eb6b322726.

Область: только исходный код, искусственные transport/admission fixtures,
план и два уже проверенных pilot reuse. Реального HTTP и модельных данных
нет. Эта приёмка сама не разрешает сеть либо source-model/predictor input.

## Проверенные границы

Frozen request plan: 2304 keys / 1152 origins; две exact reuse и 2302
новых одиночных запроса. Scope ограничен D=origin−2, 2014–2018.
HTTPTransport требует отдельный root grant до construction; CLI без
--collect проверяет только план. Grant связывает scope, code digest,
request-plan SHA, independent review SHA и commit-ancestor. Каждая sealed
code/plan/review path сравнивается с git-show byte-exact. Независимые
mutations по всем этим путям проверяют STOP. Положительная synthetic
fixture удостоверяет только metadata binding; никакой реальный grant
при её выполнении не создаётся.

Runtime проверяет request=final URL, HTTP200, application/csv, 8000-byte
limit и exact series/vintage header до CSV remainder/Decimal. Все даты,
границы окна, уникальность и сортировка проверяются до numeric parse.
NA/empty различаются; nonpositive values вызывают явный STOP с raw body,
а не заменяются нулём/NA. Прежний current-header fallback обязан остановить
активную пару до следующей даты.

Append-only intent сохраняется до transport; каждый worker сохраняет body,
локальные raw headers и public result. Rejected result не повторяется;
intent/body без result означает NO_COLLECTION_INFLIGHT, не provider NA.
Graceful stop дренирует текущую пару, hard interruption не даёт autorerun.
Resume заново проверяет intent/key/body SHA и metadata gates.

Одна date pair в полёте, максимум два workers, checkpoint каждые 26 dates,
30s socket timeout. Перед pair резервируются 16002 bytes; failed и reuse
body включаются в общий 2 MB. Timeout не является wall-clock сроком всей
пары. NoRedirect и отсутствие retry сохраняют первую диагностическую запись.

Metadata API требует точный origin−2 snapshot. Нет carry предыдущего
состояния вместо недокачанного. Latest-row NA остаётся unknown даже при
last-finite trace того же snapshot; trace имеет собственный age.
model_states всегда STOP. Last-finite не доказывает ежедневную публикацию.

## Первый найденный дефект

INITIAL_GAP.md сохраняет независимый первоначальный failure: transport
терял IncompleteRead.partial. Подпись подготовки требует retention partial
bytes/status/headers/error в обеих HTTP200/HTTPError ветках; это проверяют
две независимые transport fixtures, без реального HTTP. Исправление
подтверждено: partial bytes/status/headers/error сохраняются; production
дополнительно проверяет четыре обычных/oversized partial cases и включает
reported byte count в ledger budget. В HTTPError mock проверяющего скрипта
первоначально отсутствовал file object, необходимый для полноценного
stdlib HTTPError.url; исправлена только конструкция mock с BytesIO,
ожидания retention и production код при этом не менялись.

CHECK: `python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense_review.check --check`

Будущее root network grant — отдельное действие после commit данной
подготовки. Source-model и predictor admission требуют последующего
полного источникового аудита и не следуют из collector PASS.

Финальная проверка: 19 protocol/date + 5 numeric mutations, 18 sealed-path
mutations, 12 admission mutations, pair/durability/budget/interrupt/reuse
fixtures и 2 независимые partial-read fixtures — PASS под -W error.
Socket connect запрещён во всех artificial tests; network calls=0.
