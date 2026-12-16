# Dense collector подготовлен; сеть не запускалась

Реализован только source collector по frozen 2304keys/2reuse, без изменений
signed method/pilot inputs. HTTP закрыт отдельным root admission после
independent review/committed bindings. source-model/predictor false.

Проверки runtime: request/final URL,status,type,size,exact historical
header до CSV remainder; все даты/window до numeric parse; finite/NA.
Pair scheduler с 2workers/26 date chunks,30s; бюджет 2 МБ с резервом перед
парой, без redirect/autoretry. Persistent worker intent/result защищает
от потери in-flight результата и повторной отправки orphan.

Синтетика PASS:19 protocol/date/clock mutations до Decimal;5invalid
numeric/sign cases; pre-first current fallback с malformed numeric token
не доходит до числового разбора/следующей пары. Проверены graceful drain,
hard-inflight STOP, safe resume/no repeat, body tamper, total-budget STOP
до transport, oversize capture, timeout persistence,26 date chunk/max 2 workers,
NO_COLLECTION vs NA/empty, no carry и public cookie removal.
Две actual signed pilot reuse проверены offline во временном ledger.

Network grant mutations/commit+review binding проверены на artificial
fixtures. Реальный socket.connect запрещён на протяжении synthetic run.
Новых source/network/model/RussianY/fit/scoring операций 0. No work/ archive
не создавался; synthetic artifacts сохраняют только результаты проверок.

CHECK:
python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense.synthetic
python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense.cli

Итог SYNTHETIC_REPORT.json. Следующий gate — independent review/root
commit; затем только отдельное сетевое решение. Сейчас network false.

Первичная независимая проверка выявила потерю IncompleteRead.partial.
Исправлено сохранение bounded prefix/status/headers/error для HTTP200
и HTTPError; reported partial length/hash сохраняются и входят в бюджет.
Четыре transport-level fixture (оба статуса/oversize) проходят без HTTP.
Первичный отказ сохранён reserve в INITIAL_GAP.md, не заменяется успехом.
