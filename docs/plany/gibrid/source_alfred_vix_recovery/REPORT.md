# V2 engineering recovery подготовлен; новых data HTTP нет

Разрешены и выполнены только DNS +одна verifiedTLS handshake (5s timeout):
хост доступен сейчас. Это не доказательство причины старого URLError;
originalcauseUNKNOWN сохранён. Диагностика в CONNECTIVITY.json.

Старый ledger и STOP запечатаны неизменяемым OLD_SEAL. Новый exact plan:
371accepted seed,1explicit controlled retry,1932fresh. Original rejected
не копируется как accepted и не перезаписывается. Первоначальный failure
остаётся в source_alfred_vix_dense/work и связан полным result SHA.

V2 runtime numeric/header/date/URL gates импортирует из подписанного V1.
Изменения — sanitized error reason/errno/detail, resourceclose, новая
append-only resolution и global budget с учётом inherited oldreject.
Синтетика покрывает ненулевой rejected baseline/no seed doublecount,
missing/corrupt resolution, exact old-file-set, multicookie sanitation,
transport close/partial,11grant bindings и actual 371accepted byte-exact seed
во временной копии. Реальные sockets в synthetic заблокированы.

CHECK:
python3 -W error -m docs.plany.gibrid.source_alfred_vix_recovery.synthetic
python3 -W error -m docs.plany.gibrid.source_alfred_vix_recovery.cli

SYNTHETIC_REPORT.json фиксирует code/plan hashes. Data HTTP 0, модельные
цели/прогнозы/fit/scoring не читались. Old numeric records не изменены.
Нужны independent review/root freeze/new grant до новой data HTTP попытки.
