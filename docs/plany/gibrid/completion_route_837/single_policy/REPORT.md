# Инженерный статус single-policy evaluator

Pure in-memory API реализован без project imports/readers и без изменения
legacy evaluators. CONTRACT.md фиксирует схему/маски/семьи до реализации.
Никакие исторические panels или forecast values не загружались.

Синтетика PASS: 9 metric rows,27DM rows; арифметика DM/NW/HLN иHolm
совпала с функциями, извлечёнными AST из znach/stat.core, без исполнения
их импортов. RMSE/MAE совпали с AST tab3.metr, включая pooled×1e4;
специальный unequal-calendar тест отличает их от mean personalRMSE.
Проверены zeroLRV, d_t sum=M17 difference, обе разныеHolm9семьи,
полнота27гипотез, отказmissingforecast/benchmark, duplicatekeys и16имён.

Команда: `python3 -W error docs/plany/gibrid/completion_route_837/single_policy/synthetic.py`.
Этот API снимает pure arithmetic/schema blocker. Не реализованы и не
подменяются production exporter, canonical benchmark joins/provenance,
source/model qualification, реальныеfinal comparisons или приёмкаГ006.
Нет fakeP22/P63; цели API сам не объявляет достигнутыми.
