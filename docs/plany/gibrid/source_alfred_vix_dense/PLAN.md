# Подготовка dense collector без сети

Владение: только source_alfred_vix_dense/. Подписанные method/pilot inputs
не меняются. Frozen request plan:2304keys/2reuse/2302new,1152origins.

1. Contract проверяет hashes и точные request keys/window/origin clock.
2. HTTP admission требует отдельное решение root после independent review
   и commit. Сейчас такого решения/файла нет. Imports не делают сеть.
3. До numeric parse: request/final URL,status,type,size,exact header,
   затем dates/window/duplicates/sort. Current fallback немедленно STOP.
4. Intent/result/body каждого worker persistent и immutable; graceful
   interrupt дренирует только текущую pair, hard interruption оставляет
   NO_COLLECTION/in-flight без повторного запроса.
5. Pair scheduler,2workers,26 date chunks,30s,<=8000body и<=2MB total.
   No automatic retry. Raw cookie headers локальны, public metadata без них.
6. Metadata API различает missing collection, provider NA, provider empty.
   Source-model/predictor admission false; model API отказывает.
7. Synthetic gates/interrupt/budget/wrong-header fail до следующей pair.
   Independent review и root commit до отдельного сетевого решения.

Никаких запросов к источникам/методике/model/RussianY/fit/scoring здесь.
