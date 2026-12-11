# S5/1734 independent R22 orchestration — checker verdict

Синтетическая проверка проводки PASS: закрыто 7/7 гейтов. Parent лично повторил финальные обе матрицы: 209 PASS за 563.58 s, exit 0; G7 закрыт. Проверяющий получил 123 PASS полным pytest за 259.31 s и отдельно 4 PASS новых saved-quantity negatives без повторного strategy run. Финальный набор 127, test/helper/source4 заморожены. Реальных R/V callbacks и market FD 0; active authority/config, canonical aliases/CEL/locks не создавались.

Новые четыре файла вызывают frozen собственный reference, не native financial engine. Actual rich callback под отравленными E/CP/I/P проходит: один reference вызов, 20 детей, 28679 строк book, W5 снимает 7, netting 0.0003330000000000069. Реальные временные FD подтверждают 22 источника, передачу raw index/DPS и сохранение typed selected refs. Отдельный полный fake stage создаёт 22 own/440 childpaths. Untouched native 22 на тех же искусственных выбранных входах использован только как проверочный oracle; saved comparison проходит без пересчёта.

Shared границы раскрыты: frozen runtime/bootstrap, bounded readers, canonical normalizer/metadata и hash/fsync/artifact primitives. Сигналы, прошлый отбор, relative/growth/исполнение, DPS mapping, книга/метрики/W5/IRAO остаются собственными. Frozen reference 5, shared author 7 и старые 82 сверены с неизменными bytes; старое полное математическое покрытие не редактировалось.

Найдены и исправлены в новых файлах: SHA authority повторно открывал path вместо хэширования parsed bytes; пустой selected set проходил saved validator; неправильная длина/NaN child evidence не отвергалась; недоставало раннего pinned compiler context и двух metadata guards (distinct run_id, proof SHA format). В checker fixtures исправлены устаревшие git stubs, None вместо path и pandas до-I-bootstrap; проверки не ослаблялись.

Архив проверяет root/config/request/source/cache/input/case bindings,timestamps/positions всех 17 бумаг,20 детей, weighted journal и метрики. Ошибки, baseline mismatch, прерывания, existing OUT и повторный worker учитываются без hidden retries. Missing author даёт DEFERRED и сохраняет own bytes. Подложенные child/timestamp/net/journal расхождения обнаружены; законный NaT открытой серии принимается, выдуманное исполнение — нет.

Личный CHECK parent выполнен из gl3-v-diap:

```sh
python3 -m pytest tests/diap/test_s5_1734_r_only.py tests/diap/test_s5_1734_r_independent_run.py -q
```

Durable proof: `krugi/s5_1734_r_independent_check_proof.json`, SHA256
`7830607d325cbe06b26047fcd40109bde127cf8b00358c35b51ca6a782707da3`.
В нём source16, test-proof closure (включая checker helper), оригинальные 3 JSON и их hashes. `tests_sha256` — closure bundle, не только один test-файл.

Отдельная родительская evidence: `/tmp/diap_s5_1734_parent_combined_final.log`; личные root proof SHA/bindings/closure проверки PASS. Исходный proof783 сохранён неизменным: его прежний PENDING не заменяется поздним результатом parent.

Не сделано: metadata stage с настоящими committed config/proof/approval, baseline extraction из разрешённого R-only artifact, R22/own22 и V. Даже полный combined PASS не выдаёт execution permission: нужны отдельные stage review, parent GO и слот. RAW воспроизводимость не сертифицирует экономическую правильность IRAO unit-gap/ставки или денежную потерю капитала.
