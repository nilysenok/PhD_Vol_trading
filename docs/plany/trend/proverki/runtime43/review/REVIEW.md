# Staged runtime43 — независимый static review

Закрыто8из8 гейтов заданного source-only review. Реальные модели43,
рыночные I/O, smoke/controls/run24 этим reviewer не запускались.
Прочитан polnota.md; gates записаны до окончательного review.

Финальные файлы прочитаны целиком: runner.py/runtime_body.py/RUNTIME43.md,
MANIFEST.json и SMOKE_UNIT_ACCEPTANCE.json. Код science43 не менялся:
все12 SHA сверены с FILES.json, implementation.patch e98021cb… exact.
ROOT HEAD4bc3ee561, archive/docs pins перечислены отдельно в manifest.

Вердикт: контракт готов к ОТДЕЛЬНОМУ фактическому разрешению parent
на --smoke-only. Проверяющий не выдаёт GO и не запускает эту команду.
Существующий units acceptance фиксирует только принятое unit evidence,
не выдуманное model43_go=true. Явный CLI --go вместе с точным stage
исполняется только после нового решения parent.

Stage branches mutually exclusive; namespace получает stage/stage_base.
--smoke-only создаёт отдельный exclusive TMP каталог, строит исходный
global17 reference, оставляет одну торговую бумагу и тот же reference
object для12dv. Проверяются finite P/G и сумма весов ОБОИХ close/next.
Не вызываются measure_control/verify_control/run24/append после smoke.
Smoke success сам по себе не разрешает controls.

Controls требует другой stage acceptance + pinned успешный smoke receipt;
6 прежних точек close/next dates/P/G/C/E/M/scale exact против frozen
saved train, append0. Run24 требует следующий CLI GO, другой stage
acceptance и exact controls receipt; только эта ветка append24
TMP2529→2553. Все стадии используют тот же runtime-manifest SHA,
поэтому менять frozen inputs/docs между ними без отдельного review нельзя.
Предварительный opened=[] не объявлен историческим У6-допуском.

Train Arrow bound проверяется до reader в каждой OR-ветви; невалидный
timestamp/timezone/nanosecond truncation запрещены. Только прежние3
market input path + isolated old train dailyseries. Их frame fingerprints
совпадают с принятым precount. D.gate запрещён, saved gate/heldout/2022+
не читаются. Macro effective-rate остаётся отдельно от report RF.

Audit hook ограничивает записи stageTMP; старые copied series sealed,
pyarrow write guard и bytecode/cache TMP. Root source/registry/gate/card,
units evidence/acceptance и prior receipt SHA проверяются до/после;
source input stat(size/mtime/ctime/inode/dev) exact, all-data parquet SHA
не читается. Любой exception выходит ненулевым с traceback/terminal state,
каталог exclusive запрещает слепой повтор. Научные thresholds не менялись.

## Найденное и устранённое

Автор исправил только harness: старый полный stat_result включал atime,
который может измениться от самого чтения. Теперь stable tuple совпадает
с принятым precount; метрики/источники не менялись.
Первый собственный AST/text checker упал вG2, потому что ожидал старый
boolean model43_go. Parent явно подтвердил новый API: units JSON отражает
реальное принятое решение, model GO задаётся отдельным фактическим CLI.
Исправлен только checker API; --go/stage/receipt проверки сохранены.
После финального source43 identity check весь static checker exit0 G1–G8.

CHECK (stdlib AST/text/hash only, не import/execute harness):

```sh
python3 /tmp/trend43_runtime_review/check_static.py
```

Фактический вывод check_static_final.log: восемь G1…G8 STATIC PASS,
exit0. Автоматические структурные assertions дополняют семантическое
чтение всех branches; это не runtime proof прохождения будущих stages.

## Identity и будущая команда

Manifest a9005198ce4298fe8020e8a65579fcea684dca180dcf2551d40aa104e58b7f84
Runner54293486497648d56eecac6206f7197531bb26c537d2e636b67f5b06f9988406
Body f5731a1c6f7c2e3c562deca84635a448abb702b4f2e82ae6d1b737ffce7e078c
Acceptance3304a8d5b3ecdb9aede7ee8eb2999239b16fd76acc20cb96906dccfce067459d

Только parent после отдельного решения:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_runtime/runner.py --go --smoke-only --manifest-sha a9005198ce4298fe8020e8a65579fcea684dca180dcf2551d40aa104e58b7f84 --unit-acceptance /tmp/trend43_runtime/SMOKE_UNIT_ACCEPTANCE.json --unit-acceptance-sha 3304a8d5b3ecdb9aede7ee8eb2999239b16fd76acc20cb96906dccfce067459d
```

Пределы: source-only review не предсказывает успех моделей или отсутствие
ошибок runtime окружения. Старый conditional unit contract не становится
сертификатом всех corporate actions. Actual exd control не добавлен
по согласованному ограничению; synthetic cold exd43 ранее проверен.
ROOT source43/fullpytest остаются pending перед любым будущим gate43.
