# Подготовленный пакет открытия123 — сейчас не выполнять

Текущий canonical HEAD46f9dd76f — manual-doc-only protocol; реестр2553,
ворота122 и science неизменны. Full53691 завершён exit1:
1811passed/1 stale-DOC failure/4skipped, он не считается успешным.
Public --itog3 исправил только DOC204b; targeted node1passed и
CHECK58452=122OK не заменяют полный успех. Теперь actual full retry
session26829: serial whole pereschet с Pool2, затем41+41files parallel.
Сейчас он ещё выполняется, все4386 ROOT pins frozen. Этот пакет не выдаёт GO,
рынок/новые ворота не читает и не предсказывает результат123.
Подготовлены только TMP-файлы, imports/Python jobs не запускались.

Пара неизменна: S3h+G43B ove20q50+dv. Независимый development
допуск — PROVERKA43.md/proverka43_result.json; узкий unit-concern
закрыт PROVERKA43_UNIT_BOUNDARY.md без сертификата всего baseline.
Будущий независимый gate checker отдельно подготовлен в
/tmp/trend43_gate_prepare; его parent static4/4 PASS не является
новым2022-расчётом или заменой полного ROOT pytest.

До открытия требуется actual wrapper26829 exit0 плюс честный
трёхфазный полный результат. Старый failed53691, один shard или
склеенный stdout не принимаются за full0.
CHECK12169 уже завершён OK122; после будущих изменений делать
собственную проверку по ранее определённому контракту. Никаких
обходов хуков, ослабления тестов или автопродолжения после ошибки.

1. Дирижёр наблюдает actual wrapper26829 terminal0. Attestor проверяет
   authentic manifest6e4/wrappere501, TERMINAL и PROCESS_TERMINALS,
   три actual0/finished, три JUnit,83files/1816unique IDs/точно4старых
   skip type/reasons/IDs/0fail/errors, pins/env/raw stat/sourceexact.
   До prepare-pass ВСЕ4386 pins актуальны, исключений нет. Никакого
   импорта wrapper или запуска child из preopen helper.
2. По будущему отдельному metadata-only GO preopen_manifest.py
   --phase prepare-pass создаёт только TMP propuska123.row.csv и
   preflight123.json, exact propuska_before.csv и lifecycle_before/.
   Receipt сохраняет authenticated full hashes, исходный HEAD и helper
   hashes. Зафиксировать SHA preflight123.json ДО изменения пропуска.
   Отдельный clean/SHA baseline18 referred proofs включает admission43
   MD/result/four-own-code, unit-boundary MD и11 unittrace dependencies.
   Они отсутствуют частично в full4386, но тоже не могут перепиниться
   после prepass и должны оставаться committed/unchanged.
   Валидные data/date и доказательства обязательны.
   PASS_DRAFT.json намеренно содержит data=null и пока невалиден.
3. Дирижёр через apply_patch дописывает ровно эту строку в canonical
   cel/propuska.csv, не переписывая старые строки. Если пропуск уже
   существует, сверить его и не добавлять второй. Обновить нужные
   lifecycle docs и коммитить их/пропуск ДО рынка обычным хуком.
4. ТОЛЬКО после окончательного doc+propusk commit выполнить --phase
   freeze с --expected-head точного этого коммита. Документы и pass
   должны быть committed, source/tests и ВЕСЬ scientific CEL чисты,
   включая все CSV и saved series, registry/gate SHA exact.
   Непрослеживаемые ignored/untracked CSV или parquet запрещены;
   byte hash не используется для молчаливого принятия dirty baseline.
   Freeze требует --preflight-sha, один EXACT append из row.csv,
   git ancestry/changed-path proof и --lifecycle-change только для
   конкретных approved manual docs. Эти документы могут измениться
   после preflight, но science/tests/registry/gates/oldseries — никогда.
   Manual whitelist ровно PEREDACHA/ZHURNAL/GATES43/CIKLY;
   PROVERKA43/unit-boundary и научные evidence из неё исключены.
   Полный snapshot проверяется повторно, кроме именно этой pass row
   и явно объявленных manual docs. Коммит already-tested DOC204b
   разрешён без изменения его байтов. Автоматического перепинывания
   lifecycle docs позже нет. Включая
   doc-only amendment44 после отказа старого PEREDACHA pin: это
   история другого stage, не разрешение менять frozen123 manifest.
5. Freeze сохраняет exact старые CSV в отдельный exclusive TMP old_csv/
   и пишет pre_open123_manifest.json с путями/SHA каждой копии.
   До открытия
   никаких новых doc/source/data изменений. Если они необходимы,
   остановиться и явно повторно рассмотреть snapshot; не autoalign.
   Manifest можно архивировать после открытия с исходными UTC/HEAD/SHA;
   он доказывает preopen состояние независимо от времени архивирования.
6. Родитель один раз выполняет public --vorota. Expected number123
   проверен условием122 предшествующих, но CLI назначает номер сам.
   Любое расхождение — STOP; не «открыть следующий номер».
7. Отдельно выполнить saved refresh/check и original17 ниже,
   затем независимый123 checker по отдельному GO. После каждого
   failure остановка с полным stderr, без слепого повторного открытия.

Рабочий каталог для будущих команд:
/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend.

Точная metadata-only команда ПЕРЕД пропуском, после actual three-phase full exit0:

    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_open_prepare/preopen_manifest.py --go --phase prepare-pass --date ACTUAL_YYYY-MM-DD --full-output /tmp/trend43_full_retry_three_phase --wrapper-session 26829 --wrapper-exit-code 0 --check-log /tmp/trend43_full_retry_prepare/check_parent.log --check-exit-code 0

Точная metadata-only команда ПОСЛЕ doc+пропуск commit:

    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_open_prepare/preopen_manifest.py --go --phase freeze --expected-head ACTUAL_PREOPEN_COMMIT --preflight-sha ACTUAL_PREFLIGHT_SHA --date ACTUAL_YYYY-MM-DD --full-output /tmp/trend43_full_retry_three_phase --wrapper-session 26829 --wrapper-exit-code 0 --check-log /tmp/trend43_full_retry_prepare/check_parent.log --check-exit-code 0

ACTUAL_* заменяет родитель реальными метаданными, не заглушками.
В freeze добавить отдельный --lifecycle-change repo/relative/path
для КАЖДОГО действительно изменяемого manual doc; без объявленного
пути любое отличие от4386 full snapshot вызовет отказ.
Это ещё не исполнявшиеся команды. Генератор не запускает git commit,
pytest/CHECK, не меняет pass, не импортирует strategy-код и не вызывает
raw readers. Он хэширует сохранённые artifacts побайтно без декодирования
parquet. Raw market sources не читает/не хэширует; старые bounded frame
fingerprints остаются в canonical runtime43/precount evidence.

Одна штатная CLI команда открытия, ТОЛЬКО после предыдущих условий:

    PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/trend43_open_prepare/numba_cache python3 scripts/trend/cel.py --vorota 'S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv' 'S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv' > /tmp/trend43_open_prepare/open123.log 2>&1

Штатный open сам проверяет names/pass/not_opened ДО data IO.
Он пишет raw/dop/calendar/bd и saved series, но не делает refresh
или CHECK автоматически. Не вызывать V.open_pair второй раз после CLI.
Не --run/--doc и не --itog/--itog2: старые итоговые генераторы могут
считать другие ворота при отсутствии cache.

Следующие отдельные команды, после открытияexit0, последовательно:

    PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/trend43_open_prepare/numba_cache python3 scripts/trend/cel.py --svod > /tmp/trend43_open_prepare/svod123.log 2>&1
    PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/trend43_open_prepare/numba_cache python3 scripts/trend/cel.py --itog3 > /tmp/trend43_open_prepare/itog3_123.log 2>&1
    PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/trend43_open_prepare/numba_cache python3 scripts/trend/cel.py --check > /tmp/trend43_open_prepare/check123.log 2>&1
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/trend/cel_celi17.py --write > /tmp/trend43_open_prepare/original17_write.log 2>&1
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/trend/cel_celi17.py --check > /tmp/trend43_open_prepare/original17_check.log 2>&1

После refresh/check выполнить отдельно metadata/hash-only proof:

    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_open_prepare/postopen_proof.py --go --manifest /tmp/trend43_open_prepare/pre_open123_manifest.json --output /tmp/trend43_open_prepare/post_open123_proof.json

Он использует exact old_csv snapshots, а не только SHA или git HEAD:
vorota/k/bd требуют byte-prefix; все старые CSV header/rows сравниваются
без численных допусков. DOP physical rewrite даже при exact старой
семантике даёт REWRITE_REQUIRES_REVIEW и exit3, а не silent PASS.
Смысловое изменение — FAIL/exit1 с явными old/new cells. Родитель
сначала разбирает причину legitimate backfill, не маскирует её нормализацией.
Другие CSV exact, журнал только append-once Л35 ≤2 строк; проверяются
неизменность protected source/tests/series и точные6имён saved123.
Сам proof только читает saved байты/CSV и пишет TMP JSON, без models.

--itog3 также штатно читает train RF через D.read_rate('razrabotka')
с существующим Arrow≤2021. Он не читает новые2022 market bars.

Не задавать --nomer123 автоматически: default IT3 выбирает legacy-best,
он может отличаться от primary original17. Улучшение/победу определять
по исходной мере из CEL_CELI17 и независимому saved report. При улучшении
условный точный EXD — отдельная ветка /tmp/trend123_exd_prepare,
не часть этой команды и не автодопуск ещё одного открытия.
