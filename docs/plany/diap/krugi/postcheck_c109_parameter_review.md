# C109 parameter postcheck — fresh architecture review

**GO только к adapter implementation** с обязательствами ниже.
Не GO к actual postcheck/R/fit/ETL; implementation/synthetic ещё нет.
Design191 SHA a5e61e1804e57c69f46636c670ee97fa772fcbe6dcc5a3f3e8abc2a8309091fe
совпал. Task/investigation/design прочитаны полностью; original d6
archive читался только как source/API. Actual tables/market/V не читались.

## Почему mirror допустим

Archived `113_c109_saved.py:31` требует совпадения native
combined_sources/contracts/current-byte hashes и environment.
`109_c109_provenance.py` получает ROOT из `__file__`, closure из четырёх
original seeds. Поэтому regular source-only copy с ИСХОДНЫМИ relative
paths сохраняет проверку: original140code/12contracts, не current-tree
exception. Обнаружено140 archived .py, basename collisions0; это
inventory metadata, НЕ уже выполненная hash qualification mirror.

До импорта: exact archived map обоих roles должен совпасть; все152
mirror files связаны с ORIGINAL inventory/proof, extra/missing/traversal/
symlink/mixed-live modules отвергаются. Overlay только новые имена,
не shadow original. Before/after mirror+overlay inventory/hash обязателен.
Никакого ROOT/global/module/table monkeypatch или изменения original.

## Обязательные implementation acceptance contracts

1. **Изоляция.** Fresh `-I -B` worker со stdlib bootstrap и явными
   approved external-package roots/versions/origins; `-I` отключает
   user-site, поэтому простой subprocess может потерять pandas.
   Не возвращать live project/CWD/PYTHONPATH, не исполнять `.pth` через
   broad addsitedir. Проверять каждый реально загруженный original
   module/alias и lazy helper по mirror path/SHA, пакеты — approved
   origins и native environment5. Запрет bytecode не равен запрету
   всех library caches: mirror/OUT должны остаться неизменными;
   нужный runtime cache только отдельно явно разрешённый.
2. **Certificate.** Только AUTHOR S5-3/S6-3 primary campaigns.parameter.
   До conversion verify_table проверяет ORIGINAL bytes/schema. Каждая
   строка имеет четыре strict-integer witnesses: archived rule, raw
   manifest, unique opportunity, unique model-fit с точными ID/cutoff/
   group joins. Не statistical independence четырёх свидетельств.
   Reject null/bool/string/fraction/nonfinite/int64 overflow/unsafefloat;
   float64 integral abs<=2^53−1, exact equality всем witnesses.
   Critical pitfall: native parameter_for допускает None-default и
   float150000.0; raw authority types проверять ДО вызова. Только
   deep-copied column int64, прочие cells/index/order/schema неизменны;
   own absent column не создавать. Certificate связывает raw/table/
   canonical hashes, все строки/witnesses/source/context. PASS лишь
   после ВСЕХ следующих checks, не сразу после conversion.
3. **Полнота.** Native generic integrity/BOOT+selected/completion/target
   checks сначала без изменений. Явная новая orchestration повторяет
   outer predicates `99_independent_stage.verify:81` и
   `113_saved.verify_production:141/candidate_semantics:119`;
   leaf-only вызов недостаточен. Все inventories/result/primary gates/
   input routes/rates/years/request counters и обе semantic chains.
   Union обоих comparators:14views,238exact position arrays, wider
   tables/models/W5 и all6+9/year/AUX. Авторские1e-10 scalar checks
   НЕ заменяют own2e-12 path (`97_saved_money:14/45`); существующие
   более строгие scientific/table checks также не ослаблять.

## Конкретные negatives и предел вывода

Synthetic matrix: missing manifest parameter (не default), mismatch
каждой authority/ID/group/July snapshot, duplicate/orphan, null/unsafe
float, изменение соседней колонки; live c109 import, missing user-site
pandas, wrong package origin, changed mirror source/contract; omitted
outer check/view/array/AUX и money delta3e-12 должны FAIL.
Original strict rejection сохраняется. No patched production functions;
fit/execute/ETL/external readers не вызываются; saved arithmetic только
исходных verifiers, без split search/нового решения модели.

Новый combined fake producer обязан включать sparse regression tests;
старый63-test proof их не покрывает. Его qualification и отдельный
root actual-saved-only GO обязательны позднее; original OUT/log/FAIL
не менять. Итог может называться CANONICAL_CONTENT_PASS, никогда
ORIGINAL_SCHEMA_PASS/RUN_SUCCESS; новых financial callbacks0.

Четыре прохода: полный scope/API; source/context и authority traps;
outer/comparator union/tolerance; чистое перечитывание границ.
Закрыто6/6 architecture gates. Математического блокера замыслу нет;
перечисленные contracts обязательны для последующей qualification,
а не заявление уже выполненного adapter/postcheck. Коммитов нет.
