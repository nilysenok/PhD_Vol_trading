# Canonical43 stale report — минимальная причина и исправление

Закрыто3из3 review-гейтов. Единственная ошибка parent canonical test:
CEL_KRUG43.md не совпадает с пересборкой. Остальные35 тестов прошли;
существующие science assertions/пороги не менялись.

Причина подтверждена фактическим diff автора и независимым stdlib proof:
isolated runtime сначала сохраняет vol JSON с sort_keys=True, но пишет
initial report через DOC.build(full,selection,stats,control) из исходного
in-memory dict. DOC43 str(reference43_provenance) сохраняет insertion order.
При canonical check stats читается из отсортированного JSON; изменяется
порядок ключей ровно8 provenance строк, все значения остаются теми же.

Это дефект initial isolated artifact, а не научного генератора:
штатный cel_cmd43.py:128–130 пишет control/selection/vol; строка133
вызывает DOC.build(df) БЕЗ явныхstats. cel_doc43.py:13–15 загружает
сохранённые inputs, а check_doc43:209 использует тот же DOC.build(df).
Отдельная doc-regeneration по saved inputs полностью согласуется с check.

Минимальный достаточный фикс: заменить только8 строк CEL_KRUG43.md
перегенерацией из existing saved artifacts. Expected report SHA:
1ca1ecc1e011651f3541d287c9289887a67d6723f082fb312c4ca4f3437502df.
Не нужно менять sourceDOC/formatter, scientific code, tests, sidecar,
численные rows/series или tolerance. Новая order-invariance production
проверка и sourcefix были HOLD/отменены parent до начала их написания.

Независимый semantic_proof.py: source-only/text-only, exit0. Все прочие
bytes old/expected report совпадают;8 dictionary values deep-equal.
Negative mutation cash_policy→FORGED_CHANGED_VALUE отклоняется;
подмена nonprovenance строки также отклоняется.360 science/численных
input hashes до/после неизменны. Renderer/model/market imports0,
raw parquet/gate reads0, новых вариантов/расчётов0.

CHECK для parent (проверяет immutable original TMP artifact и proposed
expected.md, поэтому доступен также после корректировки ROOT report):

```sh
python3 /tmp/trend43_render_review/semantic_proof.py
```

Proof JSON SHA:
ddccf351ef0831f57fc525440546750057853cd9b45ab2d0a77387ab12c30500.
Checker SHA:
aebf766ca37539582f443cf468fc7659a22cee4cad562a825cb8a657ea9722f1.

Сам reviewer ROOT report/source/tests не менял. После parent/author
report-only исправления parent должен повторить прежние CHECK и
canonical/fullcopy проверки до открытия123. Здесь они не объявлены green.
