# Подготовленный архив независимых тестов44

Это TMP-комплект для последующего канонического архива, не публикация в ROOT.
Собран после parent повторов, без новых tests/import/model/market процессов.
Actual44 научных моделей/ворот в этом комплекте:0. Полный ROOT43 выполняет root.

Текущий source12 FILES04eb7e84727679f8c8ec189899f929d7db7c4474b0b8068c963d406933071ade;
patch8fc1af6b2f2fda0af488e2b732ff58a46383707b94a01993b10afb6cadbbd3be.
Source12 не дублирован: только metadata FILES manifests и ссылки/хэши source.

Содержимое:
- tests/original: восемь независимых original test/helper файлов;
- tests/unit: восемь UNIT44.1 test/helper файлов, включая protocol mutation test;
- logs/independent: полные исходные RED/failed fixture/GREEN stdout/stderr;
- logs/parent: три byte-exact родительских финальных лога;
- history: исторические планы/акты, fixture snapshots, старые manifest metadata;
- HISTORY.md: компактная хронология и точные ограничения;
- SUMMARY_BLOCK.md: готовый краткий Markdown блок;
- INVENTORY.json и SHA256SUMS: provenance каждого payload файла.

Инвентарь указывает original source path, relative archive path, SHA256 и bytes.
Все копии byte-exact проверены с источником при сборке. Исторические планы и
TEST_FILES.sha256 сохраняют свой старый статус/хэши; текущие файлы проверяются
новым SHA256SUMS. Никаких assertions/skip для архива не редактировали.

При необходимости проверить перенос из этой папки: `shasum -c SHA256SUMS`.
Это только hashing, не разрешение запускать тесты/расчёты. Код тестов default
импортирует canonical trend source; /tmp overrides требуют явного env opt-in.
Полный original fullcopy сохранён, отложен до настоящих development rows44.
Единственный selector во время повторов явно давал 1 deselected, G6 OPEN.

Финальные parent exit0:48 UNIT,121 original+1deselected,4 protocol guards.
Это173passed+1deferred в трёх отдельных процессах, не полный canonicalpytest.
Не называть scientific admission, полной интеграцией или достижением целей.
