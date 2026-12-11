# Малые guard RED/fix/GREEN, до source изменения

Root разрешил только fakeIO/isolated fragments, не numerical audit.
Harness исходный SHA04892ae0… сохранён; own финансовые3модуля не меняются.

H1 Output root attempt: исполняется только actual output-write fragment
с подставным Path; expected отказ ДО write, реального ROOT I/O нет.
H2 Existing TMP output: actual writer fragment должен FileExistsError,
не overwrite; входной marker сохраняется (реальный только pytest TMP).
H3 Bytecode: исполняется только prefix load_data ДО первого ROOT import,
fake sys/path, expected dont_write_bytecode=True перед import.
H4 ArrowNaT: извлечён existing nested reader, fake reader записывает call;
NaT bound должен отклоняться ДО call. Нет реального parquet/рынка.
H5 Book changed acceptedstat и changed duringread: existing book fragment
с fakeDIV/source_stat/boundedrows, expected отказ; реальные CSV не читаются.
H6 Loaded bounded cashbook digest mismatch: fakeacceptedhash должен отказать.

Новые helper guards после RED извлекаются из AST, не импортируют driver/
own model/data-only production. Тот же testfile и knownanswers послеfix.
Snapshots исходного4freeze; REDtrace/exit; финансовыеsourceSHAдо-после.
Output result.json/parent_result.json оба exclusive TMP; результаты не содержат
UTC/outputpath, чтобы отдельные будущие расчёты сравнивались exact.
