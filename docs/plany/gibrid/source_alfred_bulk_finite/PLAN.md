# FINITE_STATE_EQUIVALENCE: отдельный менее информативный certificate

Первый strict full-grid parity остаётся FALSE и immutable. Bulk provider-NA
row и отсутствующая solo row не равны. Новый certificate НЕ strict parity,
НЕ source/model admission, НЕ утверждение равенства всех vintage состояний.

В полном каждом old21-day window сравниваются exact finite-date→Decimal
множества. Любая finite extra/missing date или exact value mismatch STOP.
Все raw date/window/header/SHA и future-cell provider-missing gates должны
закончиться до Decimal. Невалидное/неfinite число STOP. Missing raw tokens
'.'/'' и absence rows различаются; trace сохраняет обе классификации для
каждой объединённой даты, где хотя бы одна сторона отсутствует/NA.

Единственная общая проекция — last-known-finite в фиксированном21-day
окне с собственными observation_date, age_at_vintage_days и vintage.
Это не latest-row status и не заполнение отсутствующих значений. Отсутствие
finite observations даёт NO_FINITE_IN_WINDOW. Состояния вне old windows
численно не читаются. Никаких quote transforms/Russian Y/model/HTTP.

Подготовка pure code/synthetic, затем independent critique/review/freeze.
Новые actual source numeric reads требуют отдельного root grant. Старые
strict inputs/results не менять; новый semantic certificate писать отдельно.

Это новый API LAST_FINITE21, не backward equivalence старого V2 latest-row
MetadataArchive.state. NO_COLLECTION STOP; отсутствие скачанного vintage
не является source NA. Будущие mask/training/support не должны использовать
raw rowcount/carrier flags/latest-row status для этой проекции.

state.py selected_state — единственный narrow caller view: value/known/status,
observation_date/age/vintage/APIversion, без union-grid/status/count/latest-row.
NA-only rows и удаление/изменение поздней колонки не меняют этот view.
Certificate raw_missing_trace/reference rowcounts остаются audit-only.

CELL_MISSING_TOKEN — только raw empty/dot в carrier, не доказательство
публикации отдельного provider-NA наблюдения. age_at_vintage_days = D−obs;
это НЕ origin−obs. Origin age считается позднее явно от issue date.
Certificate дополнительно сравнивает два literal selected_state результата.
