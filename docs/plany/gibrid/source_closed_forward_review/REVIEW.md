# Независимый forward closed audit: metadata PASS, causal admission pending

17.12.2026. Только26 точных whitelisted exports, schema/footer/opaque SHA,
разрешённые date/ticker/tp/step/rol/versiya projections и source code как
текст. Forecast/target values, losses/metrics и OOS2026 origins не читались;
fit/refit не выполнялись. Project readers не импортировались.

## Проверенные положительные факты

Независимый checker сам строит exact whitelist26 путей, сверяет manifest,
все schemas/counts/versions,26 opaque hashes и target-key joins. Origins
ограничены2017–2025 либо2019. Даты target в январе2026 относятся к origins
2025 и являются только разрешённой metadata; это не чтение OOS outcomes.

HAR-J/XGB и LG h1/h5 имеют одинаковые issuer/origin/target keys; T2019
совпадает на всехh. XGB x032/x026 —6 побитовых aliases, не6 новых моделей.
LG full h22/non-k1 и k1 одинаково лишены4 origin keys; лишних нет.
Их exact metadata identities воспроизведены в validation.json. Почему
строки отсутствуют, metadata не доказывает; inner join или уменьшение
M17 denominator запрещены. Заранее не объявленная ожидаемая недоставка
остаётся STOP, а не availability-based own-only substitution.

Пути и payload mapping определены положительно, но payload не читался:
HAR-J canonical f; LG fullh22 исходный F→canonical f, исходный f — HAR-J
опора; T2019 non-k1 f отдельно от f_k1. puti.lgbm_key по умолчанию выбирает
k1: будущий non-k1 adapter обязан явно обходить default. LG h5 canonical
single forecast — geo seed mean, историческая component loss имеет другую
seed aggregation; их нельзя смешать в одном benchmark определении.
XGB f и opora — разные поля/формы; selection sidecar проецировался только
по h/stupen/forma, без score. Exact declared mapping подтверждён.

## Два разных вида временного риска

Поздний выбор архитектуры/семейства/формы по результатам — research
selection и обязательная оговорка. Он не доказывает сам по себе, что
каждый сохранённый numeric state использует будущие labels. Нельзя
автоматически объявлять весь posthoc выбранный source исторически
недоступным и заменить его удобным own forecast.

Другое дело — конкретный effective HP/state, вычисленный по labels позже
origin и затем применённый назад. Это causal blocker; его не исправляет
слово «исследовательский». Нужна точная producer lineage, а не перенос
дефекта другого похожего архива. Ранее независимо доказанный HP2022 из
median2018–2021 относится к конкретному VAL18_CHLENY пути; связь с каждым
canonical full/T2019 export ещё не подписана. Отсюда UNKNOWN/PENDING,
не общий PASS и не общий FAIL всех LG рядов.

HAR-J full anchors annual; train bounds и pit_check используют прошлые
origin/target pairs. Отдельный run_test ограничивает обучение по2017 и
выдаёт val2018/test2019 одной оценкой. XGB T2019 — year_slice annual full:
final_train target<Jan2019, selection использует mature validation2018.
Это не HAR-J frozen2017 state. Заранее определённая mature adaptation
после фиксации процедуры допускается Г006; само наличие2018 в state
не автоматический FAIL. Однако нужны отдельный branch/schedule contract,
неизменные selection/update правила и честная research-selection оговорка.
Нельзя переименовать эту ветвь в frozen2017 либо автоматически перенести
на неё квалификацию иной early процедуры.

LG h22k1 имеет отдельный ранее документированный future-information
blocker по исходу дивидендных рекомендаций (ARCHIVE_G004). В non-k1 этот
конкретный слой отсутствует; отсутствие всех иных defects этим не доказано.
Non-k1/k1 остаются разными source versions, не взаимозаменяемыми fallback.

## Что metadata всё ещё не доказывает

Fit PIT не равен query-feature PIT. Для точного before-bars issuer clock
нужны source input availability и смысл date в producer/export; один
annual train cutoff или одинаковая tp этого не доказывает. Ранее найденный
current-date RV/J у quarter K14 нельзя автоматически переносить как
приговор full annual export, но exact query-clock obligation сохраняется.

Конкретно ct_dvizhok.run_test задаёт te через finite y_h. Это наблюдённый
target-conditioned export grid, не ex-ante availability rule. Сам факт
такого отбора не доказывает использование Y в значении прогноза; он требует
отдельного origin-universe/delivery proof. Нельзя классифицировать наличие
строки в таком export как исторически известную source availability.
Совпадение metadata grids нескольких exporters тоже не решает этот вопрос.

Schema/target dates не удостоверяют raw unit ID, положительность f,
численную правильность Y_h, все feature clocks и effective HP/layer clocks.
Не требуется воспроизводить закрытые fit: causal contract может опираться
на подписанные producer artifacts и metadata evidence, но не на догадку.

## Итог и граница

SOURCE_METADATA PASS:26 canonical artifacts, paths/versions/keys/aliases
подтверждены. SOURCE_CAUSAL_ADMISSION PENDING: exact clocks, units и
предсказанный delivery universe ещё требуют доказательств для выбранного P.
Qualified F/certificate, production/composition и реальные final/DM gates
не выполнены этим аудитом; HYBRID_COMPATIBILITY_PENDING остаётся.
ADAPTER_CONTRACT сохраняет actual_final_read_allowed=false,
closed_refit_allowed=false, qualified_six_of_six=false, candidate=null.

CHECK: `python3 -W error -m docs.plany.gibrid.source_closed_forward_review.check --check`
Проверка воспроизводит только26 metadata projections, не numerical final.
