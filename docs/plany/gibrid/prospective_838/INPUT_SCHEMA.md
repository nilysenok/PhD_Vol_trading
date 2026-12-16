# R1 input/precontrol до обучения

screen838.py создаёт early_838_inputs: 54 NPZ, manifest и три CSV.
Реальный запуск требует отдельного root freeze/сообщения. Этот экспорт
не содержит r, Y, beta, прогнозов или quality. Цель — подписать доступность,
active set и меру до fit. Потенциальный gate не является support PASS.

В manifest: source/card/formula/code/caller и canonical835/837/reference
SHA. Все 54 whole NPZ hashes проверяются до первого np.load. Поля затем
shape/dtype/arraySHA сверяются с подписанными 835/837 манифестами.
Формулы R1 дополнительно байтово равны f9955b590, созданному до 837 loss.

Старые поля: names; train_s/v/i/z/pathvalid; query_s/z/LJ/valid;
h/cut/target_anchor/q0. ВАЖНО: query_valid — старый private gate,
он не используется как raw common-ready для inactive имён.
query_pathreason читается отдельно из 835, signed hash обязателен.

Все train_/query_ source поля имеют ту же схему, что 837:
source_known; source_value/q (n,2); c (n,3); source_vintage,
source_earliest_origin; observation/ages/bodySHA. Никакой новый
current/source backfill или future scale к ним не добавляется.

Новые train-поля:

- train_common(n): pathvalid & historical source-known;
- active(17), counts/vintage_counts/q_counts(17): фиксированный A;
- selected(n): train_common & active[train_i];
- D: unique train_s[selected], m: count(active);
- weights(n): D/(17*n_i) только selected, иначе ровно 0;
- rank_c/rank_cq/q_residual_max: weighted active rows, rcond1e-12.

Реальный fit обязан сначала gather selected rows, ЛИШЬ ЗАТЕМ читать
их native r. В core838.design передать index/origin/z/c/q уже selected;
его take после этого должен быть полным arange. Не передавать полный
банк с одним лишь active: path/source-excluded строки не принадлежат
objective. Проверить design D/weights/counts против подписанного input.
Inactive Y никогда не добавлять ради общей головы, не заполнять r=1.

Query masks:

- common_ready(t,17): source-known & raw pathreason 0 & positive finite LJ;
- private_ready(t,17): common_ready & active & old query_valid & finite z;
- private_cold(17): ~active;
- eligible(t,17): при m>=9 common-ready и (inactive либо private-ready);
- common_only(t,17): eligible & inactive;
- fallback(t,17): ~eligible.

active unknown private KGE получает L_J даже при common-ready.
Inactive oldprivate-invalid с NaN z получает common-only при raw
common-ready, без dot с private NaN. m<9 — глобальный L_J и нет fit.
Это разные состояния, не одна маска под новым названием.

precontrol_personal.csv: 918 строк, n_i/source counts, private-active,
числа raw common/private/common-only query, q/c ranges и potential.
precontrol_blocks.csv: 54 строки с m/D/data-weight/potential_names.
precontrol_gate.csv: 6 пар — только потенциальные 3/4 либо 9/12 и outer.
Ни actual V/A/K различий, ни fitted сертификатов, ни качества здесь нет.

До реального fit независимый replay должен проверить эти masks,
источниковые joins, source/canonical h, exact A/D/fixed17 measure и
все SHA. Затем root фиксирует input. Fit-runner и его независимые
решения/выдачи/actual support — следующий отдельный этап.
