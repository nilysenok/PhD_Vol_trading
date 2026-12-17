# Deep839: запись подготовки и последующая фактическая сверка

Первоначальная стадия ниже — только static/synthetic. Никакие839 forecast, coefficient, current target
или quality payload не открывались. READ_AUTH=false; guard останавливает
historical path до чтения independent quality verdict и source imports.
Подготовка не означает сверку будущих таблиц или подтверждение результата839.

## Независимость и охват

Математика report839/analysis839 не импортируется. Literal absolute
QLIKE profile и scale вычисляются отдельно для control/candidate и затем
вычитаются; это независимый путь к разложению contrast. Gain/cost сверяются
с прямой ordinary loss difference. Поддержаны все15 fixed comparisons
(I/C и S/14controls), включая S/I,S/K,S/C. Целый convex cost не дробится
между произвольно выделенными линейными компонентами.

M17 weights строятся один раз как1/(17*n_i) на исходной positive target
mask. Profile origin/target groups и borrowed common/private/fallback
сохраняют их; знаменатели внутри подмножеств не перенормируются.
Concentration без1/5лучших origin вычисляется из literal cell gains.
Name gains и positive_names добавлены по зарегистрированному DEEP_PLAN;
это не private action breadth и не новое исключение имён.

Canonical Decimal40 beta разбирается самостоятельно. Helmert basis,
private/shared/KGE/intercept/calendar/source contributions и суммы delta
восстанавливаются без core839.unpack/codec839. Проверяется raw S/K
private delta*(q−q0)/2, common-only action0, exact clipped difference,
fallback без0*NaN. Sum-zero проверяется как log/geometric identity;
synthetic counterexample явно имеет положительный QLIKE scale.

Rank checker самостоятельно строит I/S designs из metadata inputs,
weighted nuisance projection с одной исходной augmented scale и полный
singular spectrum. Exact/near calendar duplicates не получают новый
нормирующий масштаб. Source active/count/q-state/vintage, centers/weights
и требуемый Friday state восстанавливаются отдельно; старый collected
Friday не подменяет требуемый новый. Rankfallback не считается fitted S.

Каждый fixed extreme сохраняет полный17 ticker/target vector, включая
NaT: target_extremes согласован с architecture. Cross-h совпадение
проверяется через issuer+actual target, не только target_mode. Target
calendar строится по private dates, не путём origin+h календарных суток.
Новых episode-deletion scores или выбранных event windows нет.

## Schema и проверки

DEEP_SCHEMA содержит15таблиц: summary,direction_cost,name_gain,
profile_days,profile_totals,component_gain,borrowed_gain,query_identity,
delta_norms,rank_spectra,source_coverage,source_state,concentration,
daily_extremes,target_extremes. Source/code SHA сохранены в
 deep_check_preparation.json; DEEP_PLAN равен версии commit519beb9cb.
Pure suite запрещает numpy.load, не импортирует primary math/source reader,
проверяет unequal masks, cap, common-only, rank confounding, exact target
joins и cold fallback table schema. Explicit contractions вместо matmul
избегают backend RuntimeWarning на маленьком Helmert примере без подавления
предупреждений; проверка остаётся под -W error.

CHECK: `python3 -W error -m docs.plany.gibrid.review_839.deep_check_preparation --check`
Дополнительно py_compile всех deep_check*.py — PASS.

## Следующая разрешаемая стадия

Первоначально планировалось: root отдельно разрешит фактическую проверку после quality release:
изменит deep_check_READ_AUTH.json и зафиксирует scope. Только затем
`python3 -W error -m docs.plany.gibrid.review_839.deep_check --historical`
сверит полный набор54 immutable exports и все15 опубликованных таблиц.
Independent quality/fit PASS обязательны до payload reader. Текущий текст
не открывает их и не снимает HYBRID_COMPATIBILITY_PENDING.

Позднее root разрешил DEV2016/2018 actual replay после quality PASS.
Он завершён; актуальный результат — deep_check_VERDICT.md и
deep_check_validation.json. Первоначальный READ_AUTH=false теперь
заменён отдельным root commit на true того же узкого scope.
