# Fixed descriptive H1522018 metrics + 51-task capacity audit

Подготовка до actual metrics, после root identity PASS трёх bounded DEV2018 exports. Один существующий accepted-named baseline; **новых candidate procedures 0**, новых прогнозов/fit/HP 0. No new archive/raw/target/forecast source. Историческая byte signature CURRENT_BYTES_ONLY; full-H1522018 не отдельная T2019-validation и не 09MSK forecast. Никаких admission/целей/DM выводов и выбора нового дизайна по этому сравнению.

## Exact read scope

Только `h152_dev2018_values/IDENTITY.json` (a5ec35d74a9ed09eba603502a1a1a33c0439a89bd674f0ef73fa1876020c38e4) и три CSV:

| h | CSV | SHA256 |
|---|---|---|
| 1 | H152_full_2018_h1.csv | 28db008fe7b11a4c77d57e67c3a39effcbf78b5b8673f3ec70a8b3b03ea30966 |
| 5 | H152_full_2018_h5.csv | 754fea66313164afb1de3b8b858adceac11395e4317df72b704f26ffe4eaf786 |
| 22 | H152_full_2018_h22.csv | 1c40110456735aa4958fd8dccca0c5bc0926e7d4a9b531b3e3c6426e223d232f |

И существующий `research_strategy_20261217/dev_oracle_budget/summary.csv`, SHA297eefc4e4d3f104083e08485f315d6fdb00a0e6b9dd900f960a5fd736d9d42c. Используются только три уже раскрытые LJ/T2019/2018 summary rows: total QLIKE и overall/origin/name oracle gains. Ни LJ forecasts/NPZ/source, ни новые Y не декодируются. Численные поля bounded CSV в ходе подготовки не читались; их opaque SHA взяты без value decoding.

## Fixed calculations

Каждая из 17 бумаг имеет weight1/17 независимо от количества строк. Все зарегистрированные CSV rows используются; ни одного mask/drop/rescale/clip/floor или нового отбора по ошибке. Любой nonpositive/nonfinite/duplicate/out-of-domain input STOP. Персональный QLIKE = mean_i[Y/f−ln(Y/f)−1]; M17 = mean17 этих средних. Scalar `math.fsum` и log1p около единицы, без NumPy matmul/нового solver. Per51: n, QLIKE, raw-unit RMSE/MAE, mean(Y/f) и hindsight own annual-constant oracle gain QLIKE(mean_i Y/f). Aggregate RMSE/MAE — pooled по всем зарегистрированным строкам, явно не M17 RMSE.

Для трёх фиксированных partitions (overall, origin, name), с исходными cell weights w=1/(17n_i): W_g=Σw, A_g=ΣwY/f; oracle logscale b_g=ln(A_g/W_g), снижение weighted QLIKE =Σ_g W_g[ A_g/W_g−1−ln(A_g/W_g) ]. Это **hindsight action-class capacity**, не forecastable information/реалистический ожидаемый выигрыш. Origin — одна action на issue, не автоматически синхронный market component; name — постоянный индивидуальный annual scale, не предел dynamic-private family. Partitions пересекаются и NONADDITIVE; oracle gains не складываются. Проверяется 0≤gain≤baseline с tolerance1e−11, exact unit gain0, no silent clamp; nested overall gain не выше refined origin/name.

Сравнение с прежней LJ summary: H152 M17 минус уже опубликованная LJ M17 и side-by-side oracle gains. Идентичность Y/target/grid уже прошла отдельный value identity этап; информационные clocks различаются. Это описательное сравнение архивных actions на общей realized цели, не одно и то же information set, не T2019 result и не доказательство допуска H15209/A09.

## Accounting/output/runtime

Defaultdeny до actual readers. Root exact CLI только после commit/review/GO:
`python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_descriptive2018 --descriptive-root-authorized`

Exclusive `h152_dev2018_descriptive/RUN_INTENT.json` до чтений. Все пять input hashes проверяются до CSV numerical parsing. EXPOSURE.jsonl append+flush **до** scalar metrics каждого h. Консервативный отдельный диагностический счётчик: **228542→228545**, три baseline evaluations, candidate procedures0; старые 841 receipts/счётчики не переписываются. Partial STOP сохраняет intent/exposures и не разрешает незаметный повтор. Это не три новые научные модели и не движение целей.

Output: summary.csv (3 строки), per51.csv (51 строка), exposure/receipt с hashes/count/scope. Никаких fitted future coefficients, forecast generation, source discovery, новых закрытых benchmark evaluations или all24 metrics.

Pure CHECK (temporary invented rows only):
`python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_descriptive_toy`

PASS: scalar M17 отличается от micro при неравных n, analytical oracle, exact unit zero, crossed partitions nonadditivity, invalid/drop mutations STOP, defaultdeny. Независимый reviewer может сверить NumPy sums по тем же bounded exports после отдельного root GO, без новых архивов. Actual metrics автором пока не запускались.
