# Один DEV hindsight information-budget diagnostic

Зарегистрированный root scope: только шесть уже выпущенных fixed deep841 outer DEV packets, пять существующих baselines LJ/A841/L841/S841/K841, четыре hindsight partitions overall/origin/target_date/name. Это аналитическая action-class capacity, не новый predictive model/forecast, не causal decomposition и не источник новых HP. До actual root run — independent math/static ACK, pure checks и commit. Никаких новых AUTH JSON или permission layers: root исполняет одну заранее описанную команду после этой регистрации.

## Exact read allowlist и pins

`docs/plany/gibrid/deep_841/diagnostics/DEEP_RECEIPT.json` SHA256 `d40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91`.

| Packet под тем же diagnostics/ | Exact SHA256 |
|---|---|
| full_2016_1.npz | 25cd106b468fca96c454e012dc382e716c8848c5177c179a015d7d3f10ce3685 |
| full_2016_5.npz | 86ccdb8f17bed641a66ad0e2650db6d553effe2672330e217657269f435fd613 |
| full_2016_22.npz | 58db1fc16596f88221a9dfc7f2c522254792ecc3f706b27e7f35ba5503990cf3 |
| T2019_2018_1.npz | e964e9982be4e6857b2231478ebfe8d95254180ec7bd7209fe8dfcdbec6b756a |
| T2019_2018_5.npz | 93e51182d2e6e4a8dfd82025077516d1bef9f161b2c5107c2e09e3577a19c32d |
| T2019_2018_22.npz | 08eee03819dd4f55bceae0c5ff8cefc0d108d632d5c2b6a673fcad881110f760 |

Прочитаны только receipt JSON и opaque bytes для подготовки этих pins, не NPZ arrays. Actual runner перед decode повторно проверит exact scope/receipt/six-body SHA и committed bytes budget_math.py/budget_run.py/этого плана. Reuse reader: уже замороженный `docs/plany/gibrid/deep_841/output.py:decode`; никаких raw, sourceAPI, native Y rejoin, old24 quality refs, полной выборки, отдельного теста 2019/OOS или significance. T2019 здесь — DEV ending 2018.

Нужные поля после уже допустимого decode: original_mask, original_weights, origin, names, actual_target_dates, context.key и contrasts.{ALJ,LLJ,SLJ,KLJ}.cells.{rho,logratio}. Декодер возвращает старый fixed diagnostic packet целиком; остальные diagnostics не используются для бюджета. Никакие новые target/forecast values не материализуются из других источников. Веса вне original_mask могут быть ненулевыми по прежней broadcast convention: они сохраняются как есть и НЕ участвуют в суммах; NaN/zero rho вне маски игнорируются. Original M17 mask и selected weights не меняются.

## Формулы и ровно одна программа

На valid cells ρ_LJ=ALJ.cells.rho; для A/L/S/K ρ_f=ρ_LJ·exp(−log(f/LJ)) из соответствующего старого contrast. Это Float64 reconstruction из ранее сохранённого logratio, не повторное чтение raw forecasts/Y. Общая мера неизменна. Для каждой partition g: W_g=Σ_gw, A_g=Σ_gwρ_f, hindsight constant b_g=ln(A_g/W_g), gain_g=A_g−W_g−W_gln(A_g/W_g)=W_g·QLIKE(A_g/W_g). W=0 не вычисляется; пустой/неполный исходный домен не нормируется для удобства.

Stable scalar arithmetic: math.fsum; near unity d−log1p(d), при far ratio — r−1−ln(r). Silent clipping отрицательного floating gain/ratio нет; exact unit case 0. Existing absolute identity tolerance 1e−11; source ratio/domain mismatch — STOP. Общий global constant — nested anchor; каждый из остальных group oracles уточняет его. Origin/name/target_date partitions пересекаются и NONADDITIVE: не суммировать их gains и не вычитать для «долей причин».

Origin oracle — один hindsight action на дату ISSUE, не синхронный market-day component: у разных имён personal T_h могут различаться. Target_date oracle группирует именно realised future target dates и потому **не доступен как runtime общий коэффициент**. Name oracle — annual constant на имя, видящий весь год; тоже не causal early calibration. Overall — единственная общая константа. Все эти коэффициенты используются лишь для analytically minimized loss, не сохраняются как прогнозные ряды и не переносятся в новые модели.

## Outputs и интерпретация

Отдельный initially empty `research_strategy_20261217/dev_oracle_budget/`: exclusive RUN_INTENT.json до decode, summary.csv ровно30строк (6×5 baselines), groups.csv (four partitions с W/A/b/baseline_loss/gain/residual), overlap_counts.csv и RECEIPT.json с output SHA. Existing attempt не overwrite. Программа не меняет ни исходные diagnostics, ни реестры модели/candidates; counter increment0. `--preflight` opaque/metadata only; фактический запуск один root-owned.

Cross-h overlap — только counts по (branch,name,actual_target_date): уникальные episodes, повтор между h, число общих target dates. Нет pooled cross-h QLIKE/gain/p-values; исходы одного эпизода и 17 имён не считаются независимыми. Existing detailed carriers остаются отдельным ранее выпущенным артефактом.

Каждый partition gain — оптимистический hindsight action-class budget НА ЭТОЙ опоре и мере, а не идентифицированный information gain и не attainable expected improvement. Oracle видит будущий исход/год. Даже большая origin capacity не доказывает, что будущий общий масштаб прогнозируем; малая name-constant capacity не отвергает динамический личный сигнал. Этот diagnostic не оценивает S11/FOMC subset и не накладывает численной границы на редкое event family. Для такого bound требуются заранее зарегистрированное действие и S с f=f0 внеS.

## CHECK и actual command

`python3 -W error -m docs.plany.gibrid.research_strategy_20261217.budget_toy --check`

`python3 -W error -m docs.plany.gibrid.research_strategy_20261217.REVIEW_INFORMATION_BUDGET_TOY` — независимый checker запускается без аргументов.

После independent ACK и root commit: `python3 -W error -m docs.plany.gibrid.research_strategy_20261217.budget_run --preflight`, затем **один** `...budget_run --run`. Никаких actual arrays при подготовке этого плана не открывалось; real sums и независимая сверка выполняются только после root release.
