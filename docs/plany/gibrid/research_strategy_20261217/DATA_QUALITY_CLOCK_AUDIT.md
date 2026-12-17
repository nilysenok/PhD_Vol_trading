# S01: положительные наблюдения, quality states и начало часов

Code/passport/existing-metadata audit перед новой A_DESIGN, не модель/HP/карточка. Новый price/RV/Y decode, raw arrays, metrics, R22 numeric objects, full/test2019/OOS или HTTP не выполнялись. Прочитаны исходники, A558/A522 документы, только DEV count/date/failure поля уже опубликованного A558 summary и ранее подписанные date/ticker keys. Фиксированный target, ordinal axis и evaluation mask не изменены.

## Что уже подтверждено без нового чтения RV

| Существующий DEV префикс | Stored ticker×date rows | RV=0 по A558 | Первые даты 17 имён | Reconstruction failure counts |
|---|---:|---:|---|---|
| ≤31.12.2016 | 10,955 | 0 | у всех 09.06.2014 | все зарегистрированные fail_* равны 0 |
| ≤31.12.2018 | 19,557 | 0 | у всех 09.06.2014 | все зарегистрированные fail_* равны 0 |

Источник: `g006/parts/a558/summary.csv` (выбраны только end/ticker/n/zeros/first/last/fail_*), [RESULT](../g006/parts/a558/RESULT.md) и [независимый verdict](../g006/checks/a558/VERDIKT.md). Префиксы вложены; суммы двух строк не являются размером независимой выборки. Reader `bv558.matrix:14–28` допускает finite nonnegative RV/J/BV, отвергает missing/nonfinite/negative/duplicate; accepted zero count 0 означает строго положительные stored RV в этих допущенных DEV префиксах. Новый численный recount не проводился.

Текущая signed source identity: SHA256 `95321bce688416eea91da83525a3694a168911108e29785bf07f542489abc66e`. Источник этого факта — KEYS_VERDICT.json, не новая RV выгрузка. Подписанные `source_s01_canonical_keys/keys/{full,T2019}.csv` проверены по их SHA: ключ IRAO/20.01.2015 присутствует один раз в каждом префиксе. Вместе с zero count 0 это показывает: legacy исключение этого ключа **не raw-zero sentinel**. Его величина не читалась. `queue746.trainmask:5–6` исключает ключ по identity независимо от величины; это frozen benchmark quality rule, не доказанный исторический intraday alert и не свидетельство о конкретной физической причине дефекта.

## Разные состояния, которые нельзя смешивать

| Тип | Смысл и решение до новой карточки |
|---|---|
| PRESENT + finite RV>0 + policy-valid | Наблюдаемый positive outcome; текущий DEV поддерживает positive observation working law. Это не доказательство правильности любого Gamma/lognormal закона |
| PRESENT + known quality exclusion | Ключ сохраняется в personal ordinal clock; measurement likelihood/update пропускается/типизируется по зарегистрированному правилу. Следующее valid наблюдение не становится соседним через исчезнувший ключ. Quality ignorability/MAR автоматически не следует |
| PRESENT + RV=0 | Возможный нулевой измеренный sum of squared returns; не missing и не no-bar. По одной daily величине не отличить истинно постоянные stored closes от stale/forward-filled quotes или иной проблемы наблюдения. В текущих DEV таких исходов нет, hurdle probability/likelihood не идентифицированы |
| PRESENT + nonfinite/negative RV | Нарушение существующего source reader; STOP/typed invalid, не замена нулём. Отрицательный signed return сам по себе нормален: речь здесь именно о RV, а не о знаке доходности |
| Нет dated key внутри AS_STORED study domain | Нет строки в конкретном архиве; не доказательство отсутствия торгов на рынке и не RV=0. Вне квалифицированного coverage — UNKNOWN, не negative arrival trial |
| Pending future label | `pair591.labels:151–165` ставит NaN/NaT до допустимой target date/prefix. Это цензурирование, не raw zero и не основание исключать issued request задним числом |
| Внутренний sentinel | `pair591.training:173` ставит r=0 ВНЕ valid mask; `queue815.history:19–34` имеет date=−1, initial y=0 и подстановку y=1 вне valid. Это не source RV observations. Нельзя обучать по ним zero/hurdle/positive likelihood без соответствующей маски |

`bv558.rebuild:31–43` считает squared close transitions по всем барам дня, включая boundary. Source writer `intraday_features.py` не заполняет RV нулями: pandas fillna0 (`260–262`) относится только к signed/time-of-day компонентам; Polars аналогично. Точное воспроизведение stored zero из баров доказывало бы нулевое **измерение**, не нулевую latent volatility/число сделок. В этом аудите ни bars, ни zero magnitudes не открывались.

Для A_DESIGN разумная заранее ограниченная постановка — positive **valid-observation** working law на этих DEV данных; отдельный estimated hurdle сейчас не имеет наблюдённой поддержки. Не объявлять P(RV=0)=0 для всех будущих/других доменов. Если встретится genuine zero, правило вне поддержки/фильтра должно быть заранее явным, сохранить key/target/mask и не floor/clip RV ради log likelihood. Точность округления или zero-mass observation model не придумываются как новый параметр по отсутствующим примерам.

MAR/MCAR не установлены: archival gaps, liquidity/stale quotes, known invalid day и price-quality filters могут зависеть от latent state. Можно явно принять условную quality-ignorability working assumption для фильтра, но она не вытекает из нулевого числа NaN/zero в итоговом файле. Изменять measurement law, compress ordinal gaps или чистить target в ответ на это нельзя.

## Почему 09.06.2014, а не 01.01.2014

В XGBoost-копии найдена явная исходная граница: `moex_discovery/src/download_candles.py:14` DATE_FROM=2014-06-09 и API `from` на строке 33; `pipeline_d001_d003.py:35` повторяет её; `merge_borders.py:16` использует HISTORY_CUTOFF той же даты. Это прямое code evidence фиксированной границы загрузки, согласующееся с firststored metadata. Оно сильнее догадки, что полгода потерялось из-за HAR warmup.

В проверенной конечной цепочке **не найдено drop по будущим h5/h22 labels**: `xgbtik/snimok.py:23–28` join own/pit сопровождается assert сохранения количества own rows, затем `31–35` создаёт y_h/tp_h через shift(-h), не удаляя незрелые хвосты; `st39_data.cut:25–31` только ставит поздние labels в NaN. `intraday_features.add_har_lags:354–388` использует past shift и `min_periods=1`, возвращая строки без dropna по лагам. `external_features.merge_stock_and_external_features:339–355` — left join с сохранением stock rows. Это code-level вывод для этих producers, не исполненная проверка всех исторических сборок.

Полная provenance history dataset_final/репараций и historical key delivery-before-midnight **не доказаны**. `pipeline_d001_d003.detect_quarantine_flags:203–240` содержит правила качества по текущим/предыдущим барам и trailing rolling, но весь путь final dataset и ручных редакций не восстановлен. `merge_borders:38–47` выбирает quality universe с более поздним active cutoff: это fixed retrospective study universe, а не доказанная historical universe discovery. Никаких новых тикеров/фильтров этот аудит не выбирает. Историческая executable lineage и publication/ingestion clocks остаются UNKNOWN сверх уже принятой conditional DATED_AS_STORED семантики.

## Arrival π и запрет hidden first-valid selection

Shared keys PLAN прямо объявляет 01.01.2014 study-domain, **не** true-market absence до firststored. Январь–начало июня без rows — область до фиксированной source-coverage границы, не пять месяцев наблюдённых market no-trading outcomes. Такой отрезок нельзя включать в Bernoulli denominator для market/person trading probability как отрицательные примеры. AS_STORED полнота описывает файл, а не всю реальную торговую историю.

Для новой карточки coverage start может быть фиксированным паспортным 09.06.2014, установленным до model values, либо source-onset состоянием по уже полученным key receipts — но не «первым будущим valid/positive RV». До инициализации источник UNKNOWN/cold; все civil requests сохраняются и используют общий fallback. После начала покрытия модель π всё ещё описывает canonical key process под объявленной source assumption, не доказанную физическую вероятность торгов. Отсутствие key/quality-invalid RV/zero RV должны давать разные observation states.

Граница не должна сдвигаться по кварталу, имени или последующей пригодности target ради поддержки. В обоих подходах первый шаг определяется ключом независимо от RV sign, а posterior/filter не получает будущую дату первого годного наблюдения. Existing frozen A1/841 code/результаты этим не переписываются; это исходное условие нового дизайна.

## Нужен ли ещё один actual count

Для выбора positive DEV working law новые значения сейчас **не нужны**: опубликованные count/validation metadata уже дают zero count 0 и единую инициализацию. Если root потребует привязать именно current bytes к такой табличке повторно, достаточно одного отдельно разрешённого count-only опыта на двух DEV date predicates, не нового framework: сначала SHA 95321…/qualified resolver binding, затем только существующий qualified reader с прежними ≤2016/≤2018 границами; output только n/positive/zero/negative/nonfinite/first-key и known-exclusion counts. Успешный matrix reader уже означает negative/nonfinite count 0; его FAIL требует STOP, а не обходного чтения или починки source.

Никаких RV magnitudes, quantiles, bar returns, прогнозов, labels, годовых closed suffixes, source-model/counter trials. Counts не выбирают zero threshold/ε/hurdle prior и не доказывают MAR. При текущей metadata новый decode не запрашивается; SOURCE_CLOCK/QUALITY assumptions фиксируются до численной карточки.
