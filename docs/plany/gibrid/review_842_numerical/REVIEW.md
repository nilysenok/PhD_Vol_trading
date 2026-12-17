# DYN842: численная граница и независимый endpoint certificate

Scope: первая проваленная past2015Q1 задача; только SUMMARY/STOP и код.
Реальные raw marks/heldout Y, прогнозы и качество этим review не читались;
primary не перезапускался. Исходный STOP и параметры попытки сохраняются.

## Почему абсолютный J недостаточен около стационарности

В SUMMARY J=−16547.634989474413; соседние float64 числа разделены
3.637978807091713e−12. Это разрешение **итогового scalar J**, не градиента.
Для локальной positive-curvature модели Newton gain≈g'H^−1g/2.
При g≈1e−7 и единичной кривизне это≈5e−15: меньше одного ulp(J).
Без знания Hessian это иллюстрация возможного plateau, не диагноз причины.
Первый free-gradient8.8643e−6 НЕ прошёл gtol1e−7. Однако исходный и быстрый
градиенты совпали до1.70e−13; из величины scalar J нельзя заключить,
что заданный derivative criterion недостижим или должен быть ослаблен.
Wolfe/Armijo comparison и конечные differences total J могут потерять
малый полезный шаг, даже когда analytic gradient ещё информативен.

## Допустимый численный repair того же закона

Стабильно вычисленное J(theta)−J(anchor) имеет тот же gradient и минимум.
Просто вычесть два уже округлённых totals недостаточно. Для centered-delta
backend нужно отдельно проверить covariance/logdet/quadratic/state и prior
разности, поддержку частичных batches и нулевую разность в anchor.
Jacobian observed RV — неизменная константа, в разности сокращается.
Нельзя изменять likelihood, Jacobian convention для отчётного J, tau1,
location, active/free coordinates, past mask, gtol или победителя по прошломуJ.

Gradient-Newton refinement может искать корень исходного free-score с
аналитическим/численно дифференцированным gradient Jacobian вместо малых
разностей больших J. Он обязан проверять конечность, descent/допустимость
по исходной задаче и итоговый исходный gradient; уменьшение шага/нормы
residual само по себе не является сертификатом. Nonconvex J: ни малый
score, ни успешный scipy status не доказывают локальный/глобальный минимум.
Это изменение численного алгоритма, не дополнительный информационный fit.

## Минимальный независимый check после correction freeze

Root исполняет одну endpoint-проверку, используя существующий immutable
prepared past prefix с сохранённым digest, ту же location и tau; нового
source-reader/evaluation-domain/оптимизатора reviewer не создаёт.

1. Проверить prefix/cut/digest и исходный STOP SHA; theta/free indices
   endpoint должны быть явно сохранены. Для diagonal17 names ровно204
   free coords: alpha0:17 и35:222, loading17:34/phi_g34 остаются fixed0.
2. Существующий **original forward** `gradient.evaluate` пересчитывает
   исходные J/gradient в исходных coordinates. Отдельно проверяются
   finite theta/J/gradient, исходный free infinity norm≤1e−7 и неизменные
   fixed coords; fast/original difference не заменяет этот strict norm.
3. Проверить corrected delta-value и directional derivatives на invented
   fixtures независимо от абсолютного offset; actual endpoint differences
   сравнивать в центре, не finite-difference большого rounded total J.
   FD — вспомогательная проверка gradient, не изменение gtol.
4. Вывод — endpoint stationarity/backend parity того же past J. Нет
   новых прогнозов, heldout reads, quality/counter increment или вывода
   о прогнозной гипотезе. При failure сохраняется результат без rerun.

Correction code/pure review и точный root execution entrypoint будут
дописаны сюда после готовности; этот план сам не запускает actual data.

## Final correction code/static/pure ACK

`delta_parameters` сохраняет точные canonical parameter increments, включая
q_g=1−phi_g²/stationary1, private stationary variance и Cholesky R.
`objective_delta` использует relative whitened logdet и точное quadratic
разностное тождество, фильтрует те же partial batches; Jacobian сокращается.
Независимый `pure.py` сравнил delta с прямой stacked Gaussian covariance:
max value discrepancy5.90e−15; directional score discrepancy3.84e−9
при h=1e−4; unit/location/Jacobian constant shift invariance<3e−14.
Fake BFGS callbacks проверили, что recentering не меняет global delta-J,
remaining budget1756 и total244+3; nonstationary point не получает PASS.
Primary centered_synthetic также PASS (gtol1e−7 не ослаблен).

Concrete `run842_fit_centered` default deny подтверждён до preflight;
все объявленные runtime SHA совпали без payload decoding. Preflight binds
original config/card/failure committed bytes; прежние tau/options/source
endpoints неизменны. Resume сверяет saved past digest/prepared batches,
location/pi/counts/keys и fixed coordinates17:35=0. Дальше одна precision
continuation, общий maxiter2000 на D/full; исходный STOP immutable, новый
выход только `early_842_fit_centered1`, source gates до любого solver.

Actual past-only probe `precision842_diagnostic.json` прочитан как отчёт,
raw marks не читались: при .001g stable delta−5.7342e−13, rounded delta0,
score уменьшился, но ещё НЕ прошёл gtol. Это свидетельство потери разрешения
absolute J и мотивация repair, не сертификат endpoint или качества.

Math/static/pure ACK для root freeze и одного контролируемого запуска:
`python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_a.run842_fit_centered --run --root-source-read`.
Root-owned actual endpoint проверяется исходным forward backend согласно
плану выше. Reviewer primary/heldout/quality не запускал; новых grants нет.

Проверенные code bytes:
- `delta_parameters.py`: `da1a4b892fbe05123f1cb62fa433375f8fc47a4ced79b85a52e8e1f0b0d6c362`.
- `objective_delta.py`: `63313369dd559335095c9702ba7101c75a1ffe6ac57d0fcfdd65b26be3653ee2`.
- `centered_step.py`: `0d5e48d1c591622ed97bbb6236122cf3022819764f40834b1bdbbb5513edabe5`.
- `centered_optimizer.py`: `0cd3d620cf36c6dae117af6dbdf14f41216e59e3df729615199cfd4361ac42ca`.
- `centered_synthetic.py`: `bf2c35b9dd20c5f41b02e0d5a87e6f852a3bbe8b4a17ae827df732cc664b8190`.
- `run842_fit_centered.py`: `aec4efeea7bab829c76b896630bb6471aa7ad537f7844509fa40d4918306d0fb`.
- `CONFIG842_CENTERED1.json`: `404422165346be6826b166768dbcd10f1c7e04445069ea68a3ba75dd91218d07`.
- `pure.py`: `923a948a5c872e6d45168abd5c53d0c04560a44873a1eac87a2b983bd4f3ac18`.


## Efficiency correction для следующего actual certificate

Root уточнил: повтор того же production forward сам по себе не даёт
достаточно новой независимости (он уже проверяет каждый primary endpoint).
Нового такого checker reviewer не создаёт. Saved theta/J/gradient проверяет
reserve own AD `a_independent/train_filter.evaluate` на том же qualified
past prefix перед own TRAIN. Fixed-theta replay явно отличать от независимого
переобучения; будущая forecast сверка переиспользует own `train_predict`
и тонкую проверку provenance/clock/projection, без повторного math backend.
