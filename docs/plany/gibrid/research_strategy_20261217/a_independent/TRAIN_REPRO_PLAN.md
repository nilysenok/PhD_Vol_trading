# DYN842: минимальное независимое ACTUAL TRAIN воспроизведение

Это подготовка, не actual GO. Никакие новые source/NPZ/θ/Y/forecast arrays
не открываются. Frozen numerical card задаёт τ1, BFGS options, cut schedule,
source/quality policy и forecast tolerances; synthetic τ2 к истории не относится.
Сохранённые primary θ не будут входом независимого обучения.

## Минимальный самостоятельный путь

Первый запуск — один заранее назначенный root cut, не поиск удачного cut.
Общий qualified reader допустим только как byte/schema/source authority.
После него отдельный код самостоятельно строит из raw date/ticker/RV:

1. Strict past<cut от09.06.2014; KEY/typed quality отдельно от positive RV,
   IRAO invalid сохраняет KEY. Own c_i, N_i, active17, weekday π/denominators;
   сравнение всех этих входов до optimizer, без Y/v/LJ или native query mask.
2. Собственный canonical decoder, stationary prior и masked Kalman NLL.
   Original-coordinate S-only reverse gradient вывести из своей forward
   recursion; не импортировать production parameters/filter/gradient/optimizer.
   Chain rules для tanh/exp/LLᵀ и mean offset −R_ii/2 реализовать отдельно.
3. Из prior mode свой diagonal solve с λ=κ_g=0; затем собственный full-civil
   C0/C1/spectral start и один full solve. Использовать тот же SciPy BFGS и
   те же explicit options, без альтернативного solver/seed/grid. Independent
   objective/gradient, input construction, orchestration и selection — свои;
   общая библиотека optimizer не превращает production math в независимую.
4. Собственный original J/gradient certificate, canonical sign и exact
   past-J winner (tie→D). Любая failure/maxiter/nonfinite остаётся failure;
   finite lower J не спасает неуспешный solve. Ни local/global minimum,
   ни recovery неидентифицируемых параметров не утверждать.
5. Своими fitted θ refilter past, затем только FILTER updates raw<s для
   всех civil origins. Свои future P+Q point means, без extra R, и weekday
   h-th-key DP/tail bounds дают все17×3 D/J forecasts. Shared clock/source
   schema допустима; numerical transition/DP и integration должны быть свои.

Существующие независимые `reference.py`, `gradient_reference.py` и
`solver_reference.py` дают direct stacked Gaussian/complex-step oracle и
spectral reference. Они используются для synthetic проверки нового backend,
а не как O(T³) optimizer на исторической многотысячной stacked covariance.
Ранее проверенные fixed-θ oracle/certificates остаются полезны, но не
заменяют пункты1–5. Shared production math не называть independent TRAIN.

## Проверки и честные границы

До данных достаточно synthetic469 coordinates, ill-conditioned failed fake
endpoint222, null/units/irregular gaps, canonical starts и failure semantics.
Далее один cut обслуживает всеh: максимум два independent model solves и
одна траектория состояния, не51 fit. Используется тот же заранее заданный
resource cap; interruption записывается, budget/gtol после результата не растут.
Если primary fit остановился, независимый путь не выбирает ему замену.

Сравнить exact past keys/status/location/π/initialization; затем original J,
все gradients/status, branch selection и as-issued predictions. Численный
J/gradient backend agreement2e−9; free gradient∞<=1e−7. Forecast agreement:
отдельно absolute<=1e−11 И relative<=1e−11, не сумма двух допусков.

Nonconvexity, sign/gauge и конечный gtol означают, что независимые реализации
могут получить разные θ и даже разные прогнозы. Совпадение θ не обязательно;
совпадение forecast functional в объявленном допуске нельзя предположить.
Два допустимых stationary endpoints с prediction mismatch означают незакрытую
TRAIN reproducibility, а не повод выбрать меньший J/outer loss, ослабить
допуск или незаметно повторить fit. Fixed-θ prediction parity тогда остаётся
отдельным частичным доказательством и не называется full TRAIN PASS.

Один cut — приёмка реализации/стоимости, не всех18 branch records. Для final
потребуется независимое обучение на всех actual unique qualified prefixes
либо явный незакрытый статус остальных; cache reuse только после past proof.
Без сравнения с H152, original goal checks и future quality эта техническая
подготовка не достигает цели гибрида. Новой auth/lock hierarchy не требуется:
существующий root purpose, code freeze и явный GO остаются границей actual.
