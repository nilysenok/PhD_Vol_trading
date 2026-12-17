# A: failed fake endpoint and S-only adjoint — independent PASS

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.failure_check
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.adjoint_check
```

Первый strong17 synthetic exercise действительно НЕ прошёл original
certificate; diagonal остановлен, full не запускался. Независимо повторено
original J=−1429.2226166574112 и весь сохранённый forward gradient.
Старый RTS/Fisher расходится на865031.983226 в координате70. На FULL80
central difference original J даёт84.668642614 против original gradient
84.668642655. При том же failing θ все222 forward coordinates на коротком
3-day prefix сверены direct stacked MVN complex-step: maxerror2.226e−12.
Исходный PLAN, endpoint, FALSE/certificate failure не переписывались.

Старые synthetic PASS остаются доказательствами своих хорошо обусловленных
случаев, но не гарантируют численную надёжность Fisher scores в общем случае.
При ill-conditioned R вычисления через R⁻¹ и последующее вычитание больших
слагаемых опасны. Исчерпывающая причинная классификация floating ошибок
здесь не заявляется. Новый backend дифференцирует innovation recursion;
статически проверено: factorization/solve использует S, не R⁻¹ или Q⁻¹.
Observation law, prior, τ, source, optimizer options и scientific candidate
при этой технической поправке не меняются.

`innovation_adjoint` прошёл прежние469 original-coordinate comparisons с
независимым stacked MVN/complex-step (maxerror3.220e−15), включая все222 при
irregular civil gaps2/3, masks/empty days, stationary initial P, full R mean
adjustment, units, null и penalty-only empty measurements. На исходном
FULL80 failing θ все222 gradients совпали frozen forward: maxerror7.241e−12;
на3-day prefix direct MVN complex-step maxerror2.203e−12. Критерии прежние:
J atol/rtol2e−11, gradient2e−9. Никаких floors/jitter/retuning не добавлено.

Возвращённые mean/covariance — FINAL FILTER posterior, сверенный с original
forward (core2e−11), не smoother для выдачи. Чужой future buffer не меняет
тот же prepared past gradient. Новые `adjoint_optimizer_step.once` и
`adjoint_optimizer.solve` AST-identical прежним телам: отличаются backend
imports; исходные options/starts/winner/certificate/failure semantics сохранены.
Final certificate по-прежнему проверяется frozen original forward gradient.

При этой независимой проверке optimizer не запускался. Она разрешает
считать новый backend проверенной технической заменой на перечисленных
случаях, но не гарантирует завершение ещё не выполненного controlled retry,
local/global optimum или полезность A. Original failed stress остаётся
FAIL. Ни исторические source/RV/Y/metrics, ни карточка/HP не открывались;
исторический trial counter не менялся. Старые proof bindings сохранены.
`ADJOINT_RESULT.json` связывает новые проверенные bytes и exact fake inputs.
