# A: RTS/Fisher computational equivalence — synthetic PASS

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.rts_check
```

Новый `rts_check.py` повторно использует прежний независимый holomorphic
stacked finite MVN objective/complex-step; reference не импортирует primary
Fisher/gradient/filter. Старые исходники reference и отчёты не менялись.

Проверены469 original coordinates:247 N1/3/17, затем все222 N17 ещё раз на
разреженных датах0/2/5. В independent MVN это полная civil ось с пустыми
днями, в primary — только3 batches, то есть явно проверены F^Δ и Q_Δ при
Δ2/3. Max |g_Fisher−g_directMVN| = 3.414e−15. Полный R, его mean adjustment,
stationary initial covariance и все canonical координаты входят в сравнение.

На отдельном synthetic N17/1000 civil days с пустым каждым11-м днём
RTS/Fisher совпал с прежними forward sensitivities: max |Δgradient| =
5.684e−13. J и gradient проходят прежние atol/rtol2e−11 и2e−9; эти критерии
не ослаблялись. Unit equivariance, λ0/κ_g0 zero gradients, all-missing
penalty-only и неизменный past-prefix при чужом future buffer также PASS.
Прежний independent null curvature counterexample остаётся в силе:
zero common gradient не является сертификатом minimum.

Возвращённые mean/covariance сверены с FINAL FILTER posterior прежнего
forward algorithm, с прежней core точностью2e−11. Проверены явные output
scope tags `FINAL_FILTER_NOT_SMOOTHER` и `PAST_FIT_LIKELIHOOD_ONLY`.
RTS используется для sufficient statistics past-fit likelihood, не для
переписывания as-issued состояния или проникновения будущего в прогноз.

Первый synthetic STOP сохранён здесь: мой дополнительный bitwise state
assertion остановился на5.55e−17 из-за разных solve/inverse порядков
вычисления одного FILTER posterior. Это не J/gradient failure. Сравнение
состояния переведено на уже существовавший core2e−11 criterion; gradient/J
критерии и primary код не менялись. Повторный запуск −W error PASS.

Это тот же MAP objective и вычислительный способ его gradient, не новый
кандидат или HP. τ1.37 — искусственный аргумент. Реальные источники/Y,
optimizer, карточки и качество прогноза не открывались. Timing/ускорение
здесь не измерялись; ни local/global minimum, ни wall-clock budget этим
отчётом не удостоверяются. `RTS_RESULT.json` связывает проверенные bytes.
