# A: independent original-coordinate gradient — synthetic PASS

Новые файлы отделены от прежних `reference/check/primary_check/RESULT`:
их bytes и старая проверка Gaussian core не менялись.

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.gradient_pure
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.gradient_primary_check
```

`gradient_reference.py` не импортирует primary. Он независимо декодирует
canonical θ, строит полную covariance конечного stacked log-RV MVN,
добавляет exact RV Jacobian и ||θ||²/(2τ²). Complex-step 1e−24 использует
обычный transpose, LLᵀ и θ², без complex conjugation. Logdet вычислен
holomorphic LDL elimination на real-PD base; никаких floors/jitter.

Original J и все gradient coordinates проверены на искусственных N=1/3/17:
247 координат всего, включая все222 для17 имён/18 состояний и3 дат с
missing measurements. В N3 есть полностью пустой гражданский день.
На этих базовых случаях max |g_primary−g_directMVN| = 2.873e−15.
До primary comparison зафиксированы J atol/rtol2e−11, gradient2e−9;
после STOP они не менялись. Эти tolerances относятся только к хорошо
обусловленному synthetic comparison, не к будущему optimizer certificate.

Проверены производные stationary covariance, log-diagonal/off-diagonal R,
α−R_ii/2 emission mean, loading и transitions. Дополнительно unit shift
сохраняет весь gradient/penalty, исходная RV density получает только
Jacobian-сдвиг; неизвестные payload не входят в objective. Сравнение
фиксированного past prefix не читает future buffer. Это не source-adapter
или параметрическое fit-cut leakage proof.

Независимый complex-step дополнительно сверен real central differences по
всем19 координатам N3 (step2e−5, atol/rtol2e−7) и другим complex-step1e−20.
All-missing objective даёт только θ/τ². Primary null λ=0, κ_g=0 имеет точно
нулевые λ/κ_g gradients; independent null example одновременно имеет
отрицательную curvature в λ-направлении. Нулевой gradient в неактивном
common subspace не доказывает local/global minimum.

Первый comparison STOP был RuntimeWarning внутри локального NumPy `det`
на finite well-conditioned input. Oracle заменил только способ logdet на
явную holomorphic LDL elimination; предупреждения не отключались,
критерии/primary не менялись. Обе команды затем −W error PASS.

`GRADIENT_RESULT.json` связывает7 новых Python files и старый RESULT SHA.
τ=1.37 — переданный искусственный аргумент, не зарегистрированный HP.
Ни источники/история/Y/метрики, ни optimizer/card не открывались.
Это приёмка analytic gradient full chronological batches, не solver,
random-target clock/tail, empirical identification или качество прогноза.
