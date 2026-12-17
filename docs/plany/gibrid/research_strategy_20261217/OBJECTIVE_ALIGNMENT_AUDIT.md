# DYN842: joint log-density fit и conditional RV-mean score — разные цели при misspecification

Code/math-only audit. Новых actual fit/state/source/forecast/Y/θ/quality outputs не читалось; никакого кода модели, HP, карточки, оптимизатора или запуска. **Сначала завершается quality/deep уже зарегистрированной 842.** Этот вывод не причина спасать её подбором вариантов.

## Что именно оптимизирует текущая 842

`dynamic_joint_a/objective.evaluate:7–19` декодирует θ, последовательно вызывает `filter.receive` на joint raw-RV batches и складывает joint innovation **negative log-likelihood + proper θ prior**. A_ESTIMATION — lognormal working law с log-RV Gaussian state/observation model. `forecast842.block`/`arrival.integrate` из того же θ и causal issued state дают physical arithmetic mean с posterior covariance и arrival integration. Это принципиально лучше exp(log-state mean) без variance correction, но **не** доказательство правильного conditional mean при неверном log-law.

При истинном declared generative law, известном θ и корректных observation/arrival assumptions, physical conditional mean минимизирует expected QLIKE. Exact filtering/mean extraction — условная теорема этого закона. Она не доказывает, что finite MAP NLL fit на misspecified реальных RV оптимизирует conditional QLIKE. Penalization/finite estimation также создают отличие даже при верной форме.

## Явный математический counterexample без рыночных данных

Возьмём iid Y∈{1,9} с равными вероятностями и working Gaussian law Z=lnY~N(m,v). Population Gaussian NLL оптимизируется при m=E[Z]=ln3, v=VarZ=(ln3)². Его lognormal mean **f_NLL=3 exp((ln3)²/2)** не равен истинному arithmetic mean **μ=5**. Expected QLIKE строго минимальна при 5; excess этой working mean равен μ/f_NLL−ln(μ/f_NLL)−1>0. Это предельная iid predictive-law иллюстрация, не заявление о фактическом 842 MAP endpoint/параметрах.

Jensen даёт exp(E lnY)≤E Y, но не равенство E Y=exp(E lnY+Var(lnY)/2). Последнее требует Gaussian log-law; в общем E Y=exp(K_Z(1)), где K — cumulant generating function, и одних двух log-moments недостаточно. Два закона могут иметь одинаковые m,v, но разные arithmetic mean. Добавление правильного Gaussian variance correction к неверной log-density не превращает NLL автоматически в mean-proper loss. С другой стороны, отличие NLL/QLIKE не гарантирует, что mean-score fit на малой истории окажется устойчивее.

## Как выглядело бы содержательно иное оценивание того же процесса

Для одного и того же source/clock/state/filter family θ, обозначим f_θ(i,s,h) уже объявленный physical point-mean functional. Innerpast objective мог бы быть суммой фиксированно взвешенных **QLIKE(Y_i,T / f_θ)** по 51 задачам с **только mature targets T<fitcut**, плюс заранее тот же/явно зарегистрированный regularizer. Каждое f_θ вычисляется из causal filtering history строго до своей issue s, а T/realised future-presence используются **только как response для score**, не для state/calendar features. Никаких mixed-origin cross-h forecast inputs и никакой замены point-RV на сумму будущих дней.

Derivative отдельной score-строки: ∂L/∂θ=(1−Y/f_θ)∂log f_θ/∂θ. В population unrestricted class положительных функций минимизатор f=E[Y|I]. В ограниченном shared temporal family score выбирает компромисс, а не гарантирует отдельно оптимальную θ для всех 51. Значит индивидуальный scope и per(i,h) errors остаются явными; pooled objective не доказывает одинаковой оптимальности архитектуры/параметров.

Это **composite prediction-score objective**, не joint likelihood и не 51 независимых временных рядов: один physical target episode повторяется в разныхh/origins, filter states зависят друг от друга. Task/M17 weights и innerpast maturity/quarter purge/teacher eligibility необходимо определить до данных; здесь новые численные веса не выбраны. Нельзя назвать этот критерий prequential holdout, если θ подбирается по его же training responses: forecast functional causal по inputs, но score — training objective. Содержательная внешняя проверка остаётся прежней. Для истинно nested/out-of-fold selection нужны отдельные неизменяемые inner boundaries, а не in-sample fit residuals под новым названием.

Отличие от posthoc head: обновляются **те же process/filter θ и вся implied trajectory/physical forecasts**, не f_NLL×exp(linear residual head), не fitted Y/LJ kernel и не один annual scale поверх готового пути. При этом выигрыш может объясняться одной перекалибровкой уровня; сам факт изменения θ не доказывает лучшей динамической идентификации. Нельзя выбирать контроль/семейство после просмотра соответствующего quality.

## Точные предшественники и честная новизна

| Предшественник | Что уже делал | Почему это ещё не тот же end-to-end joint temporal score fit |
|---|---|---|
| 517 (`memory517.parameters`, К 520 пп.10–12) | Personal log-correlation/AR/direct memory, затем QLIKE-optimal scale с pooling | β оценивается по log second moments, scale отдельно; не joint raw state/filter θ оптимизируется по point scores |
| 527 (`transfer527.fit/solve`) | Proper ordinary QLIKE derivative для residual slopes, перенос между 51 задачами, собственная memory517 base | Direct QLIKE не нова, но параметры latent joint temporal/filter process не являются оптимизируемыми переменными |
| 592 (`state592.fit`, К 595 пп.8–14) | NNLS variogram по log-RV лагам, shrinkage, assumed-density filter и physical mean | q/v/e moment-estimated, φ fixed; нет direct prequential horizon-score оптимизации полного process |
| 594 (`noise594.fit/estimate`) | Более подробный measurement noise, moment/NNLS identification и posterior updates | Observation-law refinements и quadrature не равны end-to-end point-QLIKE fit |
| 729 (`queue729`, К 732 пп.10–12) | Gaussian shared Schur channel, fixed maximal admissible loading, разные physical mean reactions | Связь фиксирована из admissibility; нет нового оценивания θ по текущему блоку или horizon-QLIKE optimization |
| 796/824–828/835/838–841 | Ordinary/profile losses, hierarchical/ridge/kernel conditional responses/точные minima | Эти objectives на supervised heads/kernel responses не делают их той же raw joint Markov/filter family и не закрывают именно её estimator contrast |

По проверенным code/passport fragments **точного antecedent «тот же raw joint temporal model и filter, end-to-end θ по innerpast mature point-horizon QLIKE across51» не найдено**. Это ограниченный positive novelty finding по **оценочному критерию**, не новая информация, не новая score formula, не универсальная новизна всех proper-score state-space methods. Generic slogan «обучать QLIKE» уже старый; будущая карточка должна сохранить именно same-family/same-source/same-clock comparison и не примешать новые state/features/priors.

## Attainability/вычисления и решение сейчас

Proper QLIKE в положительном forecast function не означает convex objective по nonlinear θ/filter/arrival functional. Нужны derivative correctness, original-score certificate и honest local/finite optimization status; NLL guarantees и существующий NLL adjoint автоматически не переносятся на новый score. Возможна слабая идентификация noise/state частей: одинаковые conditional means не обязаны давать одни θ. Это требует prior/observable-functional анализа, а не запрета по одному latent gauge.

Переиспользовать source/axis/immutable issued simulation можно; считать фильтр один раз на θ, а не refit51 отдельных copies. Но score требует всех causal origin states, трёх horizons и arrival-tail integration; sensitivities должны проходить через них, не только текущую Gaussian innovation NLL. Cost/устойчивость исходного optimizer к такой замене, величина возможного DEV gain и реалистическая доля исправимого misspecification error сейчас **UNKNOWN**. Ни common hindsight budget, ни Gaussian counterexample не дают положительного эмпирического lower bound.

**Короткое решение:** один потенциально содержательный следующий estimator contrast установлен и отличается от новой source охоты/остаточной калибровки. Он не гарантирует перенос 2016→2018 и не разрешён к fit сейчас. После 842 quality/deep можно решить, есть ли свидетельства objective mismatch, заслуживающие одной такой регистрации; без сетки score-весов, новых 100 вариаций и ретроспективного объявления correct-law теоремы доказанным свойством фактического мира.
