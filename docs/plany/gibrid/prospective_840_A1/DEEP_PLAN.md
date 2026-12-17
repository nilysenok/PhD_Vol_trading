# Fixed A1 attribution before historical reads

Никакого нового head, шага, HP или выбора правила. Только сохранённые
kernel/forecasts/cut masks/coefficients и исходная fixed M17 после release.

1. P/R по каждому cut: agegroup counts/reward sums, stay/exit support,
   censor/gap flags, prior fractions, fitted conditional μ и P. Приоритет
   не отдаётся node, который дал выигрыш. Raw-process и native-LJ teacher
   pools имеют отдельные clocks, число строк, версии и меру.

2. Для каждого C/H/S kernel единственная stationary vector v удовлетворяет
   vP=v, v1=1. Положительные псевдо-меры дают irreducible chain с self-loop
   capped tail; unique stationary distribution. Экспортировать residual и
   positivity, не заменять конечный h на stationary prediction. Физический
   stationary level μ∞=ell*v*R1. Это не новый выпущенный прогноз и не
   scaled/corrected candidate. Проверить правую часть отдельно.

3. Exact feature decomposition по тем же cut и ready masks:
   x_H=tanh(log μ_H/μ_C), l_H=tanh(log μ_H∞/μ_C∞), d_H=x_H-l_H;
   x_S=tanh(log μ_S/μ_H), l_S=tanh(log μ_S∞/μ_H∞), d_S=x_S-l_S.
   Тождества x=l+d точные; tanh(log finite ratio - log stationary ratio)
   вообще не равен d. Current π bridge влияет finite feature, stationary
   предел не зависит от current age/π. Cut-fixed ell сокращается в ratio;
   l — один общий cut-level signal у process-ready имён, не личный forecast.
   Full P_H=P_S, но reward отличается: stationary mean может отличаться
   даже при одинаковом long-run occupation. H/C меняет также occupation.

4. Для fitted S коэффициенты дают exact uncapped contributions γ_H*l_H,
   γ_H*d_H, γ_S*l_S, γ_S*d_S. Большое stationary contribution на h22
   само по себе может быть полезно, но не подтверждает пользу текущего age.
   Сравнить величину finite residual и terminal kernel mixing без подбора
   возраста/приора. Near-zero residual не переименовывать в новый signal.

5. S/K samefit: d_b=γ_S*x_S; issued log difference равен
   clip(b_K+d_b)-clip(b_K). Для exact nonlinear attribution фиксировать
   порядок stationary затем residual:
   L=clip(b_K+γ_S*l_S)-clip(b_K),
   A=clip(b_K+γ_S*x_S)-clip(b_K+γ_S*l_S), L+A=actual logratio.
   Это algebraic diagnostic одной cap, не два новых forecasts, не causal
   effects и не additive ordinary-loss decomposition. Не считать quality
   промежуточного counterfactual. S/H — refit: samefit identity к нему не
   переносится, отдельно показать изменение shared/private nuisance.

6. Ordinary versus profile/scale, linear gain и convex cost по исходным
   target groups и source origins, концентрация по имени/дате/targetepisode;
   remove-best-days только предзаданный diagnostic, не выбор модели.
   2016/2018 и всеh показываются целиком. Один realised target episode в
   нескольких h — общий episode, не независимые replications. По нему
   нельзя установить conditional Bayes risk или доказать непредсказуемость.

7. Deep tables и exact identities независимо перепроверяются. Не выбирать
   знак slope, q, agecap, κ, π, threshold, контроль либо календарь по ним.
   Отрицательный круг означает новый §25 причинный пересмотр, не скрытое
   изменение frozen numerical card. Final targets/compatibility pending
   остаются отдельными даже при dev qualification.
