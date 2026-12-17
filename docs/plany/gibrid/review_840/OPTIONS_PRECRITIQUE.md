# Options840: предкритика до source values и один predictive класс

17.12.2026. Только документы, алгебра и искусственные примеры. Dense/pilot
quotes, forecasts/quality839, новые model/Y/fit/loss не читались. Это не
карточка, source admission или численная квалификация; HP/tolerances
остаются символическими. HYBRID_COMPATIBILITY_PENDING сохраняется.

## Один выбор координат до данных

Рекомендация: заменить прежний bounded tau одним log-contrast, без второго
численного кандидата:

    ell=log(v1), r=log(v2)-log(v1), v1,v2>0.

Эти две координаты взаимно однозначны двум quotes. Прежний
(v2²-v1²)/(v2²+v1²)=tanh(r) содержит ту же информацию, но linear-in-tanh
и linear-in-r — разные predictive классы. Их нельзя выбирать по данным.
Log-contrast проще отделяет постоянные unit scales; он не доказывает
сравнимую annualized variance, физическую кривую или причинность.

При постоянных положительных scale factors a,b:

    ell'=ell+log(a), r'=r+log(b)-log(a).

В каждом fit fold использовать ОДИН общий weighted own-past center на
тех же L/S training rows и весах W: ell_c=ell−mean_W(ell), r_c=r−mean_W(r).
Те же сохранённые центры применяются к query. Не personal centers, не
centering на query year и не разные history/masks для L/S. Тогда обе
центрированные координаты неизменны при a,b, как и весь design, ridge
objective и unique optimum. При penalized intercept одного утверждения
«константу поглотит intercept» недостаточно: перенос константы меняет
штраф. Centering устраняет эту проблему до оптимизации.

Это не снимает source/version gate: time-varying rescaling, методический
разрыв или ошибочная серия не являются постоянной константой. Их нельзя
скрыть center. Для predictive quote contrast не требуется подставлять
93 дня, годовые доли или извлекать W=T*IV². Для интерпретации именно
variance/forward variance такие unit/maturity доказательства обязательны.

## Что идентифицируется и чего две точки не определяют

Ell/r — два наблюдаемых source functionals, когда пара известна. В модели
v(T)²=L+Z*g_kappa(T) две quotes не определяют три неизвестных L,Z,kappa;
positivity сама не даёт uniqueness. Из двух интегральных risk-neutral
сроков нельзя получить physical RV одной будущей российской сессии h,
дату реализации шока либо перенести gamma как h/T. Native target остаётся
ОДНОЙ сессией через h личных переходов; цели/units/h source и F различны.

Отдельный causal transfer slope к российскому Y допускается оценивать
только прежним mature native protocol. Это predictive association,
содержащая risk premium и межрыночный перенос, не структурная модель
мгновенной variance. Нельзя обещать одинаковый знак/эффект на всех h.

## Пара, mask и clock

Для shape нужны две admitted series из ОДНОГО exact vintage D и одного
observation day d. Две независимо последние finite записи разных дат не
пара. Правило выбора d должно быть единым и заранее опубликованным;
текущий строгий вариант требует совпадения последних разрешённых d.
Если будет выбран latest-common-row вместо него, это отдельное явно
названное stale-pair правило с age, а не незаметное заполнение пропуска.

NO_COLLECTION или unexpected wrong header/version — STOP source stage.
Provider NA/empty — отдельный unknown, без подстановки текущей истории.
Один paired known mask используется всеми A/L/S, с parent fallback на
остальных исходных запросах. Поэтому A/L source-free лишь условно на этой
маске: availability второго ряда тоже информация. Полный F coverage
сохраняется, имена/периоды ради хороших пар не исключаются. D+2 — прежний
условный civil-day bound, не доказанная первая поставка и не подбираемый лаг.

## Один достаточный matched finite nuisance и misspec diagnostic

Рекомендуемый ОДИН класс перед фиксацией карточки:

    N_K = beta_i'z_i + alpha + gamma'c
          + theta'B_K(ell_c) + eta'(c tensor B_K(ell_c));
    L=N_K; S=N_K+gamma_r*r_c.

B_K — natural cubic spline level-only без дублирующего intercept, с конечной
размерностью K, prior knot-rule и linear tails. K, knot-rule, penalties,
scaling и support/tolerances сейчас символические; затем один раз
фиксируются до quotes/Y, без grid или выбора по margins. Если knot-rule
использует empirical quantiles, только собственные прошлые L/S fit rows
и общие веса; никакого будущего source year. Один design/centering/penalty
nuisance в L/S; shared r slope, без новых personal option slopes.
A остаётся прежним no-level baseline, а не альтернативным source-кандидатом.

Это допустимый конечный predictive класс, не попытка охватить все
measurable функции level/history. Primary claim ограничивается выигрышем
S относительно этого N_K и прежних полных controls. Ненулевой residual r
после проекции на N_K доказывает различие только относительно N_K.
На конечной выборке произвольная nonlinear level function может
интерполировать r при различных ell: универсальное опровержение такого
объяснения из finite rank невозможно и здесь не требуется.

До values задать ОДИН misspecification diagnostic без второго fitted
кандидата: fixed richer level-only basis H, полученный детерминированным
refinement того же prior knot-rule, residualized относительно nuisance
на own-past X/W БЕЗ Y. На heldout зрелых строках фиксированных L (и тем же
способом S) считать вектор score moments:

    M_H(f)=sum original_M17_w * H_perp(ell_c,c) * (1-Y/f).

Это производная QLIKE по log-direction H; не выпуск новой поправки f.
Сейчас это postfit descriptive calibration moment, не новый admission
barrier. Если позднее понадобится formal joint test/interval, заранее
нужны serial/overlapping-target/common-origin procedure и finite moments;
до их регистрации nominal p не выпускаются.
Training score не заменяет heldout test: ridge даёт ненулевой градиент
без штрафа даже в оптимуме. Никакого refit-H, выбора spline по score,
повторного source transform либо подбора границы после результата.

Rejection показывает residual association с level-only H, но причиной
могут быть cap/другая calibration drift, не только curvature. Nonrejection не доказывает
correct specification или добавку сверх всей sigma(level,age,history).
Даже при слабой мощности можно честно сообщить только class-relative
predictive comparison; нельзя повысить его до нового information theorem.
Все прежние breadth/quarter/outer/6 gates остаются, diagnostic их не заменяет.

## Innovations и повторы

SOURCE570_PRE уже документировал две constant-maturity option series
одного underlying (VSTOXX30/60), forward spread сверх level и source gates.
Поэтому два срока/term formula не являются новой архитектурой. S14_CARD
отличает прежний current FRED VIXCLS от VX futures; RVI524/597/598/608
уже проверяли implied/local transfer, уровень/расположение и цену ложных
повышений. Sparse VVIX — другая измеряемая величина и cadence, не daily VXV.

Содержательно новый рычаг здесь возможен: admitted daily as-of VXV вместе
с синхронным VIX на SPX вместо одного уровня, sparse capture или проектной
VSTOXX серии без допуска. Его существование/coverage ещё проверяются;
новизна source version не равна доказанному прогнозному резерву.

После источникового допуска, до Y, отдельно считать unique observations,
совместные новые market-day states, same-observation revisions и repeats.
Пересмотр старой строки не новый shock, смена vintage без изменения пары
не innovation, 17 имён×3h не независимые обновления. Residual rank и source
support используют один исходный augmented scale; точный duplicate не
создаёт shape experiment. Нужный объём variation/support фиксируется до
качества. Общее движение h/shared quote не доказывает private экспозиции.

Итог: один log-contrast + общий own-past center и заранее ограниченный
nonlinear level nuisance дают проверяемый честный draft. До source/model
admission, frozen карточки, precontrol и независимого полного replay
никаких numerical840 trial, fit, score или новых метрик не разрешено.

Финальный текст OPTIONS_DISCUSSION прочитан после revision: один logcontrast,
общий center, N_K и H-only descriptive moment внесены корректно. H не новый
admission barrier; прежние source/quality/support gates сохранены. Draft PASS
только на этой документальной области, без допуска source/model/карточки.
