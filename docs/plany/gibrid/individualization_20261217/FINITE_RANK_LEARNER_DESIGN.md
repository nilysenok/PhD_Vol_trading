# Один finite-rank positive-kernel learner

Math-only отдельный restricted variant. НЕ вычислительная оптимизация exact Gaussian/
Laplace distance kernel прежнего draft. Численные HP/solver/card/actual permission нет;
старый evaluator и DYN842 не меняются. Причина рассмотрения — квадратичная pairwise
стоимость, не новый просмотр качества. Никаких новых source/closed/Y reads.

## Fixed issued basis, не параметры нормировки внутри fit

χ содержит те же declared qualified current expert log(Fa/H152) и risk/state snapshots.
Перед issue q для каждой координаты использовать RMS только прежних issued χ той же
задачи, без response/maturity filtering. Его значение сохраняется. При положительном
RMS s_k(q) положить z_k=χ_k/s_k(q); при известном нулевом RMS обе arms no-information0.
Missing required χ — own action ineligible, не нулевая координата. Сам anchor доступен.
Новые historical φ не пересчитываются current-cut scaler или trial θ. Normalizer rule,
units, context/quote versions и compatibility фиксированы до quality; старые numbers
остаются действительно as-issued. На issue current target неизвестен и не нужен.

Один фиксированный неотрицательный bounded basis:

    φ0(z)=1,
    φk+(z)=max(z_k,0)/(1+|z_k|),
    φk−(z)=max(−z_k,0)/(1+|z_k|),    M=1+2K.
    Kα(b,q)=Σm αjm φm(z_b)φm(z_q),   αjm≥0.

Это PSD finite-rank kernel с неотрицательными pair weights. Private α учит выбор
features/sign arms и их совместную силу, НЕ прежний continuous p. Гипотеза не сохраняет
RBF locality: одинаково направленные большие inputs могут иметь большой overlap даже
при разных величинах. Нет свободных interactions/произвольной shape; current z=0 имеет
только intercept basis. Сама positive basis не доказывает полезность или optimum51.

## Exact sufficient statistics и causal inclusion

Private θj=(αj≥0, δj≥0, κj1..3≥0). Own-task κj0=1; остальные непересекающиеся groups:
same name/other h; other name/same h; other name/other h. Только совместимые source/
anchor/mark/basis cohorts. Target t_q и receipt stamp известны из mature issue ledger.

Для inner teacher b admissible donors в точности t_q<origin_b и receipt_q≤issue_b,
с own old issue раньше b. Их eligibility event — max(receipt_q, I09(t_q+1 civil day)).
Одновременные eligible receipts включаются до LATE query; response своего teacher b
не может попасть в его bank. Outer objective берёт только cut-past mature teachers.

Canonical donor — task k. При фиксированном δj хранить отдельно (j,k,m),
по каждому compatible cohort; n_k(d) — число его eligible rows на ЭТОТ inner origin:

    S0_jkm(d)=Σq∈k eligible exp[−δj(d−t_q)/T] φm(z_q),
    Sy_jkm(d)=Σq∈k eligible exp[−δj(d−t_q)/T] φm(z_q) r_q.
    μ_jb=(b0+Σm αjm φm(z_b) Σk:nk>0 κj,g(k) Sy_jkm/n_k(d))
          /(b0+Σm αjm φm(z_b) Σk:nk>0 κj,g(k) S0_jkm/n_k(d)),     b0>0.

Каждый task-donor имеет unit mass через 1/n_k(d); не каждый ROW. Это явное
изменение donor weighting против прежнего pairwise unit-row draft, не его optimization.
Это наш выбор данного variant, не обязательное требование владельца: более длинная
история/h1 не получает автоматически больше total peer mass. Различная надёжность
оценок остаётся, и equal-task weighting не доказан лучше unit-row.
Ни final-cut n_k, ни outer objective weights не входят в прошлые inner banks.
При продвижении d→d+Δ умножить S на exp(−δjΔ/T). При вставке позднего receipt в день d
добавить exp[−δj(d−t_q)/T]φ (и φr), НЕ считать age от receipt и НЕ weight1.
Это точное равенство pairwise formula нового finite kernel, без truncation/renormalization.
Causal n_k считает eligible rows, но не объявляет их независимыми trials. При новом
receipt меняется n_k и вес ВСЕЙ его истории; деление выполняется при каждом query.
Одних4 group sums недостаточно: при counts(1,3) и одинаковых pooled sums Sy=10,S0=4
распределения Sy_k=(1,9) и (4,6) дают разные ΣSy_k/n_k:4 и6. Поэтому per-donor
state обязателен; обновить aggregate после n_k-change без старого S_k нельзя.

Для δ-gradient хранить D=∂S/∂δ. Обновление между origins:

    Snew=e^(−δΔ/T) Sold,
    Dnew=e^(−δΔ/T)(Dold−(Δ/T)Sold).

Вставка q добавляет к D величину −((d−t_q)/T)·exp[−δ(d−t_q)/T]φ (и φr).
Таким образом derivative по δ точен включая delayed activation. α/κ derivatives
получаются непосредственно из μ quotient, без finite-difference replays по координатам.
При каждом trial δ temporal statistics переигрываются; нельзя взять cached sums от
другого δ. Сами old φ,r,quotes/receipts не меняются новым fit.

## Один proper objective, без карты HP

    Jj=(1/nj)Σb [r_b/μ_jb+log μ_jb]
       + λ1 Σm αjm + λ2 ||(αj,δj,κj)−θ0||²,   λ1,λ2>0.

Один canonical θ0 и learning-map settings задаются до данных, θj учится раздельно.
M17=(1/17)ΣJj включая penalties. Inner causal replay — training design, не unbiased
prequential performance estimate: current-cut θ выбрана по всем допустимым past labels.
Нужны closed-boundary KKT, не softplus и не zero free-gradient на активной границе.
Это nonconvex local fitting; global optimum/unique structural κ не гарантированы.

При finite positive responses и finite issued φ минимум существует: loss ограничен
снизу 1+log r_b, domain закрыт, quadratic prior coercive. b0 сохраняет положительность.
μ остаётся convex combination {1,r_q}; OWN_ERROR может выйти за expert quote hull,
но не за mature ratio extrema. Это ограничение предсказательной ёмкости, а не устранённая
ошибка прежнего baseline. Empty own-H152 history остаётся cold anchor; отсутствующий
H152 — UNAVAILABLE. OwnDEV proxy не становится H152-relative history.

## Стоимость и ближайшие предшественники

Один full objective+analytic gradient replay всех51 tasks требует O(51 Ntotal M),
состояние O(51²M) на compatible cohort, плюс immutable ledger и sorting/index. Каждый receipt обновляет
свой canonical donor slot каждого receiving task. Decay LAZY по last-time каждого
(j,k) slot: receipt обновляет51 slots, query —51 slots своего j. Нельзя на каждый
event eagerly проходить всю51×51 matrix и при этом заявлять O(51 Ntotal M).
Future label magnitude не определяет scheduling; cohort/known eligibility фиксированы.
История до следующего cut может пополняться с замороженными θ. Оптимизатор iterations,
cut count, sorting и real9-year budget пока не измерены: linear-in-history ≠ ready fast.

- [831](../kartochki/K834_krug831.md)/[835](../kartochki/K838_krug835.md) уже использовали
  positive kernel conditional means и anchor mass. Mean/prior/ratio не новая математика.
- [527](../kartochki/K530_krug527.md)/[562](../kartochki/K565_krug562.md) уже переносили
  private response coefficients между задачами; pooling как таковой не новизна.
- [618](../kartochki/K621_krug618.md) уже имел causal issued feedback, personal competence
  и peer shrink. Здесь нет нового доказательства competence или переноса.
- [841](../kartochki/K844_krug841.md) уже применял finite basis к условному error head;
  этот положительный ratio smoother иной predictive class, не новый source.

Непроверенный новый вопрос остаётся узким: learned per-task α/δ/κ и qualified DYN
input внутри заранее фиксированной карты. Finite-rank summaries дают точную более
дешёвую реализацию ИМЕННО ЭТОГО ограниченного класса; universal gain UNKNOWN.
До кода достаточно independent critique и одного synthetic equality/gradient/clock
сравнения stream против literal pairwise sums. Новых моделей/actual допусков из этого нет.
